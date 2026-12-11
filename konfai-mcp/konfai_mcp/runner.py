# Copyright (c) 2026 Fideus Labs LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import importlib
import multiprocessing
import os
import shutil
import sys
import tempfile
import time
import traceback
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from queue import Empty
from typing import Any, cast
from uuid import uuid4

from konfai.utils.errors import KonfAIError
from konfai.utils.utils import env_flag

from .workspace import WORKFLOW_CONFIG_FILES


def _subprocess_entry(queue: Any, target: str, kwargs: dict[str, Any], output_path: str = "") -> None:
    """Run one runner API and post its result back, with the child's stdio off the server's.

    The server speaks JSON-RPC over its own stdio, and this child inherits those descriptors. Anything it
    or its descendants write to fd 1 (KonfAI's own progress bars, a pip install during app resolution, a
    library banner at import) lands inside a protocol frame and desynchronises the stream: the response
    to THIS call is delivered and then destroyed, and the caller waits forever for an answer that already
    arrived. Redirecting at fd level covers the whole process tree; ``sys.stdout`` alone would not, since a
    grandchild inherits descriptors rather than Python objects.

    The output is not discarded: it is the child's only diagnostic, and ``run_api_in_subprocess`` attaches
    its tail to a failure. fd 0 goes to devnull so a stray read gets EOF instead of eating a request.
    """
    if output_path:
        try:
            with open(output_path, "ab") as sink:
                try:
                    with open(os.devnull, "rb") as devnull:
                        os.dup2(devnull.fileno(), 0)
                except OSError:
                    # A closed fd 0 makes a stray read fail instantly; left inherited, it could eat
                    # the client's protocol bytes. And it must not cost fds 1/2 their detach.
                    with contextlib.suppress(OSError):
                        os.close(0)
                os.dup2(sink.fileno(), 1)
                os.dup2(sink.fileno(), 2)
        except OSError as exc:
            # The call goes on: refusing every validation over an exotic fd state would be worse --
            # with fd 1 possibly still on the protocol. Said in the sink, by path: open() does not need
            # the fds that just failed, and a wedged or failing call then carries its explanation.
            with contextlib.suppress(OSError), open(output_path, "ab") as sink:
                sink.write(f"[konfai-mcp] could not detach the child stdio from the server's: {exc}\n".encode())
    try:
        module_name, function_name = target.split(":", 1)
        result = getattr(importlib.import_module(module_name), function_name)(**kwargs)
        queue.put({"ok_transport": True, "payload": result})
    except BaseException:
        queue.put({"ok_transport": False, "error": traceback.format_exc()})


def run_api_in_subprocess(target: str, kwargs: dict[str, Any], timeout_s: float | None = None) -> Any:
    """Run one runner API in a fresh spawn interpreter and return its result.

    Isolation properties: agent-authored workspace code never executes in the server process,
    the child's os.chdir/env mutations cannot race other server threads, and a fresh interpreter
    guarantees an edited local Model.py/Loss.py is re-imported instead of read from a stale cache.

    A wall-clock ``timeout_s`` (default from ``KONFAI_MCP_SUBPROCESS_TIMEOUT``, else 1800s) bounds the wait
    so an alive-but-hung child cannot loop the server thread forever; on expiry the child is killed and a
    TimeoutError is raised. Pass ``0`` to wait unbounded.
    """
    if timeout_s is None:
        raw_timeout = os.environ.get("KONFAI_MCP_SUBPROCESS_TIMEOUT", "1800")
        try:
            timeout_s = float(raw_timeout)
        except ValueError:
            warnings.warn(
                f"Ignoring non-numeric KONFAI_MCP_SUBPROCESS_TIMEOUT={raw_timeout!r}; using 1800s.",
                stacklevel=2,
            )
            timeout_s = 1800.0
    deadline = time.monotonic() + timeout_s if timeout_s and timeout_s > 0 else None
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    # Resolve the entry through the live module so spawn-pickling stays valid even if this module was
    # reloaded (pickle requires the exact object currently registered as konfai_mcp.runner._subprocess_entry).
    entry = importlib.import_module("konfai_mcp.runner")._subprocess_entry
    # The child's stdio sink. Created here so the path survives a child that dies before saying anything.
    output = Path(tempfile.mkdtemp(prefix="konfai-mcp-")) / "subprocess.log"
    process: Any = None
    result: dict[str, Any] | None = None
    # One lifetime for the child, its queue and its output directory: every exit path below (a
    # result, a timeout, a death) goes through the finally, so a timed-out validation leaves no
    # process, descriptor or directory behind.
    try:
        process = context.Process(target=entry, args=(queue, target, kwargs, str(output)), daemon=True)
        process.start()
        while result is None:
            try:
                result = queue.get(timeout=0.5)
            except Empty:
                if deadline is not None and time.monotonic() > deadline and process.is_alive():
                    _stop(process)
                    printed = _tail(output)
                    raise TimeoutError(
                        f"Isolated subprocess '{target}' exceeded {timeout_s:.0f}s and was terminated. "
                        "Raise KONFAI_MCP_SUBPROCESS_TIMEOUT if this is a large model, or simplify the config."
                        + (f"\n\nSubprocess output (tail):\n{printed}" if printed else "")
                    ) from None
                if not process.is_alive():
                    try:
                        result = queue.get(timeout=0.5)
                    except Empty:
                        result = {
                            "ok_transport": False,
                            "error": (
                                f"The isolated subprocess died with exit code {process.exitcode} before returning "
                                "a result (native crash or OOM)."
                            ),
                        }
        # Bounded join: the result is already in hand, so the child should exit near-instantly. If it
        # wedged during teardown (e.g. a native/CUDA context that will not exit), an unbounded join would
        # hang the server thread forever (exactly what the timeout above exists to prevent).
        process.join(10)
        printed = _tail(output)
    finally:
        if process is not None:
            _stop(process)
        queue.close()
        shutil.rmtree(output.parent, ignore_errors=True)
    if not result.get("ok_transport"):
        # The child's own output is where a native crash or an OOM leaves its only trace: the traceback
        # says the process died, this says what it was saying when it did.
        error = str(result.get("error") or "Isolated subprocess failed.")
        # the exception's own line first: a client reads the cause before the traceback
        message = f"{error.strip().splitlines()[-1]}\n\n{error}" if "Traceback" in error else error
        raise RuntimeError(f"{message}\n\nSubprocess output (tail):\n{printed}" if printed else message)
    return result["payload"]


def _stop(process: Any) -> None:
    """Terminate, then kill, a child still alive; bounded joins so a wedged teardown cannot hang the server."""
    if not process.is_alive():
        return
    process.terminate()
    process.join(5)
    if process.is_alive():
        process.kill()
        process.join(5)


@contextmanager
def scratch_config(source: Path, scratch_path: str | None = None) -> Iterator[Path]:
    """A copy of the authored config beside it, for a child that builds a workflow from it.

    Building materializes every default into the file it reads: the child reads this copy, byte
    for byte the author's (CRLF included), placed in the same directory so a model YAML named by a
    relative path and the workspace's own modules resolve as they would for the original. The
    original is never written, so an edit made while the child runs is kept, and there is nothing
    to restore when a timeout kills the child. The copy goes on exit; :func:`discard_scratch_configs`
    is the parent's sweep for a copy a killed child left.
    """
    copy = Path(scratch_path) if scratch_path is not None else _scratch_path(source)
    shutil.copyfile(source, copy)
    try:
        yield copy
    finally:
        copy.unlink(missing_ok=True)


def _scratch_path(source: Path) -> Path:
    return source.with_name(f".{source.name}.validate-{uuid4().hex}.yml")


@contextmanager
def discard_scratch_configs(source: Path) -> Iterator[Path]:
    """Reserve one child copy and remove only that copy, even if the child is killed.

    Pass the yielded path as ``scratch_path`` to the child entrypoint. Concurrent validations of
    the same authored file own different paths and cannot remove each other's live input.
    """
    copy = _scratch_path(source)
    try:
        yield copy
    finally:
        copy.unlink(missing_ok=True)


_OUTPUT_TAIL = 4000  # enough for a traceback and the lines around it, short enough to hand to an agent


def _tail(output: Path) -> str:
    """The tail of the child's captured stdio, read from near the end of the file so that a verbose child's
    output is never loaded whole. '' when it printed nothing."""
    try:
        with output.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 4 * _OUTPUT_TAIL))
            text = handle.read().decode("utf-8", errors="replace").strip()
    except OSError:
        text = ""
    return text[-_OUTPUT_TAIL:]


def _ensure_local_imports() -> None:
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)


def _purge_workspace_modules(workspace: Path) -> None:
    """Drop cached imports of workspace-local modules so edited files are re-imported.

    KonfAI resolves local ``File:Class`` classpaths with a bare ``importlib.import_module``, which
    caches the module. In-process validation would otherwise keep validating the FIRST import of
    ``Model.py``/``Loss.py`` after the agent edits the file, silently returning stale results.
    """
    root = str(workspace.resolve())
    for name, module in list(sys.modules.items()):
        module_file = getattr(module, "__file__", None)
        if module_file is None:
            continue
        try:
            resolved = str(Path(module_file).resolve())
        except OSError:
            continue
        if resolved.startswith(root + os.sep):
            del sys.modules[name]


def _apply_single_process_patches() -> None:
    """Force the KonfAI workflow to run inline in this process, without DDP or CUDA init.

    Validation/smoke children need a single deterministic process: no GPU setup (may be CUDA-less),
    no ``mp.spawn`` (the fn runs inline as rank 0), no ``dist.barrier`` (no process group exists).
    Only safe in a throwaway child; never call in a real training run.
    """
    import konfai.trainer as konfai_trainer
    import konfai.utils.runtime.distributed as konfai_runtime

    konfai_runtime.setup_gpu = lambda world_size, rank=None, process_group=True: (0, 0)  # type: ignore[assignment,misc]

    def spawn_inline(fn, args=(), nprocs=1, join=True, daemon=False, start_method="spawn"):
        return fn(0, *args)

    konfai_runtime.mp.spawn = spawn_inline
    konfai_trainer.dist.barrier = lambda: None  # type: ignore[assignment,misc]


def _build_workflow(
    command: str,
    config: str,
    models: list[str] | None = None,
    model: str | None = None,
    lr: float | None = None,
):
    # The builders import torch: the server process imports this module and never builds.
    from konfai.evaluator import build_evaluate
    from konfai.predictor import build_predict
    from konfai.trainer import build_train
    from konfai.transformer import build_transform
    from konfai.utils.runtime import State

    resolved_config = Path(config).resolve()
    if command in ("TRAIN", "RESUME"):
        resume_model: Path | str | None = None
        if model is not None:
            # KonfAI accepts https:// checkpoint URLs for RESUME; only local paths get resolved.
            resume_model = model if model.startswith(("http://", "https://")) else Path(model).resolve()
        return build_train(
            command=State.RESUME if command == "RESUME" else State.TRAIN,
            model=resume_model,
            config=resolved_config,
            checkpoints_dir=Path("./Checkpoints").resolve(),
            statistics_dir=Path("./Statistics").resolve(),
            lr=lr,
        )
    if command == "PREDICTION":
        return build_predict(
            models=[Path(model).resolve() for model in models or []],
            prediction_file=resolved_config,
            predictions_dir=Path("./Predictions").resolve(),
        )
    if command == "EVALUATION":
        return build_evaluate(
            evaluations_file=resolved_config,
            evaluations_dir=Path("./Evaluations").resolve(),
        )
    if command == "TRANSFORM":
        return build_transform(
            transform_file=resolved_config,
            transforms_dir=Path("./Transforms").resolve(),
        )
    raise ValueError(f"Unsupported command: {command}")


@contextmanager
def _runtime_context(cwd: Path | None = None, env_updates: dict[str, str] | None = None):
    previous_cwd = Path.cwd()
    previous_env = os.environ.copy()
    try:
        if cwd is not None:
            os.chdir(cwd)
        if env_updates:
            os.environ.update(env_updates)
        yield
    finally:
        os.chdir(previous_cwd)
        os.environ.clear()
        os.environ.update(previous_env)


def run_workflow_api(
    *,
    command: str,
    config: str,
    models: list[str] | None = None,
    model: str | None = None,
    lr: float | None = None,
    gpu: list[int] | None = None,
    cpu: int | None = None,
    overwrite: bool = False,
    quiet: bool = False,
    tensorboard: bool = False,
    single_process: bool = False,
    cluster_kwargs: dict[str, Any] | None = None,
    cwd: str | None = None,
) -> None:
    """Child entrypoint that runs one KonfAI workflow (TRAIN/RESUME/PREDICTION/EVALUATION/TRANSFORM)."""
    from konfai.utils.runtime import execute_distributed_object

    with _runtime_context(cwd=Path(cwd).resolve() if cwd is not None else None):
        _ensure_local_imports()
        if single_process:
            _apply_single_process_patches()
        # Build-time sizing (the evaluation auto-patch) divides the auto memory budget by the per-node
        # rank count it finds in the environment. KonfAI's own launcher exports it, but this child
        # entrypoint builds the workflow itself: export it here too (the spawn child owns its env).
        os.environ["KONFAI_LOCAL_RANKS"] = str(max(1, len(gpu or []) or int(cpu or 1)))
        workflow = _build_workflow(command, config, models, model=model, lr=lr)
        execute_distributed_object(
            workflow,
            gpu=gpu,
            cpu=cpu,
            overwrite=overwrite,
            quiet=quiet,
            tensorboard=tensorboard,
            cluster_kwargs=cluster_kwargs,  # type: ignore[arg-type]
        )


def run_app_api(
    *,
    ref: str,
    inputs: list[list[str]],
    output: str,
    gpu: list[int] | None = None,
    cpu: int | None = None,
    tta: int = 0,
    ensemble: int = 0,
    ensemble_models: list[str] | None = None,
    patch_size: list[int] | None = None,
    max_voxels: int | None = None,
    batch_size: int | None = None,
    config_overrides: list[str] | None = None,
    uncertainty: bool = False,
    force_update: bool = False,
    quiet: bool = False,
    cwd: str | None = None,
) -> None:
    """Child entrypoint that runs a KonfAI app's inference.

    Resolving the app imports its Python code and pip-installs its requirements (the trust boundary,
    gated in the parent tool), so it runs here in the spawn subprocess. Local and HuggingFace apps
    only: a remote app server is not driven from the MCP.
    """
    with _runtime_context(cwd=Path(cwd).resolve() if cwd is not None else None):
        _ensure_local_imports()
        from konfai_apps.app import KonfAIApp

        app = KonfAIApp(ref, download=True, force_update=force_update)
        common: dict[str, Any] = {
            "inputs": [[Path(path) for path in group] for group in inputs],
            "output": Path(output).resolve(),
            "ensemble": ensemble,
            "ensemble_models": ensemble_models or [],
            "tta": tta,
            "patch_size": patch_size,
            "max_voxels": max_voxels,
            "batch_size": batch_size,
            "uncertainty": uncertainty,
            "quiet": quiet,
        }
        if gpu is not None:
            common["gpu"] = gpu
        if cpu is not None:
            common["cpu"] = cpu
        app.infer(config_overrides=config_overrides, **common)


def run_app_action_api(
    *,
    ref: str,
    action: str,
    output: str,
    inputs: list[list[str]],
    gt: list[list[str]] | None = None,
    mask: list[list[str]] | None = None,
    extra: dict[str, Any] | None = None,
    force_update: bool = False,
    cwd: str | None = None,
) -> None:
    """Child entrypoint for an app action beyond plain infer: evaluate / uncertainty / pipeline.

    The parent (``AppService._prepare_action``) supplies the exact scalar kwargs for ``action`` in
    ``extra``; this converts the path groups and dispatches to the matching ``KonfAIApp`` method.
    Resolving the app imports its code and pip-installs (gated in the parent).
    """

    def _groups(value: list[list[str]]) -> list[list[Path]]:
        return [[Path(path) for path in group] for group in value]

    with _runtime_context(cwd=Path(cwd).resolve() if cwd is not None else None):
        _ensure_local_imports()
        from konfai_apps.app import KonfAIApp

        call: dict[str, Any] = {"inputs": _groups(inputs), "output": Path(output).resolve(), **(extra or {})}
        if action in ("evaluate", "pipeline"):
            call["gt"] = _groups(gt) if gt else None
            if mask is not None:
                call["mask"] = _groups(mask)
        getattr(KonfAIApp(ref, download=True, force_update=force_update), action)(**call)


def _impact_reg_app(repo: str | None = None) -> Any:
    """impact-reg-konfai's app, its presets resolved from ``repo`` (read when the package is imported)."""
    if repo is not None:
        os.environ["KONFAI_IMPACTREG_REPO"] = repo
    try:
        from impact_reg_konfai.impact_reg import ImpactRegKonfAIApp
    except ImportError as error:
        raise ImportError(
            "A registration app runs through impact-reg-konfai, which derives the moved image from its field and"
            " scores it through the transform: pip install impact-reg-konfai"
        ) from error
    return ImpactRegKonfAIApp


def run_registration_api(
    *,
    repo: str,
    preset: str,
    fixed: list[str],
    moving: list[str],
    fixed_masks: list[str],
    moving_masks: list[str],
    output: str,
    gpu: list[int] | None = None,
    cpu: int | None = None,
    tta: int = 0,
    max_voxels: int | None = None,
    config_overrides: list[str] | None = None,
    force_update: bool = False,
    cwd: str | None = None,
) -> None:
    """Child entrypoint that registers with a registration app, through impact-reg-konfai.

    The app writes its displacement field; impact-reg-konfai derives the moved image, puts a pair on one grid
    where it must, registers a pair too large for the device in native tiles and records the run: the same
    output as its CLI and SlicerImpactReg (``P000/Transform.h5``, ``P000/Moved``, ``register.json``).
    """
    from konfai import cuda_visible_devices

    with _runtime_context(cwd=Path(cwd).resolve() if cwd is not None else None):
        _ensure_local_imports()
        app = _impact_reg_app(repo)(download=True, force_update=force_update)
        app.register(
            presets=[preset],
            fixed_images=[Path(path) for path in fixed],
            moving_images=[Path(path) for path in moving],
            fixed_masks=[Path(path) for path in fixed_masks],
            moving_masks=[Path(path) for path in moving_masks],
            output=Path(output).resolve(),
            # an app job holds every visible GPU when none is named (see _app_job_devices)
            gpu=cuda_visible_devices() if gpu is None else gpu,
            cpu=cpu,
            tta=tta,
            config_overrides=config_overrides,
            max_voxels=max_voxels,
        )


def run_registration_evaluate_api(
    *,
    transforms: list[str],
    fixed_images: list[str],
    moving_images: list[str],
    fixed_seg: list[str],
    moving_seg: list[str],
    fixed_landmarks: list[str],
    moving_landmarks: list[str],
    mask: list[str],
    output: str,
    gpu: list[int] | None = None,
    cpu: int | None = None,
    cwd: str | None = None,
) -> None:
    """Child entrypoint that scores a registration through ``impact-reg-konfai eval``: MAE, Dice, TRE and the
    field's Jacobian, the moving side warped through the transform (none: the pair as it is)."""
    from konfai import cuda_visible_devices

    with _runtime_context(cwd=Path(cwd).resolve() if cwd is not None else None):
        _ensure_local_imports()
        _impact_reg_app()().evaluate(
            fixed_images=[Path(path) for path in fixed_images],
            moving_images=[Path(path) for path in moving_images],
            transforms=[Path(path) for path in transforms],
            gt_fixed_seg=[Path(path) for path in fixed_seg],
            gt_moving_seg=[Path(path) for path in moving_seg],
            gt_fixed_fid=[Path(path) for path in fixed_landmarks],
            gt_moving_fid=[Path(path) for path in moving_landmarks],
            mask=[Path(path) for path in mask] or None,
            output=Path(output).resolve(),
            gpu=cuda_visible_devices() if gpu is None else gpu,
            cpu=cpu,
        )


def run_scout_inspection_api(
    *, case: str, config: str, output: str, gpu: list[int] | None = None, cwd: str | None = None
) -> None:
    """Child entrypoint that runs a KonfAI Scout inspection: the case JSON and the ScoutConfig JSON the tool wrote,
    the report under ``output``. Images reach a cloud model only when the config says so (checked by Scout itself).
    ``gpu`` is the one Scout's own model is served on: its server reads ``CUDA_VISIBLE_DEVICES``."""
    import json

    with _runtime_context(
        cwd=Path(cwd).resolve() if cwd is not None else None,
        env_updates={"CUDA_VISIBLE_DEVICES": str(gpu[0])} if gpu else None,
    ):
        try:
            from konfai_scout import InspectionCase, ScoutConfig, inspect
        except ImportError as exc:
            raise RuntimeError("KonfAI Scout is not installed in this environment: pip install konfai-scout") from exc
        report = inspect(InspectionCase.load(case), ScoutConfig.load(config), Path(output).resolve())
        print(json.dumps(report.summary(), indent=1))
        if report.error:  # the report is written; the job fails all the same, as `konfai-scout inspect` exits 1
            raise RuntimeError(f"the inspection failed: {report.error}")


def run_fidopt_api(*, executable: str, args: list[str], cwd: str | None = None) -> None:
    """Child entrypoint that runs one FidOpt command (``fidopt <operation> ...``) as the tool allowed it: FidOpt's own
    CLI does the work, its output is the job log; FidOpt writes its rows where its own configuration says."""
    import subprocess  # nosec B404 - FidOpt's executable with the arguments the tool checked, no shell

    with _runtime_context(cwd=Path(cwd).resolve() if cwd is not None else None):
        completed = subprocess.run([executable, *args], check=False)  # nosec B603
        if completed.returncode != 0:
            raise RuntimeError(f"fidopt exited with {completed.returncode}")


def run_finetune_api(
    *,
    ref: str,
    dataset: str,
    output: str,
    name: str = "Finetune",
    epochs: int = 10,
    it_validation: int = 1000,
    models: list[str] | None = None,
    lr: float | None = None,
    batch_size: int | None = None,
    config_overrides: list[str] | None = None,
    gpu: list[int] | None = None,
    cpu: int | None = None,
    config_file: str = "Config.yml",
    force_update: bool = False,
    quiet: bool = False,
    cwd: str | None = None,
    catalog: str | None = None,
) -> None:
    """Child entrypoint that fine-tunes a KonfAI app on the user's dataset, producing a bundle.

    Resolving the app imports its Python code and pip-installs its requirements (gated in the parent
    tool). Local and HuggingFace apps only. The bundle joins the catalogue file ``catalog``: it is the
    accepted app trained further, so running it asks nothing more.
    """
    with _runtime_context(cwd=Path(cwd).resolve() if cwd is not None else None):
        _ensure_local_imports()
        from konfai_apps.app import KonfAIApp

        app = KonfAIApp(ref, download=True, force_update=force_update)
        common: dict[str, Any] = {
            "dataset": Path(dataset).resolve(),
            "output": Path(output).resolve(),
            "name": name,
            "epochs": epochs,
            "it_validation": it_validation,
            "models": models or [],
            "lr": lr,
            "batch_size": batch_size,
            "config_file": config_file,
            "quiet": quiet,
        }
        if gpu is not None:
            common["gpu"] = gpu
        if cpu is not None:
            common["cpu"] = cpu
        app.fine_tune(**common, config_overrides=config_overrides)
        if catalog is not None:
            from .server_apps import AppService

            AppService.add_source(Path(catalog), str(common["output"]))


def app_parameters_api(*, ref: str, force_update: bool = False) -> dict[str, Any]:
    """Child entrypoint that reads an app's tunable parameters (``{values, constraints}``).

    ``get_parameters`` imports the app's model class to derive constraints from its type hints --
    the trust boundary, so it runs here in the spawn subprocess, never in the server process.
    """
    from konfai_apps.app_repository import LocalAppRepository, get_app_repository_info

    info = get_app_repository_info(ref, force_update)
    if not isinstance(info, LocalAppRepository):
        raise ValueError("Reading tunable parameters is only supported for local or HuggingFace apps.")
    parameters = info.get_parameters()
    return {
        "source": "hf" if "FromHF" in type(info).__name__ else "local",
        "values": parameters.get("values", {}),
        "constraints": parameters.get("constraints", {}),
    }


def import_app_api(
    *,
    ref: str,
    target: str,
    config_overrides: list[str] | None = None,
    display_name: str | None = None,
    force_update: bool = False,
) -> dict[str, Any]:
    """Child entrypoint: resolve + download an app bundle into the session root as a normal experiment.

    Copies the app's config(s), custom code, and .safetensors weights into ``target`` and pip-installs its
    requirements. The resolve + download + install runs here in the spawn subprocess, never in the server
    process. Returns the copied filenames, the checkpoint names, and which config files landed.
    """
    from konfai_apps.app_repository import LocalAppRepository, get_app_repository_info

    info = get_app_repository_info(ref, force_update)
    if not isinstance(info, LocalAppRepository):
        raise ValueError("Importing an app into the session is only supported for local or HuggingFace apps.")
    destination = Path(target).resolve()
    filenames = info.download_bundle(destination, display_name=display_name, config_overrides=config_overrides)
    checkpoints = sorted(name for name in filenames if name.endswith(".safetensors"))
    configs = {key: name for key, name in WORKFLOW_CONFIG_FILES.items() if (destination / name).is_file()}
    return {"files": filenames, "checkpoints": checkpoints, "configs": configs}


def _collect_model_outputs(workflow_object: Any, workflow: str) -> dict[str, list[dict[str, Any]]]:
    """Enumerate every Network's addressable module paths (the valid outputs_criterions keys)."""
    networks: dict[str, Any] = {}

    def probe(label: str, candidate: Any) -> None:
        if hasattr(candidate, "named_module_args_dict") and label not in networks:
            networks[label] = candidate

    for attr, value in vars(workflow_object).items():
        probe(attr, value)
        if not hasattr(value, "named_module_args_dict") and hasattr(value, "get_model"):
            try:
                probe(attr, value.get_model(train=workflow == "train"))
            except Exception:  # nosec B112 - a loader that cannot build outside setup is simply skipped
                continue
    return {
        label: [
            {
                "path": path,
                "terminal": bool(getattr(args, "_isEnd", False)),
                "module": type(module).__name__,
            }
            for path, module, args in network.named_module_args_dict()
        ]
        for label, network in networks.items()
    }


def smoke_test_component(
    *,
    classpath: str,
    kind: str,
    workspace_dir: str,
    shape: list[int] | None = None,
    init_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one component's runtime contract on dummy tensors.

    transform: asserts transform_shape() == __call__ output shape (a mismatch silently corrupts
    patch reassembly). criterion: reports Tensor-vs-tuple return (loss vs metric convention) and
    whether backward() works. Runs in the caller's spawn subprocess (never the server process);
    imports workspace code, so still only run it on trusted code.
    """
    kind_defaults = {
        "transform": "konfai.data.transform",
        "criterion": "konfai.metric.measure",
        "loss": "konfai.metric.measure",
        "metric": "konfai.metric.measure",
    }
    if kind not in kind_defaults:
        raise ValueError(f"Unsupported kind '{kind}'. Expected one of {sorted(kind_defaults)}.")
    env_updates = {"KONFAI_CONFIG_MODE": "Import", "CUDA_VISIBLE_DEVICES": ""}
    with _runtime_context(cwd=Path(workspace_dir).resolve(), env_updates=env_updates):
        _ensure_local_imports()
        _purge_workspace_modules(Path(workspace_dir))
        import torch
        from konfai.utils.utils import get_module

        dims = [int(value) for value in (shape or [1, 8, 8, 8])]
        payload: dict[str, Any] = {"classpath": classpath, "kind": kind, "shape": dims}
        try:
            module, name = get_module(classpath, kind_defaults[kind])
            instance = getattr(module, name)(**(init_kwargs or {}))
        except Exception as exc:
            return {
                **payload,
                "ok": False,
                "stage": "construct",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        try:
            if kind == "transform":
                from konfai.utils.dataset import Attribute

                predicted = [int(v) for v in instance.transform_shape("SMOKE", "case_0", list(dims), Attribute())]
                result = instance("case_0", torch.rand(dims), Attribute())
                actual = [int(v) for v in result.shape]
                payload.update(
                    {
                        "ok": actual == predicted,
                        "stage": "contract",
                        "predicted_shape": predicted,
                        "actual_shape": actual,
                        "dtype": str(result.dtype),
                    }
                )
                if not payload["ok"]:
                    payload["error"] = (
                        "transform_shape() does not match the __call__ output shape - patch planning "
                        "would silently corrupt reassembly. Fix transform_shape to predict the shape exactly."
                    )
            else:
                output = torch.rand(dims, requires_grad=True)
                result = instance(output, torch.rand(dims))
                if isinstance(result, tuple):
                    payload.update({"ok": True, "stage": "contract", "returns": "tuple", "behaves_as": "metric"})
                else:
                    payload.update({"ok": True, "stage": "contract", "returns": "tensor", "behaves_as": "loss"})
                    payload["value"] = float(result.detach().mean())
                    try:
                        result.mean().backward()
                        payload["backward_ok"] = True
                    except Exception as exc:
                        # A loss that returns a Tensor but cannot backprop cannot train a model: this is a
                        # contract failure, so propagate it into ok (the caller branches on ok alone).
                        payload["backward_ok"] = False
                        payload["backward_error"] = str(exc)
                        payload["ok"] = False
                        payload["error"] = (
                            "The criterion returned a loss Tensor but backward() failed, so it cannot train "
                            f"a model ({payload['backward_error']}). Make its output differentiable."
                        )
        except Exception as exc:
            return {
                **payload,
                "ok": False,
                "stage": "call",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        return payload


def _force_single_process_in_config(config_path: Path) -> int:
    """Set every ``num_workers`` of a (scratch) config to 0 and drop the worker-only loader knobs, in place.

    Returns the largest ``num_workers`` the config asked for: the worker-spawn check still needs the request."""
    from ruamel.yaml import YAML

    yaml = YAML()
    try:
        data = yaml.load(config_path.read_text(encoding="utf-8"))
    except Exception:  # not our YAML to judge here: the build reports it
        return 0

    changed = False
    requested = 0

    def walk(node: Any) -> None:
        nonlocal changed, requested
        if isinstance(node, dict):
            if node.get("num_workers") not in (None, 0):
                if isinstance(node["num_workers"], int):
                    requested = max(requested, node["num_workers"])
                node["num_workers"] = 0
                changed = True
            for key in ("prefetch_factor", "persistent_workers"):
                if key in node:
                    node.pop(key)
                    changed = True
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(data)
    if changed:  # a config asking for no worker is read as written, byte for byte
        with config_path.open("w", encoding="utf-8") as handle:
            yaml.dump(data, handle)
    return requested


def _force_single_process_loading(workflow_object: Any) -> int:
    """Force num_workers=0 on the dataset before setup builds the dataloader; return the requested value.

    The validation subprocess is daemonic (run_api_in_subprocess), and daemonic processes cannot spawn
    children, so a DataLoader with num_workers>0 (the default on the streaming path) would raise
    'daemonic processes are not allowed to have children'. Loading single-process also means the real
    error surfaces here instead of being masked by a dying worker. Guarded so a core rename degrades
    gracefully rather than crashing the dry-run. The original ``num_workers`` is returned so the caller
    can run the worker-spawn picklability check only when the real run would actually spawn workers.
    """
    dataset = getattr(workflow_object, "dataset", None)
    requested = 0
    # the source resolves its loader arguments again at setup from _num_workers: force the request itself, not
    # only the dictionary it was last written to
    for name in ("resolved_num_workers", "_num_workers"):
        value = getattr(dataset, name, None)
        if isinstance(value, int):
            requested = max(requested, value)
            setattr(dataset, name, 0)
    for name, off in (("_prefetch_factor", None), ("_persistent_workers", None)):
        if hasattr(dataset, name):
            setattr(dataset, name, off)
    args = getattr(dataset, "dataLoader_args", None)
    if isinstance(args, dict):
        requested = max(requested, int(args.get("num_workers", 0) or 0))
        args["num_workers"] = 0
        args.pop("prefetch_factor", None)  # invalid when num_workers == 0
        args.pop("persistent_workers", None)
    return requested


def _check_worker_spawn_picklability(workflow_object: Any, requested_num_workers: int) -> dict[str, Any]:
    """Pre-flight the exact operation a real num_workers>0 run performs: pickling the dataset for spawn.

    Validation loads single-process, so an unpicklable dataset member (an open file handle, a lambda in
    a transform, a SimpleITK object) passes validation and then kills the DataLoader workers at the real
    run's setup: the classic "validation passes, training crashes" gap. ``pickle.dumps`` on each
    dataloader's dataset reproduces the spawn transfer without spawning anything.
    """
    result: dict[str, Any] = {"requested_num_workers": requested_num_workers, "checked": False}
    if requested_num_workers <= 0:
        return result
    import pickle  # nosec B403 - dumps only: it probes what a DataLoader worker would receive

    datasets: list[Any] = []
    for group in getattr(workflow_object, "dataloader", []) or []:
        loaders = group if isinstance(group, (list, tuple)) else [group]
        datasets.extend(dataset for dataset in (getattr(dl, "dataset", None) for dl in loaders) if dataset)
    for dataset in datasets:
        try:
            pickle.dumps(dataset)
        except Exception as exc:
            result.update(
                checked=True,
                picklable=False,
                error=f"{type(exc).__name__}: {exc}",
                hint=(
                    f"The config requests Dataset.num_workers={requested_num_workers}: the real run will "
                    "spawn DataLoader workers by pickling this dataset, and that pickling fails, so "
                    "training would die at setup with a masked worker crash. Make every dataset/transform "
                    "attribute picklable (no lambdas, open handles, or SimpleITK objects kept on self), "
                    "or set Dataset.num_workers: 0."
                ),
            )
            return result
    result.update(checked=True, picklable=True, datasets=len(datasets))
    return result


def _run_one_train_step(workflow_object: Any) -> dict[str, Any]:
    """Run ONE forward (+ best-effort backward) on ONE batch to catch runtime-only config errors.

    setup() builds the dataloader but never runs a step, so loss/target dtype and shape mismatches, an
    outputs_criterions key that does not resolve to a produced output, and a detached loss all surface
    only at run time. This mirrors `_Trainer.run`'s dataset load plus `_Trainer.train`'s load-bearing
    steps (forward via Measure.update, backward) WITHOUT building _Trainer, so no SummaryWriter/checkpoint
    is written. It runs single-process
    (num_workers forced to 0 before setup) and CPU-only (CUDA_VISIBLE_DEVICES="" is set by the caller),
    so the real error is not masked by a dying DataLoader worker. It couples to core internals (Model/
    NetState/Network.backward); the attribute guards below degrade to a clear message instead of a crash
    if the core training API moves.
    """
    import torch
    from konfai.network.network import Model, NetState

    torch.manual_seed(0)
    if not hasattr(workflow_object, "dataloader") or not hasattr(workflow_object, "model"):
        return {"ran": False, "reason": "workflow object exposes no dataloader/model after setup; train_step skipped."}
    rank0 = workflow_object.dataloader[0]
    train_dl = rank0[0] if isinstance(rank0, (list, tuple)) else rank0
    model = Model(workflow_object.model)
    model.train()
    model.module.set_state(NetState.TRAIN)
    train_dl.dataset.load("Train")  # mirrors _Trainer.run's dataset load before the first step
    batch_sample = next(iter(train_dl))
    model(batch_sample)  # forward: runs the module graph AND computes every loss via Measure.update
    result: dict[str, Any] = {"ran": True, "forward": True}
    try:
        model.module.backward(model)  # backward + optimizer step (no-op if scaler/optimizer unset)
        result["backward"] = True
    except Exception as exc:  # a detached/non-differentiable loss surfaces here, not a config-build error
        result["backward"] = False
        result["backward_error"] = f"{type(exc).__name__}: {exc}"[:300]
    return result


def plan_transform_api(
    *,
    workspace_dir: str,
    config: str,
    ranks: int = 1,
    overwrite: bool = False,
    scratch_path: str | None = None,
) -> dict[str, Any]:
    """Child entrypoint for the TRANSFORM dry-run: plan every case for ``ranks`` processes, write nothing.

    The plan is the workflow's own verdict, not a prediction (it opens and removes a real
    region-write on each destination), so it is the one thing an agent should read before launching
    a job that writes a dataset. Runs in a spawn child like every other workflow API: the config is
    rewritten in place by KonfAI's own binder, so it reads a scratch copy beside the original.
    """
    from konfai.transformer import Transformer, build_transform

    config_path = Path(config).resolve()
    workspace = Path(workspace_dir).resolve()
    with (
        _runtime_context(cwd=workspace, env_updates={"KONFAI_VERBOSE": "False"}),
        scratch_config(config_path, scratch_path) as scratch,
    ):
        _ensure_local_imports()
        _purge_workspace_modules(workspace)
        workflow = cast(
            Transformer,
            build_transform(
                transform_file=scratch,
                transforms_dir=(workspace / "Transforms").resolve(),
            ),
        )
        plan = workflow.compute_plan(max(1, int(ranks)), bool(overwrite))
    counts: dict[str, int] = {}
    for entry in plan.entries:
        counts[entry.verdict] = counts.get(entry.verdict, 0) + 1
    return {
        "ok": True,
        "config_path": str(config_path),
        "report": plan.report(),
        "verdict_counts": counts,
        "budget_bytes": plan.budget_bytes,
        "budget": plan.budget_desc,
        "world_size": plan.world_size,
        # The entries a reader has to act on. STREAM lines are the expected case and would drown them.
        "needs_attention": [
            {
                "case": entry.case,
                "group_src": entry.group_src,
                "group_dest": entry.group_dest,
                "verdict": entry.verdict,
                "reason": entry.reason,
                "working_set_bytes": entry.working_set_bytes,
            }
            for entry in plan.entries
            if entry.verdict in ("WHOLE-VOLUME", "REFUSED")
        ][:50],
        "over_budget": [entry.case for entry in plan.budget_violations()],
    }


def validate_workflow_api(
    *,
    workflow: str,
    level: str,
    workspace_dir: str,
    config: str,
    models: list[str] | None = None,
    single_process: bool = False,
    validate_root: str | None = None,
    collect_model_outputs: bool = False,
    scratch_path: str | None = None,
) -> dict[str, Any]:
    """Child entrypoint that builds (and optionally sets up / one-steps) a workflow, and puts back what it touched.

    Levels: 'instantiate' builds the workflow object, 'setup' also builds datasets/dataloaders,
    'train_step' additionally runs one forward+backward on one batch. The authored config bytes are
    snapshotted and restored, and all outputs go to a throwaway validate root, with one exception.
    ``workflow='transform'`` at ``level='setup'`` runs ``Transformer.setup``, whose plan opens and
    removes a real region-write probe on every destination the config's Write/Save stages name: those
    are the author's own stores, not the validate root. A directory store gets a probe case created
    then removed; a single-file store (h5) is created if it was not already there. ``run_transform(dry_run=True)``
    is the tool for a plan.
    """
    from konfai.evaluator import build_evaluate
    from konfai.predictor import build_predict
    from konfai.trainer import build_train
    from konfai.transformer import build_transform
    from konfai.utils.runtime import State

    resolved_validate_root = (
        Path(validate_root).resolve()
        if validate_root is not None
        else Path(os.environ["KONFAI_MCP_VALIDATE_ROOT"]).resolve()
    )
    resolved_validate_root.mkdir(parents=True, exist_ok=True)
    validate_checkpoints = resolved_validate_root / "Checkpoints"
    validate_statistics = resolved_validate_root / "Statistics"
    validate_predictions = resolved_validate_root / "Predictions"
    validate_evaluations = resolved_validate_root / "Evaluations"
    validate_transforms = resolved_validate_root / "Transforms"
    for path in (
        validate_checkpoints,
        validate_statistics,
        validate_predictions,
        validate_evaluations,
        validate_transforms,
    ):
        path.mkdir(parents=True, exist_ok=True)
    env_updates = {
        "KONFAI_VERBOSE": "False",
        "KONFAI_OVERWRITE": "True",
        "CUDA_VISIBLE_DEVICES": "",
    }

    # Building a workflow runs KonfAI with KONFAI_CONFIG_MODE='Done', whose Config.__exit__ rewrites
    # the config file it reads (materialising every default). Validation is side-effect-free on the
    # agent's authored config because it reads a scratch copy beside it, never the original.
    config_path = Path(config).resolve()

    with (
        _runtime_context(cwd=Path(workspace_dir).resolve(), env_updates=env_updates),
        scratch_config(config_path, scratch_path) as scratch,
    ):
        _ensure_local_imports()
        # Runs in the spawn subprocess (never the server process): purge cached workspace imports so an
        # edited Model.py/Loss.py is re-imported fresh instead of silently validating stale code.
        _purge_workspace_modules(Path(workspace_dir))
        # This daemonic child cannot spawn loader workers: the scratch copy asks for none, whatever the
        # config says (the real run keeps its num_workers; worker_spawn_check pre-flights that path).
        requested_in_config = _force_single_process_in_config(scratch)
        try:
            if single_process:
                _apply_single_process_patches()

            if workflow == "train":
                workflow_object = build_train(
                    command=State.TRAIN,
                    config=scratch,
                    checkpoints_dir=validate_checkpoints,
                    statistics_dir=validate_statistics,
                )
            elif workflow == "prediction":
                dummy_model = resolved_validate_root / "dummy_prediction_model.pt"
                if models is None:
                    dummy_model.write_text("konfai-mcp validation placeholder\n", encoding="utf-8")
                workflow_object = build_predict(
                    models=[Path(model).resolve() for model in (models or [str(dummy_model)])],
                    prediction_file=scratch,
                    predictions_dir=validate_predictions,
                )
            elif workflow == "evaluation":
                workflow_object = build_evaluate(
                    evaluations_file=scratch,
                    evaluations_dir=validate_evaluations,
                )
            elif workflow == "transform":
                workflow_object = build_transform(
                    transform_file=scratch,
                    transforms_dir=validate_transforms,
                )
            else:
                raise ValueError(f"Unsupported validation workflow: {workflow}")

            payload: dict[str, Any] = {
                "ok": True,
                "workflow": workflow,
                "level": level,
                "object_type": type(workflow_object).__name__,
                "name": getattr(workflow_object, "name", None),
                "config_path": str(Path(config).resolve()),
            }
            if collect_model_outputs:
                payload["model_outputs"] = _collect_model_outputs(workflow_object, workflow)
            if level in ("setup", "train_step"):
                requested_num_workers = max(requested_in_config, _force_single_process_loading(workflow_object))
                workflow_object.setup(1)
                loaders = getattr(workflow_object, "dataloader", []) or []
                payload["setup"] = {
                    "dataloaders": len(loaders),
                    "world_size": getattr(workflow_object, "size", None),  # processes the run would spawn
                    # how long a run is, before it is launched: batches per epoch of each loader, AS BUILT HERE
                    # one list per rank (setup(1): one rank), training's loader then validation's when there is one
                    "iterations_per_epoch": [len(dl) for rank in loaders for dl in rank if hasattr(dl, "__len__")],
                    "iterations_note": "training first, then validation when the split has one; "
                    "counted on the data this check built (a reduced sample when the check "
                    "subsamples): the run's own count is its cases times patches over the batch size",
                }
                payload["worker_spawn_check"] = _check_worker_spawn_picklability(workflow_object, requested_num_workers)
            if level == "train_step" and workflow == "train":
                payload["train_step"] = _run_one_train_step(workflow_object)
            return payload
        except KonfAIError as exc:
            # A designed refusal names what to change; the traceback would only bury it, except under
            # KONFAI_DEBUG=1, as on the CLI. The binder also wraps any exception raised while building
            # an object: that crash keeps its trace.
            refusal: dict[str, Any] = {"ok": False, "error_type": type(exc).__name__, "error": str(exc).strip()}
            cause = exc.__cause__
            while isinstance(cause, KonfAIError):
                cause = cause.__cause__
            if cause is not None or env_flag("KONFAI_DEBUG", False):
                refusal["traceback"] = traceback.format_exc()
            return refusal
        except Exception as exc:
            return {
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
