# Copyright (c) 2025 Valentin Boussot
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

"""``konfai-apps check APP``: what an app supports, each capability run as a user runs it.

One line a capability: ``ok``, ``FAILED``, or ``n/a`` with why the app has none of it or why it was not run.

- **app.json**, each config (``konfai <WORKFLOW> --check``), **weights** (safetensors) and **settings**
  (``konfai-apps show``) are read from the app alone;
- **infer**, **streaming**, **ensemble** and **test-time copies** run the app on a case: the one ``-i`` gives, or a
  small gray volume made here from the inputs app.json declares;
- **eval** and **fine-tune** also take a reference: ``--gt``, or the app's own output, which says that they run, not
  how good the app is.

**streaming** says how far KonfAI streamed the case, in the words of the run's own log: ``streamed`` (bounded
memory from the read to the write), ``buffered`` (a part of the chain holds the case) or held ``whole``, with the
stage that keeps it there; and the streamed run must write the values of the run held whole.

Every command is a process of its own, so one killed for memory fails its line and the check goes on. With ``-o``
the report (``check.json``), each command's log and its outputs are kept.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess  # nosec B404
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from ruamel.yaml.error import YAMLError

from .app_repository import (
    WEIGHTS,
    LocalAppRepository,
    _resolve_local_app_path,
    get_app_repository_info,
)
from .errors import AppRepositoryError
from .presets import split_preset

_KONFAI = "import sys; from konfai.main import main; sys.argv[0] = 'konfai'; main()"
_WORKFLOWS = {"Predictor": "PREDICTION", "Evaluator": "EVALUATION", "Trainer": "TRAIN"}
_OPTIONAL = ("Evaluation.yml", "Uncertainty.yml")
_STREAMING = re.compile(
    r"^\[KonfAI\] streaming: case '[^']*' (takes the \S+ path: )?(.+?)\.?(?: Reported once per reason\.)?$", re.M
)
_READ_WHOLE = re.compile(r"^\[KonfAI\] (\S+): a patch cannot be read as a region, so a case is (materialized.+)$", re.M)
_TOO_LIGHT = "too light for slab streaming to pay"
#: A level of streaming and the words of KonfAI's notes that tell it, the furthest from streaming first: a case whose
#: plan streams and whose pipe then falls back to a buffer is buffered.
_LEVELS = {"whole": "whole-volume path", "buffered": "buffer", "streamed": "streamed path"}


class Report:
    """The lines of a check, printed as they come and written to ``out`` after each: a check killed leaves what it
    found."""

    def __init__(self, out: Path, head: dict[str, Any]) -> None:
        self.lines: list[dict[str, str]] = []
        self.passed, self.out, self.head = True, out, head

    def __call__(self, capability: str, ok: bool | None, detail: str = "") -> bool:
        """``ok``: True, False (FAILED) or None (n/a)."""
        status = {True: "ok", False: "FAILED", None: "n/a"}[ok]
        self.lines.append({"capability": capability, "status": status, "detail": detail})
        self.passed &= ok is not False
        print(f"{capability}: {status}{' - ' + detail if detail else ''}", flush=True)
        self.out.write_text(json.dumps({**self.head, "lines": self.lines, "passed": self.passed}, indent=1) + "\n")
        return bool(ok)


def killed(code: int) -> str:
    """Why a command ended by a signal (negative, or 128 + the signal through a shell), or "": SIGKILL is what the
    out-of-memory killer sends."""
    number = -code if code < 0 else code - 128 if 128 < code < 160 else 0
    if not number:
        return ""
    return "killed (memory)" if number == 9 else f"killed (signal {number})"


def _end(process: subprocess.Popen) -> None:
    """Kill ``process`` and what it started (on Windows, which has no process group to signal, it alone)."""
    if hasattr(os, "killpg"):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    else:
        process.kill()
    process.wait()


def _run(
    command: list[str], log: Path, timeout: float, env: dict[str, str] | None = None, cwd: Path | None = None
) -> tuple[int, str]:
    """``command`` with its output in ``log``: its exit code and the end of what it said. One that runs out of time is
    ended with every process it started, which would otherwise keep the device the next line needs."""
    with open(log, "w", encoding="utf-8") as stream:
        try:
            process = subprocess.Popen(  # nosec B603
                command,
                env=env,
                cwd=cwd or log.parent,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as error:  # no such runner
            return 127, f"{command[0]}: {error}"
        try:
            code = process.wait(timeout)
        except BaseException as error:  # Ctrl-C too: the command is in a session of its own, which the terminal misses
            _end(process)
            if not isinstance(error, subprocess.TimeoutExpired):
                raise
            return 124, f"timed out after {timeout:.0f} s"
    tail = " | ".join(log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:])[-400:]
    why = killed(code)
    return code, f"{why}: {tail}" if why else tail or (f"exit code {code}, nothing said" if code else "")


def streaming(log: str) -> tuple[str, str]:
    """How far the run of ``log`` streamed its case, and what KonfAI said of it: ``streamed`` (slab by slab into the
    output), ``buffered`` (a part of the chain holds the case), ``whole`` (the output assembled whole), or ``unsaid``
    for a run whose outputs KonfAI streams none of (a layer written on its own grid, a file the model writes)."""
    found = list(dict.fromkeys(_STREAMING.findall(log)))
    level = next(
        (level for level, mark in _LEVELS.items() if any(mark in path + note for path, note in found)), "unsaid"
    )
    notes = [note for _path, note in found]
    reads = [f"{group} is {refusal.rstrip('.')}" for group, refusal in dict.fromkeys(_READ_WHOLE.findall(log))]
    if reads and level == "streamed":  # written slab by slab, from an input held whole
        level = "buffered"
    return level, "; ".join(notes + reads)


def _read(path: Path) -> tuple[np.ndarray, Any]:
    from .ensemble import entry_of

    dataset, group, case = entry_of(path)
    return dataset.read_data(group, case)


def unsound(path: Path, terminology: set[int], grid: tuple[tuple[int, ...], np.ndarray] | None) -> str | None:
    """Why an output is not sound, or None: a label map's labels named by the app, an image finite everywhere, and
    either on the grid of the case's first input when both have one."""
    from .ensemble import _geometry

    data, header = _read(path)
    if np.issubdtype(data.dtype, np.integer):
        unnamed = sorted({int(label) for label in np.unique(data)} - {0} - terminology) if terminology else []
        if unnamed:
            return f"{path.name} holds labels app.json's terminology does not name: {unnamed[:10]}"
    elif not np.isfinite(data).all():
        return f"{path.name} holds non-finite values"
    geometry = _geometry(header)
    if grid is not None and geometry is not None:
        shape, reference = grid
        if data.shape[1:] != shape or not np.allclose(geometry, reference, rtol=1e-4, atol=1e-3):
            return f"{path.name} is not on the input's grid: {data.shape[1:]} for {shape}"
    return None


def apart(ours: Path, theirs: Path) -> tuple[float, str]:
    """How far two outputs lie from each other, and in words: the share of pixels apart for a label map, the L2
    distance relative to ``theirs`` otherwise."""
    a, b = _read(ours)[0], _read(theirs)[0]
    if a.shape != b.shape:
        return float("inf"), f"{ours.name}: shapes {a.shape} and {b.shape}"
    if np.issubdtype(a.dtype, np.integer) and np.issubdtype(b.dtype, np.integer):
        share = float((a != b).mean())
        return share, f"{ours.name}: {share:.2%} of the pixels differ"
    difference = a.astype(np.float64) - b.astype(np.float64)
    distance = float(np.linalg.norm(difference) / (np.linalg.norm(b.astype(np.float64)) or 1.0))
    return distance, f"{ours.name}: relative L2 {distance:.2g}, largest difference {np.abs(difference).max():.3g}"


def furthest(ours: dict[str, Path], theirs: dict[str, Path]) -> tuple[float, str]:
    """The largest distance between the outputs two runs wrote under one name; infinite when they wrote none alike."""
    shared = sorted(set(ours) & set(theirs))
    if not shared or set(ours) != set(theirs):
        return float("inf"), f"the two runs wrote {sorted(ours)} and {sorted(theirs)}"
    return max(apart(ours[name], theirs[name]) for name in shared)


def scores(evaluation: Path) -> dict[str, float | None]:
    """Each metric's mean in the aggregates an evaluation wrote; None for one with no value (NaN is written null)."""
    found: dict[str, float | None] = {}
    for file in evaluation.rglob("Metric_*.json"):
        for name, stats in json.loads(file.read_text(encoding="utf-8")).get("aggregates", {}).items():
            mean = stats.get("mean") if isinstance(stats, dict) else None
            found[name] = float(mean) if isinstance(mean, int | float) and np.isfinite(mean) else None
    return found


def make_case(inputs: dict[str, dict[str, Any]], folder: Path) -> list[list[Path | str]] | None:
    """A case for the ``inputs`` app.json declares, up to the last it requires: a ball of gray blocks in air, 64 pixels
    a side, moved a little from one volume to the next, and the ball as a mask. None when a required input is neither."""
    from konfai.utils.dataset import Attribute, Dataset

    last = max((i for i, value in enumerate(inputs.values()) if value.get("required")), default=0)
    declared = list(inputs.items())[: last + 1]
    if any(value["volume_type"] not in ("VOLUME", "SEGMENTATION") for _name, value in declared):
        return None
    header = Attribute()
    for key, vector in (("Origin", np.zeros(3)), ("Spacing", np.full(3, 1.5)), ("Direction", np.eye(3).ravel())):
        header[key] = vector
    ball = np.sum(np.square(np.indices((1, 64, 64, 64))[1:] - 31.5), axis=0) < 28**2
    blocks = np.random.default_rng(0).integers(-100, 300, (1, 8, 8, 8)).repeat(8, 1).repeat(8, 2).repeat(8, 3)
    volume = np.where(ball, blocks, -1000).astype(np.int16)
    dataset = Dataset(str(folder), "mha")
    for shift, (name, value) in enumerate(declared):
        mask = value["volume_type"] == "SEGMENTATION"
        dataset.write(name, "CASE", ball.astype(np.uint8) if mask else np.roll(volume, 2 * shift, -1), header)
    return [[folder / "CASE" / f"{name}.mha"] for name, _value in declared]


def stage_training(config: Path, image: Path, reference: Path, folder: Path) -> None:
    """The case as Config.yml's dataset reads it, twice (a training and a validation case): each input group the
    image, every other group the reference."""
    from konfai.utils.dataset import Dataset
    from ruamel.yaml import YAML

    dataset = YAML(typ="safe").load(config.read_text(encoding="utf-8"))["Trainer"]["Dataset"]
    spec = dataset["dataset_filenames"][0]
    staged = Dataset(str(folder), spec.split(":")[-1] if ":" in spec else "mha")
    case_image, case_reference = _read(image), _read(reference)
    for case in ("CASE_000", "CASE_001"):
        for group, source in dataset["groups_src"].items():
            is_input = any((dest or {}).get("is_input", True) for dest in (source.get("groups_dest") or {}).values())
            staged.write(group, case, *(case_image if is_input else case_reference))


def check(
    reference: str,
    inputs: list[list[Path | str]] | None = None,
    gt: list[list[Path | str]] | None = None,
    output: Path | None = None,
    gpu: list[int] | None = None,
    cpu: int | None = None,
    fine_tune: bool = True,
    timeout: float = 7200.0,
) -> bool:
    """Check app ``reference`` (``repo:app`` or a local folder), on the case ``inputs`` and ``gt`` name when given;
    whether no line FAILED."""
    import konfai

    from .app import volumes

    with contextlib.ExitStack() as stack:
        work = output or Path(stack.enter_context(tempfile.TemporaryDirectory()))
        work.mkdir(parents=True, exist_ok=True)
        if any(work.iterdir()):
            raise AppRepositoryError(f"'{work}' is not empty.", "Give check a folder of its own (-o).")
        logs = work / "logs"
        logs.mkdir()
        report = Report(work / "check.json", {"app": reference, "konfai": konfai.__version__})
        device = ["--gpu", *map(str, gpu)] if gpu else ["--cpu", str(cpu)] if cpu else []

        def apps(name: str, arguments: list[str], more: dict[str, str] | None = None) -> tuple[int, str]:
            """konfai-apps with ``arguments``, by the interpreter that runs this check, logged as ``name``."""
            env = {**os.environ, **more} if more else None
            return _run([sys.executable, "-m", "konfai_apps", *arguments], logs / f"{name}.log", timeout, env)

        try:
            info = get_app_repository_info(reference, False)
            if not isinstance(info, LocalAppRepository):
                raise AppRepositoryError(f"'{reference}' is not a local or Hugging Face app.")
            # every file but the weights, those a cache filled by an earlier command lacks included
            names = info._fetched(info._all_repo_filenames())
            files = {name: info._download(name) for name in names}
            tabs = (*info.get_evaluations_inputs(), *info.get_uncertainties_inputs())
            declared = ["Prediction.yml", *dict.fromkeys(tab.evaluation_file for tab in tabs)]
            # each config as a run finds it; Config.yml is read at the app's root alone
            found = {name: info._find_repo_filename(name, names) for name in (*declared, *_OPTIONAL)}
        except Exception as error:  # an app that does not load says why, whatever raised it
            report("app.json", False, " ".join(str(error).split()))
            return _verdict(report)
        # Each command runs in a folder of its own, where a relative path would name nothing.
        bare, preset = split_preset(reference)
        if (folder := _resolve_local_app_path(bare)) is not None:
            reference = f"{folder}#{preset}" if preset else str(folder)
        manifest = info._manifest
        models = info.get_checkpoints_name()
        problems = [f"no {key}" for key in ("inputs", "outputs") if not manifest.get(key)]
        if manifest.get("task") == "segmentation" and not info.get_terminology():
            problems.append("a segmentation without a terminology")
        report("app.json", not problems, "; ".join(problems))

        for name in declared:
            if found[name] is None:
                report(name, False, "missing")
        known = {"Config.yml", *found.values()}
        own = work / "configs"  # the app's configs and code, which --init rewrites
        for name, path in files.items():
            (own / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, own / name)
        for name, path in sorted(files.items()):
            if name not in known and path.suffix not in (".yml", ".yaml"):
                continue
            try:
                workflow = _workflow(path)
            except (UnicodeDecodeError, YAMLError) as error:
                report(name, False, f"not read as YAML: {' '.join(str(error).split())}")
                continue
            if workflow is None:
                if name in known:
                    report(name, False, f"none of {', '.join(_WORKFLOWS)} at its root")
                continue
            code, tail = _run(
                [sys.executable, "-c", _KONFAI, workflow, "--check", "-c", str(path)],
                logs / f"{name.replace('/', '_')}.log",
                timeout,
            )
            said = (
                tail.split(" | ")[-1]
                if code
                else unstated(own / name, workflow, logs / f"init_{path.name}.log", timeout)
            )
            report(name, not said, said)

        if not models:
            report("weights", None, "the app has no weights of its own")
        else:
            said = weights_faults(info, models, files["app.json"].parent)
            report("weights", not said, said or f"{len(models)} as safetensors")

        code, tail = apps("show", ["show", reference])
        presets = len(manifest.get("presets") or {})
        report("settings", code == 0, tail if code else f"konfai-apps show, {presets} preset(s)")

        runs = ("infer", "streaming", "eval", "uncertainty", "ensemble", "test-time copies", "fine-tune")
        made = not inputs
        inputs = inputs or make_case(manifest.get("inputs") or {}, work / "case")
        if not inputs:
            for capability in runs:
                report(capability, None, "not run: no case can be made for this app's inputs, give one (-i)")
            return _verdict(report)

        given = [argument for group in inputs for argument in ("-i", *map(str, group))]
        truth = [argument for group in gt or [] for argument in ("--gt", *map(str, group))]
        copies = int(manifest.get("tta", 0))
        # What one run can stack for Uncertainty.yml: its models, or its test-time copies, which konfai-apps runs
        # none of unless told.
        stacked = found["Uncertainty.yml"] is not None and (len(models) > 1 or copies > 0)
        extra = ["--tta", str(copies)] if stacked and len(models) <= 1 else []
        terminology = set(info.get_terminology() or {})
        first = inputs[0][0]
        try:
            from .ensemble import _geometry, entry_of

            dataset, group, case = entry_of(Path(first))
            shape, header = dataset.get_infos(group, case)  # the header alone: the case may not fit in memory
            geometry = _geometry(header)
            grid = (tuple(shape[1:]), geometry) if geometry is not None else None
        except Exception:  # a URI, a folder of cases, a transform: no grid to hold the outputs to
            grid = None

        def infer(name: str, app: str = reference, more: dict[str, str] | None = None, flags: list[str] | None = None):
            """One inference on the case into ``work/name``: its exit code, the end of its log, what it wrote but
            the stack, and its stack."""
            flags = [*extra, *["-uncertainty"] * stacked] if flags is None else flags
            code, tail = apps(name, ["infer", app, *given, "-o", str(work / name), *flags, *device], more)
            from .ensemble import is_stack

            wrote = volumes(work / name) if code == 0 else {}
            kept = next((path for path in wrote.values() if is_stack(path)), None)
            return code, tail, {key: path for key, path in wrote.items() if path is not kept}, kept

        def faulty(code: int, tail: str, wrote: dict[str, Path]) -> str | None:
            """Why a run's outputs do not stand, or None."""
            if code or not wrote:
                return tail if code else "wrote no output"
            return next((why for path in wrote.values() if (why := unsound(path, terminology, grid))), None)

        code, tail, written, kept = infer("infer")
        why = faulty(code, tail, written)
        on = " on a made gray volume (-i gives a real case)" if made else ""
        inferred = report("infer", not why, f"{why}{on and ';' + on}" if why else f"{len(written)} output(s){on}")
        if not inferred:
            for capability in runs[1:]:
                report(capability, None, "no inference to go on")
            return _verdict(report)

        level, said = streaming((logs / "infer.log").read_text(encoding="utf-8", errors="replace"))
        streamed, whole = written, None
        if level == "whole" and _TOO_LIGHT in said:  # a light case is held whole by choice: made to stream, it may
            whole = written
            code, tail, streamed, _ = infer("streamed", more={"KONFAI_STREAM_WORTH_THRESHOLD": "0"})
            level, said = streaming((logs / "streamed.log").read_text(encoding="utf-8", errors="replace"))
            if code:
                level, said = "failed", tail
        if level == "failed":
            report("streaming", False, f"made to stream, the run fails: {said}")
        elif level == "whole":
            report("streaming", None, f"held whole: {said}")
        elif level == "unsaid":
            report("streaming", None, "KonfAI streams none of this app's outputs" + (f"; {said}" if said else ""))
        else:
            if whole is None:
                code, tail, whole, _ = infer("whole", more={"KONFAI_STREAMED_WRITES": "0"})
            how = f"{level} ({said})" if said else level
            if not whole:  # fitting where the whole volume does not is what streaming is for
                report("streaming", True, f"{how}; held whole, the case does not run: {tail}")
            else:
                distance, words = furthest(streamed, whole)
                report(
                    "streaming",
                    distance == 0,
                    f"{how}; " + ("the same values as held whole" if distance == 0 else words),
                )

        prediction = written[sorted(written)[0]]
        borrowed = not gt and manifest.get("task") != "registration"  # a field is no reference for a pair
        if borrowed:
            gt, truth = [[prediction]], ["--gt", str(prediction)]
        against = " against its own output (--gt gives a real reference)" if borrowed else ""
        if found["Evaluation.yml"] is None:
            others = sorted(key.evaluation_file for key in info.get_evaluations_inputs())
            report("eval", None, "no Evaluation.yml" + (f": {others} take inputs of their own" if others else ""))
        elif not truth:
            report("eval", None, "not run: give the case's reference (--gt)")
        else:
            code, tail = apps(
                "eval", ["eval", reference, "-i", str(prediction), *truth, "-o", str(work / "eval"), *device]
            )
            scored = scores(work / "eval")
            finite = sorted(name for name, value in scored.items() if value is not None)
            said = f"{len(finite)} of {len(scored)} scores finite{against}"
            # an app that finds nothing in the case leaves a reference that scores nothing
            ok = code == 0 and (bool(finite) or (None if borrowed and scored else False))
            report("eval", ok, tail if code else said)

        if found["Uncertainty.yml"] is None:
            report("uncertainty", None, "no Uncertainty.yml")
        elif not stacked:
            report("uncertainty", None, "one model and no test-time copy: one run stacks nothing")
        elif kept is None:
            report("uncertainty", False, "infer -uncertainty kept no stack of its copies")
        else:
            code, tail = apps(
                "uncertainty", ["uncertainty", reference, "-i", str(kept), "-o", str(work / "uncertainty"), *device]
            )
            maps = volumes(work / "uncertainty")
            why = (
                tail
                if code
                else "no map written"
                if not maps
                else next(
                    (
                        f"{path.name} holds non-finite values"
                        for path in maps.values()
                        if not np.isfinite(_read(path)[0]).all()
                    ),
                    None,
                )
            )
            report("uncertainty", not why, why or f"{len(maps)} map(s)")

        if len(models) > 1:
            code, tail, one, _ = infer("one-model", flags=["--ensemble", "1"])
            why = faulty(code, tail, one)
            report("ensemble", not why, why or f"1 of {len(models)} models")
        else:
            report("ensemble", None, "one model" if models else "no model of its own")
        if not copies:
            report("test-time copies", None, "app.json allows none")
        elif extra:
            report("test-time copies", True, f"{copies} copies, the inference above")
        else:
            code, tail, copied, _ = infer("copies", flags=["--tta", str(copies)])
            why = faulty(code, tail, copied)
            report("test-time copies", not why, why or f"{copies} copies")

        if not fine_tune:
            report("fine-tune", None, "skipped (--no-fine-tune)")
        elif not info.is_finetunable():
            report("fine-tune", None, "no Config.yml")
        elif not models:
            report("fine-tune", None, "no weights to fine-tune")
        elif not gt:
            report("fine-tune", None, "not run: give the case's reference (--gt)")
        else:
            staged, tuned_in = work / "train", work / "tuned"
            try:
                stage_training(files["Config.yml"], Path(first), Path(gt[0][0]), staged)
            except Exception as error:  # a URI, a folder of cases: the case given, not the app, is what does not fit
                report("fine-tune", None, f"not run: the case cannot be staged to train on: {error}")
            else:
                arguments = ["fine-tune", reference, "CHECK", "-d", str(staged), "-o", str(tuned_in), "--epochs", "1"]
                code, tail = apps("fine-tune", [*arguments, *device])
                tuned = next((path.parent for path in tuned_in.rglob("app.json")), None)
                why = tail if code else "wrote no app" if tuned is None else None
                if tuned is not None and not why:
                    code, tail, again, _ = infer("tuned-infer", app=str(tuned), flags=[])
                    why = faulty(code, tail, again)
                report("fine-tune", not why, why or "one epoch, then the new app's inference")

        return _verdict(report)


def unstated(config: Path, workflow: str, log: Path, timeout: float) -> str:
    """The values a run would add to ``config``, an app's own copy (it is rewritten), or "". A published config states
    every one: its readers see the whole run, and running it changes nothing in it."""
    from konfai.utils.config import _load_tree

    def keys(node: Any, under: str = "") -> set[str]:
        if not isinstance(node, dict):
            return set()
        return {f"{under}{key}" for key in node}.union(*(keys(value, f"{under}{key}.") for key, value in node.items()))

    before = _load_tree(config)
    command = [sys.executable, "-c", _KONFAI, workflow, "--init", "-c", str(config)]
    code, tail = _run(command, log, timeout, cwd=config.parent)
    if code:
        return tail.split(" | ")[-1]
    added = sorted(keys(_load_tree(config)) - keys(before))
    if not added:
        return ""
    return f"a run adds {len(added)} key(s) ({', '.join(added[:3])}...): konfai {workflow} --init writes them"


def weights_faults(info: LocalAppRepository, models: list[str], folder: Path) -> str:
    """What is wrong with the checkpoints app.json names, or "". app.json may name one without its suffix: the file is
    the one the run would load, listed on the Hub for an app whose weights are not fetched yet."""
    held = info._all_repo_filenames()
    found = {name: info._find_repo_filename(name, held, suffix=WEIGHTS) for name in models}
    files = {name: file for name, file in found.items() if file is not None}
    faults = {
        "not safetensors": [name for name, file in files.items() if not file.endswith(".safetensors")],
        "not in the app": sorted(set(models) - set(files)),
        "not read as safetensors": [f"{n} ({why})" for n, file in files.items() if (why := _unreadable(folder / file))],
    }
    return "; ".join(f"{fault}: {', '.join(names)}" for fault, names in faults.items() if names)


def _unreadable(weights: Path) -> str | None:
    """Why a weights file beside app.json does not open as safetensors (its header alone is read), or None; None too
    for one not fetched yet, which the inference fetches."""
    from safetensors import SafetensorError, safe_open

    if not weights.is_file() or weights.suffix != ".safetensors":
        return None
    try:
        with safe_open(weights, framework="np"):
            return None
    except SafetensorError as error:
        return " ".join(str(error).split())


def _workflow(config: Path) -> str | None:
    """The workflow a config of the app is one of, told by its root; None for a file that is no workflow's."""
    from ruamel.yaml import YAML

    loaded = YAML(typ="safe").load(config.read_text(encoding="utf-8"))
    return next((name for root, name in _WORKFLOWS.items() if isinstance(loaded, dict) and root in loaded), None)


def _verdict(report: Report) -> bool:
    print("OK" if report.passed else "FAILED")
    return report.passed
