# Copyright (c) 2025-2026 Valentin Boussot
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

"""Local and remote execution helpers for packaged KonfAI Apps."""

import importlib
import inspect
import json
import os
import shutil
import signal
import subprocess  # nosec B404
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast
from urllib.parse import quote

import numpy as np
import requests
import SimpleITK as sitk
from konfai import RemoteServer, check_server
from konfai.utils import uri
from konfai.utils.config import _load_tree
from konfai.utils.dataset import (
    DENSE_TRANSFORMS_ENV,
    Attribute,
    Dataset,
    entry_files,
    is_an_image,
    is_displacement_entry,
    link_entry,
    symlink,
)
from konfai.utils.dataset.staging import entry_backend
from konfai.utils.errors import CaseReadError, DatasetManagerError, KonfAIError
from konfai.utils.runtime import MinimalLog, State, default_gpus, safe_torch_load, save_weights
from konfai.utils.utils import (
    SUPPORTED_EXTENSIONS,
    SUPPORTED_FORMATS,
    ZARR_METADATA,
    directory_volume_form,
    environment_variable,
    get_module,
    is_store_name,
    split_format_level,
    split_path_spec,
    storage_form,
)
from ruamel.yaml import YAML

from .app_repository import (
    LocalAppRepository,
    _dump_yaml,
    _load_yaml,
    get_app_repository_info,
    inputs_taken,
    written_outputs,
)
from .errors import AppRepositoryError, KonfAIAppClientError
from .options import absolute_path
from .remote_options import REMOTE_OPTION_FIELDS, collect_remote_options

# Marks the ``./Dataset`` directories konfai-apps staged: the only ones it may delete from a caller's workspace.
_STAGED_MARKER = ".konfai-apps-staged"


class CancelProcess(RuntimeError):
    """A SIGINT or a SIGTERM as an error, raised by the handlers of ``ensure_finally_on_signals`` so that the
    ``finally`` blocks run."""


@contextmanager
def ensure_finally_on_signals():
    """Inside the context, SIGINT and SIGTERM raise ``CancelProcess``, so that the ``finally`` blocks run; the handlers
    of before are back at the exit. Handlers are the process's: one use at a time."""
    old_int = signal.getsignal(signal.SIGINT)
    old_term = signal.getsignal(signal.SIGTERM)

    def _handler(signum, frame):
        raise CancelProcess(f"Received signal {signum}")

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)


# The janitor blocks on its stdin, a pipe whose write end only the process that started it (and the children
# that process forks) holds: the read returns once they are all gone, whatever ended them.
_WORKSPACE_JANITOR = "import os, shutil, sys\nos.read(0, 1)\nshutil.rmtree(sys.argv[1], ignore_errors=True)\n"


def _start_workspace_janitor(workspace_dir: Path) -> subprocess.Popen[bytes] | None:
    """Start a process that removes ``workspace_dir`` once this one has ended.

    A SIGTERM or a SIGKILL ends the process without running the ``finally`` that removes the workspace. A
    signal handler would not do: it runs between bytecodes only, so it would hold a SIGTERM back for as long
    as a C call lasts. The janitor has a session of its own, so a signal sent to this process group spares
    it; the ``finally`` kills it once it has cleaned up. POSIX only; when it cannot start, the ``finally``
    alone cleans up.
    """
    if os.name != "posix" or not sys.executable:
        return None
    try:
        return subprocess.Popen(  # nosec B603
            [sys.executable, "-S", "-c", _WORKSPACE_JANITOR, str(workspace_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd="/",
            start_new_session=True,
        )
    except OSError:
        return None


@contextmanager
def _workspace(workspace: Path) -> Iterator[None]:
    """An app's run in ``workspace``: its working directory and its imports there, and the app's modules gone with it
    (the next app in this process has a ``model.py`` too), the caller's directory back."""
    caller, loaded = os.getcwd(), set(sys.modules)
    os.makedirs(workspace, exist_ok=True)
    os.chdir(workspace)
    added = str(workspace) not in sys.path
    if added:
        sys.path.insert(0, str(workspace))
    try:
        yield
    finally:
        if added and str(workspace) in sys.path:
            sys.path.remove(str(workspace))
        for module_name in set(sys.modules) - loaded:
            source = getattr(sys.modules.get(module_name), "__file__", None)
            # realpath, not resolve: a symlink loop must not raise here and hide the error being cleaned up.
            if source and Path(os.path.realpath(source)).is_relative_to(workspace):
                del sys.modules[module_name]
        importlib.invalidate_caches()
        os.chdir(caller)


def run_distributed_app(
    func: Callable[..., None],
) -> Callable[..., None]:
    """Run an app action in a workspace of its own: a temporary folder, removed at the end even when a signal ends the
    process, or the ``tmp_dir`` the call names, which is kept. The caller's paths are resolved before the working
    directory moves there, and it is given back at the end; refused while another thread runs an app."""

    sig = inspect.signature(func)

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()

        from konfai.api import _ACTIVE, _busy

        # Held for the whole run: the working directory is the process's. Reentrant for the thread holding it (an
        # app's `needs` run inside it), refused to any other.
        if not _APP_RUN.acquire(blocking=False):
            raise _busy(f"{func.__name__}()")
        try:
            if _ACTIVE.locked():  # before the workspace: the working directory is the open session's
                raise _busy(f"{func.__name__}()")
            _run_in_workspace(func, bound)
        finally:
            _APP_RUN.release()

    return wrapper


#: The app run this process is in: it owns the working directory until it returns.
_APP_RUN = threading.RLock()


@contextmanager
def _outside_an_app_run(what: str) -> Iterator[None]:
    """Refuse ``what`` while another thread runs an app. Entered under the workflow lock, which an app run looks at once
    it holds its own: of a session and a run that start together, one sees the other."""
    from konfai.api import _busy

    if not _APP_RUN.acquire(blocking=False):
        raise _busy(what)
    _APP_RUN.release()
    yield


def checked_output(output: Path) -> Path:
    """``output`` resolved, refused before anything is computed for it where nothing can be written there."""
    output = Path(output).resolve()
    held = next(path for path in (output, *output.parents) if os.path.exists(path))  # False where it cannot look
    if not held.is_dir() or not os.access(held, os.W_OK | os.X_OK):
        raise AppRepositoryError(f"'{held}' is not a folder, or cannot be written to.", "Choose another --output.")
    return output


def _run_in_workspace(func: Callable[..., None], bound: inspect.BoundArguments) -> None:
    """``func`` run with its arguments resolved against the caller's directory, inside its workspace."""
    tmp_dir = bound.arguments.get("tmp_dir")
    auto_created = tmp_dir is None
    if auto_created:
        workspace_dir = Path(tempfile.mkdtemp(prefix="konfai_app_"))
    else:
        workspace_dir = Path(cast(str | os.PathLike[str], tmp_dir))
    workspace_dir = workspace_dir.resolve()
    janitor = None
    try:
        if auto_created:
            janitor = _start_workspace_janitor(workspace_dir)
        # Resolve every caller-supplied path against the caller's directory before chdir'ing
        # into the workspace: a relative path would otherwise be interpreted inside the
        # (possibly auto-created and then deleted) temporary workspace. A URI names a store read
        # in place: as a path it would resolve to '<cwd>/s3:/bucket/...'.
        if bound.arguments.get("output") is not None:
            bound.arguments["output"] = checked_output(bound.arguments["output"])
        for key in ("inputs", "gt", "mask"):
            value = bound.arguments.get(key)
            if value is not None:
                bound.arguments[key] = [
                    [str(p) if uri.is_uri(str(p)) else absolute_path(p) for p in group] for group in value
                ]
        if bound.arguments.get("dataset") is not None:
            bound.arguments["dataset"] = Path(bound.arguments["dataset"]).resolve()
        repository = getattr(bound.arguments.get("self"), "app_repository", None)
        with repository.held() if repository else nullcontext(), _workspace(workspace_dir), MinimalLog():
            func(*bound.args, **bound.kwargs)
    except KeyboardInterrupt:
        print("\n[KonfAI-Apps] Manual interruption (Ctrl+C)")
        raise SystemExit(130) from None
    finally:
        if auto_created:
            shutil.rmtree(str(workspace_dir), ignore_errors=True)
        if janitor is not None:
            janitor.kill()
            janitor.communicate()  # reaps it and closes the pipe


def _finetune_target_has_loss(model_subtree: Any) -> bool:
    """Whether a resolved ``Trainer.Model`` subtree attaches at least one real training loss.

    A RESUME whose model has ``outputs_criterions: None`` leaves ``network.measure is None``: the trainer
    runs forward-only, updates no weights, yet still writes back a checkpoint identical to its input. Scan
    every ``outputs_criterions`` in the subtree (a nested sub-network (a GAN) carries its own one level
    deeper) and accept on the first real loss: a concrete criterion (not the ``default|a|b|c`` placeholder
    key) whose ``is_loss`` is not ``false``, or, when the config leaves it unset, whose own role is a loss
    (``CriterionsAttr.settle_role``). Optimizer presence is not required: nested GANs and inference
    engines legitimately omit it, so it is no trainability signal.
    """
    found = False

    def is_loss(classpath: str, attrs: dict) -> bool:
        if attrs.get("is_loss") not in (None, "None"):
            return attrs["is_loss"] is not False
        try:
            module, name = get_module(classpath, "konfai.metric.measure")
            criterion = getattr(module, name)
        except Exception:
            return True  # the RESUME reports what it cannot resolve
        return bool(getattr(criterion, "loss_capable", True) and getattr(criterion, "default_is_loss", True))

    def scan_criterions(node: Any, in_criterions_loader: bool) -> None:
        nonlocal found
        if found or not isinstance(node, dict):
            return
        for key, value in node.items():
            if found:
                return
            if in_criterions_loader and "|" not in str(key):
                if is_loss(str(key), value if isinstance(value, dict) else {}):
                    found = True
                    return
            scan_criterions(value, key == "criterions_loader")

    def walk(node: Any) -> None:
        if found or not isinstance(node, dict):
            return
        for key, value in node.items():
            if key == "outputs_criterions" and isinstance(value, dict):
                scan_criterions(value, False)
            walk(value)

    walk(model_subtree)
    return found


def _detail(response: Any) -> str:
    """The ``detail`` a server's error response gives (FastAPI's JSON body), empty when it gives none."""
    try:
        return str(response.json().get("detail", ""))
    except (ValueError, AttributeError):
        return ""


def _multipart_body(files: list[tuple[str, Any]], data: dict[str, Any]) -> Any:
    """The request body of a remote submission, encoded as it is sent.

    ``requests.post(files=...)`` reads every file whole to build the multipart body before the
    first byte leaves: a client chose the remote mode because it is small, and a 4 GiB volume then
    held 4 GiB of it. The encoder reads each file in chunks as the connection takes them, so the
    peak is a buffer whatever the files weigh, and it still knows its length (no chunked transfer:
    the server sees a plain ``Content-Length``). Field order is the one ``requests`` sent: the
    scalars first, then the files; a list value is repeated under its name, ``None`` is dropped.
    """
    from requests_toolbelt import MultipartEncoder

    fields: list[tuple[str, Any]] = []
    for key, value in data.items():
        if value is None:
            continue
        for item in value if isinstance(value, (list, tuple)) else [value]:
            fields.append((key, item if isinstance(item, (str, bytes)) else str(item)))
    for key, value in files:
        # A bare handle is sent under its file's name, as ``requests`` sent it.
        fields.append(
            (key, value if isinstance(value, tuple) else (os.path.basename(getattr(value, "name", key)), value))
        )
    return MultipartEncoder(fields=fields)


class AbstractKonfAIApp:
    """Common base class for local and remote KonfAI App runners."""


class KonfAIAppClient(AbstractKonfAIApp):
    """
    Client-side helper to submit jobs to a remote KonfAI app server.

    This class implements:
    - job submission to endpoints like `/apps/{app}/{action}`
    - streaming logs via SSE (`/jobs/{job_id}/logs`)
    - result retrieval (`/jobs/{job_id}/result`)
    - remote job termination (`/jobs/{job_id}/kill`)

    It is intended to mirror the server's execution model:
    submit → stream logs → download results → (optional) kill on interruption.
    """

    def __init__(self, app: str, remote_server: RemoteServer) -> None:
        """A client of ``app`` on ``remote_server``; ``KonfAIAppClientError`` when the server does not answer."""
        self.app = app
        self.remote_server = remote_server
        ok, msg = check_server(remote_server)
        if not ok:
            raise KonfAIAppClientError(
                f"{msg}. Unable to connect to the KonfAI app server.\n\n"
                "Please verify the host and port, or select another remote server."
            )

    def stream_logs(self, job_id: str, connect_timeout: int = 60, read_timeout: int = 600):
        """Print the job's log lines as the server streams them (``GET /jobs/{job_id}/logs``), until its ``__DONE__`` or
        ``__ERROR__`` marker; ``RuntimeError`` when the stream fails or stays silent for ``read_timeout`` seconds."""
        url = f"{self.remote_server.get_url()}/jobs/{job_id}/logs"
        try:
            with requests.get(
                url,
                headers=self.remote_server.get_headers(),
                stream=True,
                timeout=(connect_timeout, read_timeout),
                verify=self.remote_server.verify,
            ) as r:
                if r.status_code == 401:
                    raise RuntimeError("Unauthorized: invalid or missing token")
                if r.status_code == 403:
                    raise RuntimeError("Forbidden")

                r.raise_for_status()

                for line in r.iter_lines(decode_unicode=True):
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith("data: "):
                        msg = line[6:]
                        if msg == "__DONE__" or msg.startswith("__ERROR__"):
                            return  # the result says how the job ended
                        print(msg, flush=True)

        except requests.exceptions.ReadTimeout as e:
            raise RuntimeError(f"Log stream stalled (no data received for {read_timeout}s)") from e
        except requests.exceptions.ConnectTimeout as e:
            raise RuntimeError("Connection timeout") from e
        except requests.RequestException as e:
            raise RuntimeError(f"Failed to stream logs from {url}: {e}") from e

    def kill_job(self, job_id: str, timeout_s: float = 60) -> None:
        """Ask the server to kill the job (``POST /jobs/{job_id}/kill``); ``TimeoutError`` when it does not answer
        within ``timeout_s`` seconds, ``RuntimeError`` on any other failure."""
        url = f"{self.remote_server.get_url()}/jobs/{job_id}/kill"
        try:
            r = requests.post(
                url,
                headers=self.remote_server.get_headers(),
                timeout=timeout_s,
                verify=self.remote_server.verify,
            )

            if r.status_code == 401:
                raise RuntimeError("Unauthorized: invalid or missing token")

            r.raise_for_status()
            print(f"[KonfAI-Apps] Remote job {job_id} successfully killed.")
        except requests.exceptions.ConnectTimeout as e:
            raise TimeoutError("Connection timeout while sending kill request") from e

        except requests.exceptions.ReadTimeout as e:
            raise TimeoutError(f"Kill request stalled (no response for {timeout_s:.0f}s)") from e

        except requests.RequestException as e:
            raise RuntimeError(f"Failed to kill job {job_id}: {e}") from e

    def download_result(
        self, job_id: str, out_dir: Path, connect_timeout: int = 60, read_timeout: int = 600, max_wait_s: int = 600
    ):
        """Wait up to ``max_wait_s`` seconds for the job's result (``GET /jobs/{job_id}/result``, 202 while it runs) and
        extract it into ``out_dir``. A failed job (500) raises; so does a refused one (422), unless it wrote a result
        before its refusal (a lot holding unreadable cases): that result is extracted and the refusal returned. None for
        a job that succeeded."""
        out_dir.mkdir(parents=True, exist_ok=True)
        zip_path = out_dir / "result.zip"

        poll_interval = 0.5
        deadline = time.monotonic() + max_wait_s
        refusal: KonfAIError | None = None
        params: dict[str, bool] = {}

        while True:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Result not ready after {max_wait_s:.0f}s")

            try:
                with requests.get(
                    f"{self.remote_server.get_url()}/jobs/{job_id}/result",
                    params=params,
                    headers=self.remote_server.get_headers(),
                    stream=True,
                    timeout=(connect_timeout, read_timeout),
                    verify=self.remote_server.verify,
                ) as r:
                    if r.status_code == 401:
                        raise RuntimeError("Unauthorized: invalid or missing token")

                    if r.status_code == 202:
                        time.sleep(poll_interval)
                        continue
                    if r.status_code in (422, 500):
                        try:
                            answer = r.json()
                            error = str(answer.get("error") or "").strip()
                        except (ValueError, AttributeError):  # a proxy's page, not the server's answer
                            answer, error = {}, r.text.strip()
                        if r.status_code == 500:
                            raise RuntimeError(f"Remote job failed: {error}" if error else "Remote job failed")
                        refusal = (
                            CaseReadError.of_prediction(answer["cases"], answer["total"])
                            if answer.get("cases")
                            else KonfAIAppClientError(f"The server refused job {job_id}:", error)
                        )
                        if not answer.get("written"):
                            raise refusal
                        params = {"written": True}  # the cases it wrote before it
                        continue

                    r.raise_for_status()
                    with open(zip_path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
            except requests.exceptions.ConnectTimeout as e:
                raise TimeoutError("Connection timeout while downloading result") from e
            except requests.exceptions.ReadTimeout as e:
                raise TimeoutError(f"Download stalled (no data for {read_timeout:.0f}s)") from e
            except requests.RequestException as e:
                raise RuntimeError(f"Failed to download result for job {job_id}: {e}") from e

            break
        shutil.unpack_archive(zip_path, out_dir)
        print(f"[KonfAI-Apps] Result written to: {out_dir}")
        return refusal

    @staticmethod
    def run_remote_job(func: Callable[..., None]) -> Callable[..., None]:
        """Make a method of the client, whose body is ``pass``, submit the action it names: ``POST /apps/{app}/{name}``
        with the inputs, references and masks as files, the operation's tunables (``REMOTE_OPTION_FIELDS``) as one JSON
        ``options`` field and its other arguments as form fields; then the log stream, and the result extracted into
        ``output``. A server that does not acknowledge the tunables (``accepted_options``) fails the submission; a
        SIGINT or a SIGTERM kills the remote job."""
        sig = inspect.signature(func)
        option_fields = REMOTE_OPTION_FIELDS.get(func.__name__, ())

        @wraps(func)
        def wrapper(self, *args: Any, **kwargs: Any) -> None:
            job_id: str | None = None

            params = sig.parameters
            # A spec'd tunable must never be silently dropped: if it is missing from the method
            # signature, binding raises instead of the value vanishing.
            kwargs_fun = {k: v for k, v in kwargs.items() if k in params or k in option_fields}

            bound = sig.bind_partial(self, *args, **kwargs_fun)
            bound.apply_defaults()
            bound.arguments.pop("self", None)

            output = checked_output(bound.arguments.pop("output"))
            options = collect_remote_options(func.__name__, bound.arguments)
            files: list[tuple[str, Any]] = []
            data = {}
            dataset_zip_dir: str | None = None
            unit_zip_dirs: list[str] = []
            sent: list[list[Path | str]] = []  # each input group's units, as uploaded: the journal names them
            finished = False
            with ensure_finally_on_signals():
                try:
                    data_arguments = ["inputs", "gt", "mask"]
                    for k, v in bound.arguments.items():
                        if k in data_arguments:
                            if v is not None:
                                group_sizes: list[int] = []
                                for group in v:
                                    remote = next((str(p) for p in group if uri.is_uri(str(p))), None)
                                    if remote is not None:
                                        raise AppRepositoryError(
                                            f"'{remote}' is a URI, which a local run reads in place; a server receives"
                                            " uploads.",
                                            "Run without --host, or copy the store locally first.",
                                        )
                                    count = 0
                                    listed = KonfAIApp._list_input_units([Path(p) for p in group])
                                    sent.append([source for source, _ in listed])
                                    for source, unit_suffix in listed:
                                        source = Path(source)
                                        if source.is_dir():
                                            # A DICOM series / OME-Zarr store must travel whole: zip it and mark
                                            # the filename so the server re-extracts it as one directory volume.
                                            unit_dir = tempfile.mkdtemp(prefix="konfai_unit_")
                                            unit_zip_dirs.append(unit_dir)
                                            zip_base = os.path.join(unit_dir, "unit")
                                            shutil.make_archive(zip_base, "zip", root_dir=str(source))
                                            filename = f"unit_{count}{unit_suffix}.konfaidir.zip"
                                            files.append((k, (filename, open(f"{zip_base}.zip", "rb"))))
                                        else:
                                            files.append((k, (source.name, open(source, "rb"))))
                                        count += 1
                                    group_sizes.append(count)
                                data[f"{k}_groups"] = ",".join(str(c) for c in group_sizes)
                        elif k == "dataset":
                            if v is not None:
                                dataset_zip_dir = tempfile.mkdtemp(prefix="konfai_dataset_")
                                zip_base = os.path.join(dataset_zip_dir, "dataset")
                                shutil.make_archive(zip_base, "zip", root_dir=str(Path(v)))
                                files.append(("dataset", open(f"{zip_base}.zip", "rb")))
                        else:
                            data[k] = v

                    if "ensemble_models" in data:
                        if len(data["ensemble_models"]) > 0:
                            del data["ensemble"]
                            data["ensemble_models"] = ",".join(data["ensemble_models"])
                        else:
                            del data["ensemble_models"]
                    if "models" in data:
                        if len(data["models"]) > 0:
                            data["models"] = ",".join(data["models"])
                        else:
                            del data["models"]
                    if "gpu" in data:
                        data["gpu"] = ",".join(str(x) for x in data["gpu"])
                    if func.__name__ == "infer" and os.environ.get(DENSE_TRANSFORMS_ENV):
                        # The server runs the job in its own environment: the caller's need for a field goes along.
                        data["dense_transforms"] = "true"
                    if options:
                        data["options"] = json.dumps(options)
                    connect_timeout = 60
                    read_timeout: int = 600

                    body = _multipart_body(files, data)
                    # The app is a path segment: a preset's '#' goes as %23, or the URL would end at it.
                    url = f"{self.remote_server.get_url()}/apps/{quote(self.app, safe='/:@')}/{func.__name__}"
                    with requests.post(
                        url,
                        data=body,
                        headers={**self.remote_server.get_headers(), "Content-Type": body.content_type},
                        timeout=(connect_timeout, read_timeout),
                        verify=self.remote_server.verify,
                    ) as r:
                        if r.status_code == 401:
                            raise RuntimeError("Unauthorized: invalid or missing token")
                        if r.status_code == 404 and _detail(r).startswith("No runner"):
                            raise KonfAIAppClientError(
                                f"The remote server cannot run this job for '{self.app}': {_detail(r)}",
                                "A runner comes from a package installed beside the server (entry points of the group"
                                " konfai_apps.runners), not from the app.",
                                "Install the package that provides it in the server's environment and restart it.",
                            )
                        if r.status_code == 404:
                            raise KonfAIAppClientError(
                                f"The remote server does not serve '{self.app}'.",
                                "A server runs only the apps its --apps list names, revision included.",
                                f"Add '{self.app}' to that list and restart the server.",
                            )
                        r.raise_for_status()
                        resp = r.json()
                        job_id = resp["job_id"]

                    # ``job_id`` is set before raising so the ``finally`` block kills the remote job.
                    lost = sorted(set(options) - set(resp.get("accepted_options") or []))
                    if lost:
                        raise KonfAIAppClientError(
                            f"The remote server did not acknowledge these parameters: {', '.join(lost)}.",
                            "The server is running a konfai-apps version too old to honor them; it would "
                            "silently ignore them.",
                            "Upgrade konfai-apps on the server, or drop these options.",
                        )

                    self.stream_logs(job_id)
                    refusal = self.download_result(job_id, output)
                    if func.__name__ == "infer":  # its journal names the server's files
                        from .interactive import JOURNAL, localized

                        if (output / JOURNAL).is_file():
                            localized(output / JOURNAL, sent)
                    finished = True
                    if refusal is not None:
                        raise refusal
                except (CancelProcess, KeyboardInterrupt):
                    print("[KonfAI-Apps] Interrupted (SIGINT/SIGTERM)")
                    raise SystemExit(130) from None
                except requests.RequestException as e:
                    raise RuntimeError(f"Failed to submit job to remote KonfAI server: {e}") from e
                finally:
                    for _, fh in files:
                        handle = fh[1] if isinstance(fh, tuple) else fh
                        try:
                            handle.close()
                        except (OSError, ValueError):
                            pass

                    for unit_dir in unit_zip_dirs:
                        shutil.rmtree(unit_dir, ignore_errors=True)

                    if dataset_zip_dir is not None:
                        shutil.rmtree(dataset_zip_dir, ignore_errors=True)

                    if job_id is not None and not finished:
                        try:
                            self.kill_job(job_id)
                        except (RuntimeError, TimeoutError) as kill_error:
                            print(f"[KonfAI-Apps] Failed to kill remote job {job_id}: {kill_error}")

        return wrapper

    @run_remote_job
    def infer(
        self,
        inputs: list[list[Path | str]],
        output: Path = Path("./Output/").resolve(),
        ensemble: int = 0,
        ensemble_models: list[str] = [],
        tta: int = 0,
        mc: int = 0,
        patch_size: list[int] | None = None,
        max_voxels: int | None = None,
        batch_size: int | None = None,
        config_overrides: list[str] | None = None,
        uncertainty: bool = False,
        prediction_file: str = "Prediction.yml",
        gpu: list[int] = [],
        cpu: int | None = None,
        quiet: bool = False,
        tmp_dir: Path | None = None,
    ) -> None:
        pass

    @run_remote_job
    def evaluate(
        self,
        inputs: list[list[Path | str]],
        gt: list[list[Path | str]] | None,
        output: Path = Path("./Output/"),
        mask: list[list[Path | str]] | None = None,
        evaluation_file: str = "Evaluation.yml",
        gpu: list[int] = [],
        cpu: int | None = None,
        quiet: bool = False,
        tmp_dir: Path | None = None,
    ) -> None:
        pass

    @run_remote_job
    def uncertainty(
        self,
        inputs: list[list[Path | str]],
        output: Path = Path("./Output/"),
        uncertainty_file: str = "Uncertainty.yml",
        gpu: list[int] = [],
        cpu: int | None = None,
        quiet: bool = False,
        tmp_dir: Path | None = None,
        gt: list[list[Path | str]] | None = None,
    ) -> None:
        pass

    @run_remote_job
    def inspect(
        self,
        inputs: list[list[Path | str]],
        gt: list[list[Path | str]] | None = None,
        output: Path = Path("./Output/"),
        mask: list[list[Path | str]] | None = None,
        provider: str = "scout",
        depth: str = "standard",
        labels: str | None = None,
        gpu: list[int] = [],
        cpu: int | None = None,
        quiet: bool = False,
    ) -> None:
        """A server reads with what stays on it (``provider``: ``scout`` or ``mock``); a cloud model reads from the
        client's machine, under its own login."""

    @run_remote_job
    def pipeline(
        self,
        inputs: list[list[Path | str]],
        gt: list[list[Path | str]] | None,
        output: Path = Path("./Output/"),
        ensemble: int = 0,
        ensemble_models: list[str] = [],
        tta: int = 0,
        mc: int = 0,
        patch_size: list[int] | None = None,
        max_voxels: int | None = None,
        batch_size: int | None = None,
        config_overrides: list[str] | None = None,
        prediction_file: str = "Prediction.yml",
        mask: list[list[Path | str]] | None = None,
        evaluation_file: str = "Evaluation.yml",
        uncertainty: bool = True,
        uncertainty_file: str = "Uncertainty.yml",
        inspect: str | None = None,
        gpu: list[int] = [],
        cpu: int | None = None,
        quiet: bool = False,
        tmp_dir: Path | None = None,
    ) -> None:
        pass

    @run_remote_job
    def run(
        self,
        runner: str,
        inputs: list[list[Path | str]],
        output: Path = Path("./Output/"),
        runner_args: list[str] | None = None,
        gpu: list[int] = [],
        cpu: int | None = None,
        quiet: bool = False,
    ) -> None:
        """Run the server's installed ``runner`` on this app and ``inputs`` (``POST /apps/{app}/run``), its output
        downloaded into ``output``; ``runner_args`` are NAME=VALUE strings the runner reads."""

    @run_remote_job
    def fine_tune(
        self,
        dataset: Path,
        name: str = "Finetune",
        output: Path = Path("./Output/"),
        epochs: int = 10,
        it_validation: int = 1000,
        models: list[str] = [],
        gpu: list[int] = [],
        cpu: int | None = None,
        quiet: bool = False,
        config_file: str = "Config.yml",
        lr: float | None = None,
        batch_size: int | None = None,
        config_overrides: list[str] | None = None,
        tmp_dir: Path | None = None,
    ) -> None:
        pass


@dataclass(frozen=True)
class SessionImage:
    """An image an app session holds once (:meth:`AppSession.image`): its values, its own and read-only, shared by
    every case that names it, and its attributes, with the token that identifies it for the session's stages
    (``ImageToken``). Neither changes: another image is another handle, with its own token."""

    data: np.ndarray
    attributes: Mapping[str, str]

    def __post_init__(self) -> None:
        from konfai.utils.dataset.memory_file import owned

        data = owned(self.data)  # one nobody can write, whose memory lasts, is kept as handed: any other is copied
        data.flags.writeable = False
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "attributes", MappingProxyType(dict(Attribute(dict(self.attributes)))))


def merged_refusal(refusals: Sequence[CaseReadError | None]) -> CaseReadError | None:
    """One refusal naming every case ``refusals`` set aside (a run's and those of the apps it needs, an ensemble's
    members'), ``None`` when none refused."""
    found = [refusal for refusal in refusals if refusal is not None]
    if len(found) < 2:
        return found[0] if found else None
    return CaseReadError.of_prediction([case for refusal in found for case in refusal.cases], found[0].total)


def _need_chain(app_id: str) -> list[str]:
    """The apps run for their needs, ``app_id`` last: the environment names those above this run (a worker's process,
    a nested infer). Refused if ``app_id`` is among them already, a cycle."""
    from .interactive import NEEDS_CHAIN

    chain = json.loads(os.environ.get(NEEDS_CHAIN, "[]"))  # app ids hold ':' (repo:app): JSON, not a path list
    if app_id in chain:
        raise AppRepositoryError(
            f"The apps' needs form a cycle: {' -> '.join([*chain, app_id])}.",
            "An app cannot need itself, directly or through others.",
        )
    return [*chain, app_id]


def read_volume(path: Path, level: int = 0) -> tuple[np.ndarray, Attribute]:
    """A volume's values and attributes, read through the backend infer stages it for: an image file through
    SimpleITK, a folder (a DICOM series, an OME-Zarr store at pyramid ``level``) or a transform file (``.tfm``, a
    ``.h5`` no image reader takes) through its own."""
    from konfai.utils.dataset import image_to_data
    from konfai.utils.dataset.backend import File
    from konfai.utils.utils import storage_form

    backend = entry_backend(path)
    if backend == "mha":
        return image_to_data(sitk.ReadImage(str(path)))
    name = path.name if path.is_dir() else path.name.removesuffix(storage_form(path))  # a file: the backend's form
    with File(str(path.parent), True, backend, level) as volume:
        return volume.file_to_data("", name)


class AppSession:
    """An app's prediction kept from one input to the next (:meth:`KonfAIApp.session`)."""

    def __init__(
        self,
        app: "KonfAIApp",
        core: Any,
        caller_dir: str,
        written: Mapping[str, tuple[str, str]],
        needs: Mapping[str, Any] | None = None,
        incremental: bool = False,
        level: int = 0,
    ) -> None:
        self._core, self._caller_dir, self.incremental = core, caller_dir, incremental
        self._level = level  # the pyramid level infer reads ./Dataset at: a folder volume's too
        self._name, self._declared = app.app_repository.get_name(), app.app_repository.get_inputs()
        self._written = dict(written)  # each output group: where infer writes it (<train_name>/<dataset>), its format
        self._needs = dict(needs or {})  # each needed group: its app's worker, its inputs' count, its output's name
        self._needed: dict[tuple, tuple[np.ndarray, Attribute]] = {}  # their outputs, by the inputs they were of
        self._defaults: dict[tuple, np.ndarray] = {}  # the optional inputs' defaults for the last image's shape
        self._predicting = threading.Lock()
        self._closed = False

    @staticmethod
    def _untokened(attributes: Mapping[str, Any]) -> Attribute:
        """A copy of ``attributes`` without any ``ImageToken``: what holds other values than a held image's."""
        attributes = Attribute(dict(attributes))
        while "ImageToken" in attributes:
            attributes.pop("ImageToken")
        return attributes

    def image(self, item: "sitk.Image | Path | str") -> SessionImage:
        """Hold an image (a SimpleITK image, or its file) once, for every prediction that names it: converted or read
        once, shared without a copy by the cases, and identified by a token a stage may key what it prepares of it on
        instead of its values (``cache_attribute["ImageToken"]``)."""
        import uuid

        data, attributes = self._held(item)
        if not isinstance(item, tuple):  # an image converted or read for this call: nothing else holds it
            data.flags.writeable = False
        attributes = self._untokened(attributes)  # a held image handed back has one: this one is new
        attributes["ImageToken"] = uuid.uuid4().hex
        return SessionImage(data, attributes)

    def _held(self, item: Any) -> tuple[np.ndarray, Attribute]:
        """One input of one case as KonfAI reads it: an image held by :meth:`image`, a SimpleITK image or its file,
        or points, given as ``(points, kinds)`` ([N, 3] physical points in LPS, their kinds) or as a fiducial file. A
        relative path is the caller's, as for :meth:`KonfAIApp.infer`."""
        from konfai.utils.dataset import image_to_data
        from konfai.utils.dataset.landmarks import read_landmarks
        from konfai.utils.dataset.memory_file import points_entry

        if isinstance(item, SessionImage):
            return item.data, Attribute(dict(item.attributes))
        if isinstance(item, tuple):
            return points_entry(*item)
        if isinstance(item, sitk.Image):
            return image_to_data(item)
        path = Path(self._caller_dir, item)
        if path.suffix == ".fcsv":
            return points_entry(*read_landmarks(path))
        return read_volume(path, self._level)

    def predict(self, cases: Mapping[str, Sequence[Any]]) -> dict[str, dict[str, sitk.Image]]:
        """Predict ``cases``, named by the caller (an object of an interactive tool: ``{"lesion_1": [image, (points,
        kinds), previous]}``), each its inputs in ``app.json``'s order, as :meth:`KonfAIApp.infer` takes them: an
        image held by :meth:`image`, a SimpleITK image, a file, or points. An optional input left out takes its
        declared default, shaped and placed like the first. Returns each case's outputs, by group: an image as a
        SimpleITK image, a point set as its values and attributes."""
        self._dense("predict")
        outputs = self._run(cases)
        return {case: {group: self._output(*entry) for group, entry in outputs[case].items()} for case in cases}

    def write(self, cases: Mapping[str, Sequence[Any]], output: Path) -> dict[str, dict[str, tuple[Path, str]]]:
        """Predict ``cases`` as :meth:`predict` does, and write their outputs under ``output`` where and as
        :meth:`KonfAIApp.infer` writes them (``<train_name>/<dataset>/<case>/<group>``, in the output's format).
        Returns each case's outputs, by group: where each went, and the hash of its data
        (:func:`konfai_apps.interactive.content_hash`)."""
        from konfai.utils.dataset import Dataset
        from konfai.utils.utils import COMPRESSED_IN_FILE

        from .ensemble import group_of, token_of
        from .interactive import content_hash

        self._dense("write")
        output = Path(self._caller_dir, output)  # the caller's, not the session's workspace (removed at its end)

        def publish(outputs: dict) -> dict[str, dict[str, tuple[Path, str]]]:
            written: dict[str, dict[str, tuple[Path, str]]] = {case: {} for case in cases}  # a case of states: none
            for case, groups in outputs.items():
                for group, (values, attributes) in groups.items():
                    root, file_format = self._written[group]
                    dataset = Dataset(str(Path(output) / root), file_format, detect=False)
                    dataset.write(group, case, values, attributes)
                    # <case>/<group>.<ext>, a DICOM <case>/<group>/, an h5 <case>.h5, one store; in the format
                    # written: neither seg.v1.mha nor seg.nii.gz for seg.mha
                    base, token = Path(output) / root, dataset.file_format
                    token = token.removesuffix(".gz") if token.removesuffix(".gz") in COMPRESSED_IN_FILE else token
                    found = [
                        *(f for f in (base / case).glob(f"{group}.*") if (group_of(f), token_of(f)) == (group, token)),
                        base / case / group,
                        *(f for f in base.glob(f"{case}.*") if (group_of(f), token_of(f)) == (case, token)),
                    ]
                    path = next((file for file in found if file.exists()), dataset.path_on_disk)
                    written.setdefault(case, {})[group] = (path, content_hash(values, attributes))
            return written

        # published under the run's lock: a second write of the case would put its own data under the hash of this one
        return self._run(cases, publish)

    def update(self, cases: Mapping[str, Sequence[Any]]) -> list:
        """Predict ``cases`` as :meth:`predict` does, in an incremental session (``app.session(incremental=True)``):
        the writes of the revision the run made of the session's :attr:`store`, ``(group, case, box, values,
        attributes)``, but a state's (:meth:`konfai.api.PredictionSession.run`). A case's outputs last from one
        prediction to the next, by its name."""
        if not self.incremental:
            raise AppRepositoryError("This session writes its outputs whole.", "Open it with incremental=True.")
        return self._run(cases)

    def _dense(self, method: str) -> None:
        if self.incremental:
            raise AppRepositoryError(f"An incremental session has no {method}.", "Call update().")

    @property
    def store(self) -> Any:
        """The session's outputs, by revision (:class:`konfai.utils.dataset.memory_file.RevisedStore`): ``group/case``
        entries, the states among them (:attr:`states`)."""
        return self._core.store

    @property
    def states(self) -> frozenset[str]:
        """The output groups the app keeps for a case's next prediction and never delivers."""
        return self._core.states

    @property
    def records(self) -> list[Path]:
        """What KonfAI wrote of the last prediction: ``Prediction.yml``, ``Weights.json``, ``Plan.json``."""
        return self._core.records

    def close(self) -> None:
        """Refuse every prediction from now on, once one in progress in another thread has returned: before the
        workspace its inputs and its needed apps' outputs live in goes."""
        with self._predicting:
            self._closed = True

    def _run(self, cases: Mapping[str, Sequence[Any]], then: Callable[[Any], Any] | None = None) -> Any:
        """Each case's outputs by group: its values and attributes; an incremental session's writes. ``then`` takes
        them before another prediction may start."""
        if not self._predicting.acquire(blocking=False):  # before the needed apps and MinimalLog's console
            raise AppRepositoryError("This session is already predicting.", "Predict one set of cases at a time.")
        try:
            if self._closed:
                raise AppRepositoryError("This session is closed.", "Open another with app.session().")
            held = {case: self._groups(inputs, case) for case, inputs in cases.items()}
            with MinimalLog():
                outputs = self._core.run(held)
            return outputs if then is None else then(outputs)
        finally:
            self._predicting.release()

    def _groups(self, inputs: Sequence[Any], case: str) -> dict[str, tuple[np.ndarray, Attribute]]:
        """One case's groups as KonfAI reads them: its inputs, the outputs of the apps it needs, and the declared
        defaults of the optional inputs it leaves out, but one the session reads from the case's output it holds
        (``from_output``). A default is made once for an image's shape, shared read-only by the cases."""
        from_output = self._core.from_output
        declared = {
            name: entry.required and f"Volume_{i}" not in from_output
            for i, (name, entry) in enumerate(self._declared.items())
        }
        inputs_taken({self._name: declared}, len(inputs))
        groups = {f"Volume_{i}": self._held(item) for i, item in enumerate(inputs)}
        for group, (worker, declared, produced) in self._needs.items():
            groups[group] = self._need(group, worker, declared, produced, inputs)
        first, header = groups["Volume_0"]
        header = self._untokened(header)  # a default holds none of the image's values: no stage may take it
        for i, entry in enumerate(list(self._declared.values())[len(inputs) :], start=len(inputs)):
            group = f"Volume_{i}"
            if group in from_output:
                with suppress(KeyError):
                    self.store.take(from_output[group], case)
                    continue  # the session reads it
            if not entry.required and entry.default is not None:
                value = {"ones": 1, "zeros": 0}[entry.default]
                if (first.shape, value) not in self._defaults:
                    self._defaults = {key: held for key, held in self._defaults.items() if key[0] == first.shape}
                    self._defaults[(first.shape, value)] = np.full(first.shape, value, dtype=np.uint8)
                    self._defaults[(first.shape, value)].flags.writeable = False
                groups[group] = (self._defaults[(first.shape, value)], header)
        return groups

    def _need(self, group: str, worker: Any, declared: int, produced: str | None, inputs: Sequence[Any]) -> Any:
        """The output of the app needed as ``group`` on the case's first ``declared`` inputs, as infer stages it:
        computed once while those inputs are the same (an image held by :meth:`image`, an unchanged file)."""
        from konfai.utils.dataset import data_to_image, image_to_data, write_landmarks

        given = list(inputs[:declared])
        key = (group, *(self._identity(item) for item in given))
        if None not in key and key in self._needed:
            return self._needed[key]
        folder = Path(tempfile.mkdtemp(prefix=f"{group}_", dir=Path("Needs").resolve()))  # in the session's workspace
        try:
            files = []
            for index, item in enumerate(given):
                if isinstance(item, tuple):  # points, as infer takes them: a fiducial file
                    write_landmarks(np.asarray(item[0]), folder / f"input_{index}.fcsv", list(item[1]))
                    item = folder / f"input_{index}.fcsv"
                elif isinstance(item, (SessionImage, sitk.Image)):
                    image = (
                        item
                        if isinstance(item, sitk.Image)
                        else data_to_image(item.data, Attribute(dict(item.attributes)))
                    )
                    sitk.WriteImage(image, str(folder / f"input_{index}.mha"))
                    item = folder / f"input_{index}.mha"
                files.append(str(Path(self._caller_dir, item)))
            outputs = worker.predict(files)  # by group; MetaImage (--output-format mha)
            entry = image_to_data(sitk.ReadImage(str(KonfAIApp._one_output(group, outputs, produced))))
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        if None not in key:
            # ponytail: the last few images' outputs; a bound by bytes if a server holds many images at once
            while len(self._needed) >= 8:
                self._needed.pop(next(iter(self._needed)))
            self._needed[key] = entry
        return entry

    def _identity(self, item: Any) -> Any:
        """What names an input's values while they do not change: a held image's token, a file's path, size and time;
        None for anything else (computed again each time)."""
        if isinstance(item, SessionImage):
            return Attribute(dict(item.attributes))["ImageToken"]
        if isinstance(item, (str, Path)):
            from .interactive import file_signature

            return file_signature(Path(self._caller_dir, item))
        return None

    @classmethod
    def _output(cls, values: np.ndarray, attributes: Attribute) -> Any:
        """An output as infer writes it: an image as a SimpleITK image; a point set (a fiducial file) as its values and
        attributes, its kinds in ``Labels``."""
        from konfai.utils.dataset import data_to_image, is_an_image

        return data_to_image(values, attributes) if is_an_image(attributes) else (values, attributes)


def _copy_workspace(destination: Path, keep: Callable[[Path], bool]) -> None:
    """Copy the working directory's files ``keep`` accepts to the same places under ``destination``."""
    for file in Path(".").rglob("*"):
        if file.is_file() and "__pycache__" not in file.parts and keep(file):
            target = destination / file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)


class KonfAIApp(AbstractKonfAIApp):
    """
    Local runner for KonfAI applications.

    This class executes inference/evaluation/uncertainty/fine-tuning locally by:
    - building a dataset folder structure expected by KonfAI
    - installing the appropriate model/config assets (HF or local directory)
    - invoking KonfAI predictor/evaluator/trainer functions
    - collecting outputs into a user-defined output folder

    The public methods (infer/evaluate/uncertainty/fine_tune) are wrapped by
    `run_distributed_app`, which runs each operation in an isolated temporary
    workspace.
    """

    def __init__(self, app: str, download: bool, force_update: bool) -> None:
        """A local runner of ``app`` (``repo_id:app_name`` or a folder), its files fetched when ``download`` is set and
        refreshed from the Hub when ``force_update`` is; ``TypeError`` for an app that does not resolve to a local one."""
        self.app_repository: LocalAppRepository
        # `download` means "make sure the bundle is here", `force_update` means "refresh it from the Hub".
        # Folding the first into the second made every app job revalidate the cache file by file against
        # the Hub before starting. A cache miss is already handled: the local-only read falls back to a
        # real download on its own.
        app_repository_info = get_app_repository_info(app, force_update)
        if not isinstance(app_repository_info, LocalAppRepository):
            raise TypeError(
                f"KonfAI apps can only be executed from a local application repository. "
                f"App '{app}' resolves to a {type(app_repository_info).__name__}, which is not local."
            )
        if download:
            app_repository_info.download_app()
        self.app_repository = app_repository_info

    @staticmethod
    def _match_supported(file: Path) -> bool:
        """Whether ``file`` has an extension KonfAI's datasets read (``SUPPORTED_EXTENSIONS``) or is an ITK ``.tfm``."""
        lower = file.name.lower()
        # ITK's text .tfm is a transform file konfai's own listing does not know: staged for itktransform.
        return lower.endswith(".tfm") or any(lower.endswith("." + ext) for ext in SUPPORTED_EXTENSIONS)

    @staticmethod
    def _case_names(cases: int) -> list[str]:
        """The names ``cases`` cases are staged under, in their order (:meth:`_write_inputs_to_dataset`)."""
        return [f"P{index:03d}" for index in range(cases)]

    @staticmethod
    def _list_input_units(paths: list[Path | str]) -> list[tuple[Path | str, str]]:
        """Expand input paths into ordered ``(source, staged_suffix)`` units for the ``Dataset/`` layout.

        A unit is either a single supported file, or a directory that is itself one volume (an
        OME-Zarr store or a DICOM series directory: see :func:`~konfai.utils.utils.directory_volume_form`), or an
        OME-Zarr store named by a URI, read in place. A plain directory is walked so each contained
        file / store / series becomes its own case, in sorted order so cases pair consistently across
        input groups. ``AppRepositoryError`` for a path that does not exist, an unsupported file, or a path that yields
        no volume.
        """
        units: list[tuple[Path | str, str]] = []
        visited: set[Path] = set()

        def walk(path: Path) -> None:
            directory_suffix = directory_volume_form(path)
            if path.is_file():
                if KonfAIApp._match_supported(path):
                    units.append((path, storage_form(path)))
            elif directory_suffix is not None:
                units.append((path, directory_suffix))
            else:
                # Guard against symlink loops: recurse into each real directory once (a self-referential
                # link would otherwise walk until the OS raises ELOOP and aborts the whole staging).
                real = path.resolve()
                if real in visited:
                    return
                visited.add(real)
                # A cyclic symlink raises OSError (ELOOP) at iterdir() itself, before the resolve()/visited
                # guard above can see the child: skip the unreadable entry instead of aborting staging.
                try:
                    children = sorted(path.iterdir(), key=lambda entry: entry.name)
                except OSError:
                    return
                for child in children:
                    walk(child)

        for path in paths:
            if isinstance(path, str) and not uri.is_uri(path):
                path = Path(path)
            if isinstance(path, str):
                # A URI, the only input kept as text, is read in place, chunk by chunk: only an OME-Zarr store
                # is addressed by chunk, so only a store reads through it; a file there is a whole download,
                # the caller's to make. The store is probed here, so a typo in the URI or a missing credential
                # is refused in the filesystem's own words, not at the first read; by its metadata, since an
                # http(s) server lists no directory.
                if not is_store_name(path.rstrip("/")):
                    raise AppRepositoryError(
                        f"'{path}' is a URI, and only an OME-Zarr store is read in place.",
                        "Copy the file locally first, or convert it to an OME-Zarr store.",
                    )
                if not any(uri.exists(uri.join(path, name)) for name in ZARR_METADATA):
                    raise AppRepositoryError(
                        f"No OME-Zarr store at '{path}': it holds none of {', '.join(ZARR_METADATA)}.",
                        "Check the path given to -i, --gt or --mask.",
                    )
                units.append((path, ".ome.zarr"))
                continue
            if not path.exists():
                raise AppRepositoryError(
                    f"Input path does not exist: '{path}'.", "Check the path given to -i, --gt or --mask."
                )
            if path.is_file() and not KonfAIApp._match_supported(path):
                raise AppRepositoryError(
                    f"'{path}' is not a supported image format.",
                    "Give a volume KonfAI reads (.mha, .nii.gz, .nrrd, DICOM, OME-Zarr...).",
                )
            before = len(units)
            walk(path)
            if len(units) == before:
                raise AppRepositoryError(f"No supported volume found in '{path}'.")
        return units

    @staticmethod
    def _detect_group_format(dataset_dir: Path, group: str) -> str:
        """Detect the on-disk format token of a staged group, for reading it back.

        Directory-volume inputs (a DICOM series or an OME-Zarr store) need their real backend token
        (``dicom`` / ``omezarr``); single-file inputs use the ``mha`` default.
        """
        root = Path(dataset_dir)
        if root.is_dir():
            for case in sorted(path for path in root.iterdir() if path.is_dir()):
                matches = sorted(case.glob(f"{group}*"))
                if not matches:
                    continue
                suffix = directory_volume_form(matches[0])
                return entry_backend(matches[0], storage_form(matches[0]) if suffix is None else suffix)
        return "mha"

    @staticmethod
    def _dataset_roots() -> list[Path]:
        """The staging roots on disk: ``./Dataset``, then one ``./Dataset_<backend>`` per other backend."""
        roots = [
            Path("Dataset"),
            *(Path(f"Dataset_{backend}") for backend in ("mha", "dicom", "omezarr", "itktransform")),
        ]
        return [root for root in roots if root.exists() or root.is_symlink()]

    #: Where the inputs read in place are named: KonfAI's manifest form (``CASE: {GROUP: uri}``), inside
    #: ``./Dataset`` so that it comes and goes with the staging, as a dot-file no walk of that root lists.
    _REMOTE_MANIFEST = Path("Dataset") / ".konfai-apps-remote.yml"

    @staticmethod
    def _remote_manifest() -> dict[str, dict[str, str]]:
        """What the remote manifest names, case by case; nothing without a manifest."""
        manifest = KonfAIApp._REMOTE_MANIFEST
        return (YAML(typ="safe").load(manifest) if manifest.is_file() else None) or {}

    @staticmethod
    def _name_remote_entry(source: str, case: str, entry: str) -> None:
        """Name a store read in place under its case and group in the remote manifest."""
        cases = KonfAIApp._remote_manifest()
        cases.setdefault(case, {})[entry] = source
        with open(KonfAIApp._REMOTE_MANIFEST, "w", encoding="utf-8") as file:
            YAML(typ="safe").dump(cases, file)

    @staticmethod
    def _stage(source: Path | str, suffix: str, case: str, entry: str, primary: str) -> None:
        """Link one input unit as ``<root>/<case>/<entry><suffix>``, in the root of its backend.

        A directory dataset's backend is detected from its first case, so one OME-Zarr store or DICOM
        series staged beside plain files flips the whole root and the files stop resolving ('Group
        source not found'). A unit of the backend of ``Volume_0``'s first case (``primary``) goes to
        ``./Dataset``, the root every config reads; any other to ``./Dataset_<backend>``, which
        :meth:`_declare_dataset_roots` adds to the config. A store named by a URI is read in place:
        it is named in the remote manifest, a root of its own declared beside the others.
        """
        if isinstance(source, str):
            KonfAIApp._name_remote_entry(source, case, entry)
            return
        backend = entry_backend(source, suffix)
        root = Path("Dataset" if backend == primary else f"Dataset_{backend}")
        # In lower case: the transform backend looks an entry up as <entry>.h5 or .tfm, an image by its stem.
        link_entry(source, root / case / f"{entry}{suffix.lower()}")
        (root / _STAGED_MARKER).touch()  # konfai-apps' own root: _clear_dataset may delete it

    @staticmethod
    def _declare_dataset_roots(config_file: str) -> None:
        """Read the ``./Dataset_<backend>`` roots :meth:`_stage` split off, and the remote manifest it wrote,
        wherever the config reads ``./Dataset``, with the same flag and, for a store root, the same level:
        KonfAI resolves each group of a case in whichever root holds it."""
        extra = [root for root in KonfAIApp._dataset_roots() if root.name != "Dataset"]
        manifest = KonfAIApp._REMOTE_MANIFEST
        path = Path(config_file)
        if (not extra and not manifest.is_file()) or not path.is_file():
            return
        data = _load_yaml(path)
        target = Path("Dataset").resolve()
        for section in (data or {}).values():
            dataset = section.get("Dataset") if isinstance(section, dict) else None
            entries = dataset.get("dataset_filenames") if isinstance(dataset, dict) else None
            if not entries:
                continue
            for entry in list(entries):
                filename, flag, file_format = split_path_spec(
                    str(entry), default_format="mha", allowed_flags={"a", "i"}, supported_formats=SUPPORTED_FORMATS
                )
                if Path(filename).resolve() != target:
                    continue
                level = split_format_level(file_format)[1]
                roots = [(f"./{root.name}/", root.name.removeprefix("Dataset_")) for root in extra]
                if manifest.is_file():
                    roots.append((f"./{manifest.as_posix()}", "omezarr"))
                for root_spec, backend in roots:
                    at = f"@{level}" if level and backend == "omezarr" else ""  # only a store has levels
                    spec = f"{root_spec}:{f'{flag}:' if flag else ''}{backend}{at}"
                    if spec not in entries:
                        entries.append(spec)
        _dump_yaml(data, path)

    def _write_inputs_to_dataset(self, inputs: list[list[Path | str]]) -> list[list[Path | str]]:
        """Stage the input groups as ``./Dataset/P{case}/Volume_{group}{suffix}`` (:meth:`_stage_groups`) and return
        their units as staged."""
        KonfAIApp._stage_dataset()
        return KonfAIApp._stage_groups(inputs, "Volume")

    @staticmethod
    def _stage_groups(groups: list[list[Path | str]], prefix: str) -> list[list[Path | str]]:
        """Link each group's volumes as ``P{idx}/{prefix}_{i}`` (``_stage``: in the root of their backend). The idx-th
        volume of every group is case idx, so each group must list one volume per staged case (the first input group
        sets them). Returns each group's volumes as staged."""
        listed = [KonfAIApp._list_input_units(group) for group in groups]
        staged = {case.name for root in KonfAIApp._dataset_roots() for case in root.iterdir() if case.is_dir()}
        staged.update(KonfAIApp._remote_manifest())  # the cases read in place
        cases = len(staged) or (len(listed[0]) if listed else 0)
        if prefix == "Volume":
            # ./Dataset, the root every config reads, takes the backend of the first input staged on disk: a
            # store read in place lands in no root.
            local = next(((s, suffix) for s, suffix in listed[0] if isinstance(s, Path)), None) if listed else None
            primary = entry_backend(*local) if local is not None else "mha"
        else:
            primary = KonfAIApp._detect_group_format(Path("Dataset"), "Volume_0")
        # A transform never takes ./Dataset, the root every config reads as images: its own root is declared beside it.
        primary = "mha" if primary == "itktransform" else primary
        for i, units in enumerate(listed):
            if len(units) != cases:
                raise AppRepositoryError(
                    f"{prefix} group {i} lists {len(units)} volume(s) for {cases} case(s): cases pair by position.",
                    "Give every group one volume per case, in the same order.",
                )
            for name, (source, suffix) in zip(KonfAIApp._case_names(cases), units, strict=True):
                KonfAIApp._stage(source, suffix, name, f"{prefix}_{i}", primary)
        return [[source for source, _ in units] for units in listed]

    @staticmethod
    def _dataset_entry(config_file: str, dataset_dir: Path) -> tuple[str, int]:
        """The format token and the level ``dataset_dir`` will be read with, per the resolved config's
        ``dataset_filenames``, under whichever workflow (``Predictor``, ``Evaluator``) the config holds;
        ``("mha", 0)`` when no entry names it.

        ``@N`` is a property of a dataset ENTRY: every group of that entry is read at that one level. So a
        synthesized default must be readable at the same level as the inputs it stands in for, and the
        config is the only place that level is declared.

        Format-neutral by construction: ``split_format_level`` knows nothing about any backend, and an
        entry that declares no ``@N`` (which is every non-pyramid format) yields 0, the level those
        backends are read at.

        Only the entry pointing at ``dataset_dir`` counts; a config listing several sources may read each
        at its own level, and the staged inputs live in exactly one of them.
        """
        path = Path(config_file)
        if not path.is_file():
            return "mha", 0
        data = _load_tree(path)  # as the run reads it, its included blocks in place
        target = dataset_dir.resolve()
        for section in (data or {}).values():
            dataset = section.get("Dataset") if isinstance(section, dict) else None
            for entry in (dataset.get("dataset_filenames") if isinstance(dataset, dict) else None) or []:
                filename, _, file_format = split_path_spec(
                    str(entry), default_format="mha", allowed_flags={"a", "i"}, supported_formats=SUPPORTED_FORMATS
                )
                if Path(filename).resolve() == target:
                    return split_format_level(file_format)
        return "mha", 0

    @staticmethod
    def write_constant(
        dataset: Dataset, group: str, name: str, shape: list[int], attributes: Attribute, value: int
    ) -> None:
        """Case ``name`` of ``group`` as ``shape`` uint8 pixels all at ``value``, placed by ``attributes``.

        Written slab by slab along the first spatial axis, about 16 MiB a slab, so a default mask never holds its
        volume. A format that takes no region write gets it whole, within the rank's memory budget only.
        """
        shape = [int(extent) for extent in shape]
        plane = int(np.prod([shape[0], *shape[2:]]))
        region = [shape[0], max(1, min(shape[1], (1 << 24) // plane)), *shape[2:]]
        stream = dataset.open_data_stream(group, name, shape, np.dtype(np.uint8), attributes, region_shape=region)
        if stream is None:
            from konfai.utils.budget import format_bytes
            from konfai.utils.vram import max_voxels

            voxels, budget = int(np.prod(shape)), max_voxels(None, 1, None)  # uint8: a byte a voxel
            if budget is not None and voxels > budget:
                raise DatasetManagerError(
                    f"'{group}' of '{name}' would be written whole ({format_bytes(voxels)}): the "
                    f"{dataset.file_format} format writes no region, and that is past this run's memory budget"
                    f" ({format_bytes(budget)}).",
                    "Give that input yourself, or pass the images as mha, nii, nii.gz, nrrd, OME-Zarr or h5,"
                    " which write by regions.",
                )
            dataset.write(group, name, np.full(shape, value, dtype=np.uint8), attributes)
            return
        block = np.full(region, value, dtype=np.uint8)
        with stream:
            for start in range(0, shape[1], region[1]):
                stop = min(start + region[1], shape[1])
                slices = (slice(0, shape[0]), slice(start, stop), *(slice(0, extent) for extent in shape[2:]))
                stream.write_slice(slices, block[:, : stop - start])

    def _fill_optional_inputs(self, provided: int, prediction_file: str = "Prediction.yml") -> None:
        """Synthesize declared defaults for optional inputs the caller did not provide.

        Inputs map positionally to ``Volume_0..N-1`` in ``app.json`` declaration order, so only trailing
        inputs can be omitted. An optional input may declare a ``default`` in app.json (``"ones"`` /
        ``"zeros"``); konfai-apps then creates that ``Volume_i`` for every case, shaped and geo-referenced
        like ``Volume_0`` but read from its header only (no pixel load): so an app runs from its required
        inputs alone. The registration mask branches use ``"ones"`` (a whole-image mask restricts nothing).
        Optional inputs with no ``default`` are left absent; a genuinely-missing required input still fails
        downstream.

        "Like ``Volume_0``" has to include the LEVEL it is read at. On a multiscale input, level 1 is not
        the shape of level 0, so a default sized from level 0 is both the wrong shape and unopenable at
        ``@1``: the store has one level and the reader asks for the second. Taking the level from the
        config keeps this one code path for every format: a flat input reports level 0.
        """
        declared = list(self.app_repository.get_inputs().items())
        fills = {
            i: entry.default
            for i, (_, entry) in enumerate(declared)
            if i >= provided and not entry.required and entry.default is not None
        }
        if not fills:
            return
        fill_value = {"ones": 1, "zeros": 0}
        for dataset, name, shape, attributes in KonfAIApp._staged_cases(prediction_file):
            for i, default in fills.items():
                KonfAIApp.write_constant(dataset, f"Volume_{i}", name, shape, attributes, fill_value[default])

    @staticmethod
    def _staged_cases(config_file: str, group: str = "Volume_0") -> list[tuple[Dataset, str, list[int], Attribute]]:
        """Every staged case holding ``group`` as ``(writer, name, shape, attributes)``: the entry's header (no pixel
        read) and the dataset a default input for it is written to.

        A case staged on disk is read from, and written beside, the root its backend staged it in (see
        :meth:`_stage`), at the level ``config_file`` declares for that root. A case read in place (the remote
        manifest) is read at ``./Dataset``'s level and its defaults land in ``./Dataset``, which every config
        reads: a manifest names where entries are read from, never written, and the roots meet on the case name.
        """
        # The extra roots are declared first: their level is read off the config, and a default sized at
        # level 0 is the wrong shape for a store the run then reads at @1.
        KonfAIApp._declare_dataset_roots(config_file)
        found: list[tuple[Dataset, str, list[int], Attribute]] = []
        for root in KonfAIApp._dataset_roots():
            file_format = KonfAIApp._detect_group_format(root, "Volume_0")
            level = KonfAIApp._dataset_entry(config_file, root)[1]
            dataset = Dataset(str(root), f"{file_format}@{level}" if level else file_format)
            for name in dataset.get_names(group):
                with suppress(CaseReadError):  # a header that cannot be read: the run sets the case aside and names it
                    found.append((dataset, name, *dataset.get_infos(group, name)))
        manifest = KonfAIApp._REMOTE_MANIFEST
        if manifest.is_file():
            file_format, level = KonfAIApp._dataset_entry(config_file, Path("Dataset"))
            remote = Dataset(manifest.as_posix(), f"omezarr@{level}" if level else "omezarr")
            # ./Dataset is read with the backend of a case staged in it (detected from disk), else with the
            # token the config names: a default written in any other form is not found under that token.
            if any(Path("Dataset").glob("*/Volume_0*")):
                file_format = KonfAIApp._detect_group_format(Path("Dataset"), "Volume_0")
            local = Dataset("Dataset", f"{file_format}@{level}" if level else file_format)
            for name in remote.get_names(group):
                found.append((local, name, *remote.get_infos(group, name)))
        return found

    def _write_inference_stack_to_dataset(self, inputs: list[list[Path | str]]) -> None:
        """Stage the stacks as inputs are staged (``P{idx}/Volume_{i}``, an OME-Zarr store whole), each read back by its
        header and refused when it holds one channel: uncertainty reads an inference stack, its members' channels."""
        self._write_inputs_to_dataset(inputs)
        for dataset_dir in KonfAIApp._dataset_roots():
            for i in range(len(inputs)):
                group = f"Volume_{i}"
                dataset = Dataset(str(dataset_dir), KonfAIApp._detect_group_format(dataset_dir, group))
                for name in dataset.get_names(group):
                    if dataset.get_infos(group, name)[0][0] < 2:
                        raise AppRepositoryError(
                            f"Case {name}'s {group} has one channel: uncertainty reads an inference stack, one channel"
                            " per inference.",
                            "Give the InferenceStack an inference with -uncertainty wrote.",
                        )

    def _write_mask_or_default(self, mask: list[list[Path | str]] | None, config_file: str) -> None:
        """Stage the masks as ``Mask_{group}``; without any, write for each case a mask of ones on the grid of its
        image, at the level ``config_file`` declares for its root (:meth:`_staged_cases`)."""
        if mask is None:
            # One channel of ones, which a masked metric broadcasts over the image's, on the grid of Volume_0 when it
            # is an image and no field, else of the Reference_0 beside it (a registration's transform masks nothing),
            # else of the first image: a three-channel volume with no fixed image beside it is an image. A transform
            # store holds no mask.
            references = {
                name: (dataset, shape, attr)
                for dataset, name, shape, attr in KonfAIApp._staged_cases(config_file, "Reference_0")
            }
            for dataset, name, shape, attr in KonfAIApp._staged_cases(config_file):
                candidates = [(dataset, shape, attr), *([references[name]] if name in references else [])]
                images = [
                    c for c in candidates if is_an_image(c[2]) and not c[0].file_format.startswith("itktransform")
                ]
                if images:
                    holder, shape, attr = next((i for i in images if not is_displacement_entry(i[1], i[2])), images[0])
                    KonfAIApp.write_constant(holder, "Mask_0", name, [1, *shape[1:]], attr, 1)
        else:
            KonfAIApp._stage_groups(mask, "Mask")

    @staticmethod
    def _stage_result_dir(output: Path, tmp_dir: Path | None, name: str) -> Path:
        """Where a stage writes its results.

        With a caller-owned workspace (``tmp_dir`` set (e.g. konfai-mcp runs directly in the session
        dir so the run is inspectable live), write straight into ``output``) no throwaway ``./<name>``
        + copy. Otherwise write to ``./<name>`` in the isolated temp workspace, which the caller then
        collects into ``output``.
        """
        return output.resolve() if tmp_dir is not None else Path(f"./{name}").resolve()

    @staticmethod
    def _clear_dataset() -> None:
        """Drop the ``./Dataset`` staging (and its ``./Dataset_<backend>`` siblings).

        The auto-created temp workspace is deleted wholesale, so this only matters when the caller owns
        the workspace (``tmp_dir`` set): there ``output`` must keep the results alone, not the inputs. A
        ``Dataset`` konfai-apps did not stage there is the user's data (a project run with ``-o .``).
        """
        roots = KonfAIApp._dataset_roots()
        for link in roots:  # every root checked before any goes, so that "nothing was deleted" holds
            if not link.is_symlink() and not (link / _STAGED_MARKER).is_file():
                raise AppRepositoryError(
                    f"'{link.resolve()}' was not staged by konfai-apps, and this workspace stages its inputs there.",
                    "Nothing was deleted. Move it, or choose another --output (fine-tune) or --tmp-dir.",
                )
        for link in roots:
            if link.is_symlink():
                link.unlink()
            else:
                shutil.rmtree(link, ignore_errors=True)

    @staticmethod
    def _stage_dataset() -> Path:
        """An empty ``./Dataset`` for the inputs, marked as konfai-apps' own."""
        KonfAIApp._clear_dataset()
        dataset = Path("./Dataset")
        dataset.mkdir()
        (dataset / _STAGED_MARKER).touch()
        return dataset

    @staticmethod
    def _copy_into(result: Path, output: Path) -> None:
        """``result``'s files in ``output``, whose folders keep their permissions and dates: ``copytree`` gives them the
        workspace's, which it may not where they are another user's."""
        for folder, _, names in os.walk(result, followlinks=True):
            target = output / Path(folder).relative_to(result)
            target.mkdir(parents=True, exist_ok=True)
            for name in names:
                shutil.copyfile(Path(folder, name), target / name)

    @staticmethod
    def _collect_result(output: Path, tmp_dir: Path | None, name: str) -> None:
        """Collect a stage's results into ``output``: the mirror of :meth:`_stage_result_dir`.

        Without a caller-owned workspace (``tmp_dir`` unset) the stage wrote ``./<name>`` in the isolated
        temp workspace; copy it into ``output`` before the workspace is deleted. With a caller-owned
        workspace the stage wrote straight into ``output``, all but the files a criterion saves at its own
        relative path, which are copied over; the ``./Dataset`` staging is dropped.
        """
        if tmp_dir is None:
            result = Path(f"./{name}")
            if result.exists():
                KonfAIApp._copy_into(result, output)
        else:
            # What a criterion saves by itself (an evaluation's MAE or Dice map, at the ``dataset`` path its
            # config names, ``./Evaluations/...``) lands in the workspace rather than in ``output``: bring it
            # along, unless one of the two folders holds the other already.
            result, target = Path(f"./{name}").resolve(), output.resolve()
            if result.exists() and result != target and target not in result.parents and result not in target.parents:
                KonfAIApp._copy_into(result, target)
            KonfAIApp._clear_dataset()

    @run_distributed_app
    def infer(
        self,
        inputs: list[list[Path | str]],
        output: Path = Path("./Output/").resolve(),
        ensemble: int = 0,
        ensemble_models: list[str] = [],
        tta: int = 0,
        mc: int = 0,
        patch_size: list[int] | None = None,
        max_voxels: int | None = None,
        batch_size: int | None = None,
        config_overrides: list[str] | None = None,
        uncertainty: bool = False,
        prediction_file: str = "Prediction.yml",
        gpu: list[int] | None = None,
        cpu: int | None = None,
        quiet: bool = False,
        tmp_dir: Path | None = None,
    ) -> None:
        """Predict ``inputs`` with the app in this process: the inputs staged as a dataset, the app's config and models
        installed, ``konfai.predictor.predict``, and the predictions collected into ``output``."""
        gpu = default_gpus() if gpu is None else gpu
        declared = {name: entry.required for name, entry in self.app_repository.get_inputs().items()}
        inputs_taken({self.app_repository.get_name(): declared}, len(inputs))
        units = self._write_inputs_to_dataset(inputs)  # as staged, for its journal
        names = KonfAIApp._case_names(len(units[0]))
        needs_refused = self._run_needs(inputs, names, gpu, cpu, quiet)
        models_path = self.app_repository.install_inference(
            tta,
            ensemble,
            ensemble_models,
            mc,
            uncertainty,
            prediction_file,
            forced_patch_size=patch_size,
            forced_max_voxels=max_voxels,
            forced_batch_size=batch_size,
            config_overrides=config_overrides,
        )
        # After install_inference, not before: the defaults are sized from the level the config asks for,
        # and that config only exists here: installation is what writes it out with any --set applied.
        self._fill_optional_inputs(len(inputs), prediction_file)
        self._declare_dataset_roots(prediction_file)
        from konfai.predictor import predict

        # predictions_dir is passed explicitly: predict()'s default is resolved when konfai.predictor is
        # first imported, so a host that imports it before this chdir'd workspace (e.g. the konfai-mcp
        # job runner) would silently write predictions outside ./Predictions and break collection below.
        result_dir = self._stage_result_dir(output, tmp_dir, "Predictions")
        records: list[Path] = []
        refused = None
        # where the apps it needs made nothing for any case, no case has the source it predicts from
        if needs_refused is None or set(names) - set(needs_refused.cases):
            try:
                records = predict(
                    models_path,
                    True,
                    gpu,
                    cpu,
                    quiet,
                    False,
                    Path(prediction_file).resolve(),
                    predictions_dir=result_dir,
                ).records
            except CaseReadError as error:  # raised once every case it could read is written
                refused, records = error, list(error.records)
        self._collect_result(output, tmp_dir, "Predictions")
        refusal = merged_refusal([needs_refused, refused])
        set_aside = refusal.cases if refusal is not None else ()
        # the folders the run writes: another of output, or a case set aside's, holds an earlier run's
        roots = sorted({output / root for root, _ in written_outputs(Path(prediction_file).resolve()).values()})
        for root in roots:
            for case, volumes in case_volumes(root, len(names)).items():
                if volumes and case not in set_aside:
                    print(f"[KonfAI-Apps] {case}: {', '.join(str(volume) for volume in volumes)}")
        # What ran, beside what it wrote, as a session's journal: the app, its revision, preset and --set, each case.
        from .interactive import journal_run, opened

        options = {"tta": tta, "ensemble": ensemble, "ensemble_models": ensemble_models}
        options |= {"patch_size": patch_size, "max_voxels": max_voxels, "batch_size": batch_size}
        options |= {"uncertainty": uncertainty, "prediction_file": prediction_file}
        session = opened(self.app_repository.record(config_overrides), options, gpu)
        # A refused run's too: an earlier one's would stand for it.
        journal_run(output, session, units, records, set_aside, roots)
        if refusal is not None:
            raise refusal

    @contextmanager
    def session(
        self,
        tta: int = 0,
        ensemble: int = 0,
        ensemble_models: list[str] = [],
        config_overrides: list[str] | None = None,
        prediction_file: str = "Prediction.yml",
        gpu: list[int] | None = None,
        patch_size: list[int] | None = None,
        max_voxels: int | None = None,
        batch_size: int | None = None,
        incremental: bool = False,
    ) -> Iterator[AppSession]:
        """The app's prediction kept from one input to the next (an interactive tool's session, one prompt after
        another; a server; a client calling the app again and again): its config installed and its model loaded
        once, each case handed and each output taken in memory, no file written or read between two predictions.
        :meth:`AppSession.predict` gives what :meth:`infer` writes for the same inputs. It runs in this process, on
        one GPU (the first visible one by default) or on the CPU (``gpu=[]``); one session or workflow at a time in a
        process. An app it needs is kept loaded in a process of its own, its output computed once an image. An
        ``incremental`` session predicts with :meth:`AppSession.update`: each case's outputs as the boxes where they
        moved since its last prediction::

            with app.session(gpu=[0]) as session:
                image = session.image(volume)
                outputs = session.predict({"lesion_1": [image, (points, kinds)]})
        """
        from konfai.api import PredictionSession

        for app_id in self.app_repository.get_needs().values():
            _need_chain(app_id)  # a cycle, refused before anything starts
        gpu = default_gpus()[:1] if gpu is None else gpu
        workspace = Path(tempfile.mkdtemp(prefix="konfai_session_")).resolve()
        caller_dir = os.getcwd()
        try:
            # The workflow lock first: the working directory and the imports are the process's, and the session's
            # only once it holds it.
            with (
                PredictionSession(gpu=gpu, predictions_dir=workspace / "Predictions", incremental=incremental) as core,
                _outside_an_app_run("session()"),
                _workspace(workspace),
                self.app_repository.held(),
            ):
                session: AppSession | None = None
                needs: dict[str, Any] = {}
                try:
                    with MinimalLog():
                        models = self.app_repository.install_inference(
                            tta,
                            ensemble,
                            ensemble_models,
                            0,
                            False,
                            prediction_file,
                            forced_patch_size=patch_size,
                            forced_max_voxels=max_voxels,
                            forced_batch_size=batch_size,
                            config_overrides=config_overrides,
                        )
                        core.load(models, Path(prediction_file).resolve())
                        self._needed_workers(gpu, workspace / "Needs", needs)
                    # The caller's console stays its own while the session is open: each prediction is logged as
                    # infer logs it (AppSession.predict).
                    written = written_outputs(Path(prediction_file))
                    level = KonfAIApp._dataset_entry(prediction_file, Path("Dataset"))[1]
                    session = AppSession(self, core, caller_dir, written, needs, incremental, level)
                    yield session
                finally:
                    if session is not None:
                        session.close()
                    for worker, _, _ in needs.values():
                        worker.close()
        finally:
            shutil.rmtree(workspace, ignore_errors=True)

    def _needed_workers(self, gpu: list[int], folder: Path, needs: dict[str, Any]) -> None:
        """Each app this one ``needs``, kept loaded in a process of its own for the session, into ``needs`` (which the
        session closes, however it ends) by the group it is needed as: its worker, how many of the case's inputs it
        takes, and its output's name (as :meth:`_run_needs`)."""
        from .interactive import Worker

        for group, app_id in self.app_repository.get_needs().items():
            _, declared, produced = KonfAIApp._needed(app_id)
            folder.mkdir(parents=True, exist_ok=True)
            needs[group] = (Worker(app_id, gpu, _need_chain(app_id), folder), declared, produced)

    @staticmethod
    def _needed(app_id: str) -> tuple["KonfAIApp", int, str | None]:
        """The app ``app_id`` another needs, how many of a case's inputs it takes, its first output's name."""
        needed = KonfAIApp(app_id, download=True, force_update=False)
        return (
            needed,
            max(len(needed.app_repository.get_inputs()), 1),
            next(iter(needed.app_repository.get_outputs()), None),
        )

    @staticmethod
    def _one_output(group: str, outputs: Mapping[str, Any], produced: str | None, case: str = "") -> Any:
        """Of what the app needed as ``group`` gave for a case (by name), its output: the one named ``produced``."""
        if produced is None or produced not in outputs:
            raise AppRepositoryError(
                f"The app needed as '{group}' gave {sorted(outputs) or 'nothing'}{case and f' for case {case!r}'},"
                f" and not its output '{produced}'.",
                "Declare as the needed app's first app.json output the group its Prediction.yml writes.",
            )
        return outputs[produced]

    def _run_needs(
        self, inputs: list[list[Path | str]], names: list[str], gpu: list[int], cpu: int | None, quiet: bool
    ) -> CaseReadError | None:
        """Run each app this one ``needs`` on the same cases first, and stage its output beside the case's inputs
        as the group it is needed as (``./Dataset/P000/total.mha``), where a stage of this app's chain reads it
        (``Crop: {source: total}``). The needed app takes as many of the inputs as it declares; it stages the
        cases in the same order, so they carry the same ``names``. A case a needed app sets aside gets none, and this
        app's run goes without it: the needed apps' refusal, which names every such case, is returned."""
        from .interactive import NEEDS_CHAIN

        refusals: list[CaseReadError] = []
        for group, app_id in self.app_repository.get_needs().items():
            with environment_variable(NEEDS_CHAIN, json.dumps(_need_chain(app_id))):  # as a worker's process is told
                needed, declared, produced = KonfAIApp._needed(app_id)
                output = Path(f"./Needs/{group}").resolve()
                set_aside = None
                try:
                    needed.infer(inputs[:declared], output, gpu=gpu, cpu=cpu, quiet=quiet)
                except CaseReadError as error:  # raised once every case it could read is written
                    set_aside = error.with_traceback(None)  # its trace holds that app's run, network included
                    refusals.append(set_aside)
                primary = self._detect_group_format(Path("Dataset"), "Volume_0")
                for case, volumes in case_volumes(output, len(names)).items():
                    # what is there of a case set aside is an earlier run's
                    if set_aside is not None and (case in set_aside.cases or not volumes):
                        continue
                    by_name: dict[str, Path] = {}
                    for volume in volumes:  # named without its storage suffix alone: Seg.z.mha is Seg.z
                        name = volume.name.removesuffix(storage_form(volume))
                        if by_name.setdefault(name, volume) != volume:
                            raise AppRepositoryError(
                                f"The app needed as '{group}' wrote '{name}' twice for case '{case}':"
                                f" {by_name[name].name} and {volume.name}.",
                                "Give the needed app one output volume per case and name.",
                            )
                    chosen = KonfAIApp._one_output(group, by_name, produced, case)
                    self._stage(chosen, storage_form(chosen), case, group, primary)
        refusal = merged_refusal(refusals)
        if refusal is not None:  # read, a group a case lacks fails the whole run: such a case is not predicted at all
            self._unstage(refusal.cases)
        return refusal

    @staticmethod
    def _unstage(cases: Collection[str]) -> None:
        """Take ``cases`` out of konfai-apps' staging, each root's folder of them and their entries of the remote
        manifest: the run goes without them."""
        for root in KonfAIApp._dataset_roots():
            if not root.is_symlink() and (root / _STAGED_MARKER).is_file():  # never a Dataset konfai-apps did not make
                for case in cases:
                    shutil.rmtree(root / case, ignore_errors=True)
        manifest = KonfAIApp._remote_manifest()
        if manifest.keys() & set(cases):
            with open(KonfAIApp._REMOTE_MANIFEST, "w", encoding="utf-8") as file:
                YAML(typ="safe").dump({case: entries for case, entries in manifest.items() if case not in cases}, file)

    @run_distributed_app
    def evaluate(
        self,
        inputs: list[list[Path | str]],
        gt: list[list[Path | str]] | None,
        output: Path = Path("./Output/"),
        mask: list[list[Path | str]] | None = None,
        evaluation_file: str = "Evaluation.yml",
        gpu: list[int] | None = None,
        cpu: int | None = None,
        quiet: bool = False,
        tmp_dir: Path | None = None,
    ) -> None:
        """Evaluate ``inputs`` against ``gt`` (none: the prediction alone) within ``mask`` (none: ones) with the app's
        ``evaluation_file``, and collect the evaluations into ``output``."""
        gpu = default_gpus() if gpu is None else gpu
        self._write_inputs_to_dataset(inputs)
        if gt:  # an evaluation of the prediction alone (a field's Jacobian) has no reference
            KonfAIApp._stage_groups(gt, "Reference")
        # The config first: a default mask is sized at the level it declares for the inputs.
        self.app_repository.install_evaluation(evaluation_file)
        self._write_mask_or_default(mask, evaluation_file)
        self._declare_dataset_roots(evaluation_file)
        from konfai.evaluator import evaluate

        # evaluations_dir passed explicitly for the same import-time-default reason as predict() above.
        result_dir = self._stage_result_dir(output, tmp_dir, "Evaluations")
        evaluate(
            True,
            gpu,
            cpu,
            quiet,
            False,
            Path(evaluation_file).resolve(),
            evaluations_dir=result_dir,
        )
        self._collect_result(output, tmp_dir, "Evaluations")

    @run_distributed_app
    def uncertainty(
        self,
        inputs: list[list[Path | str]],
        output: Path = Path("./Output/"),
        uncertainty_file: str = "Uncertainty.yml",
        gpu: list[int] | None = None,
        cpu: int | None = None,
        quiet: bool = False,
        tmp_dir: Path | None = None,
        gt: list[list[Path | str]] | None = None,
    ) -> None:
        """Measure the uncertainty of inference stacks: an evaluation of the stack (``Volume_0``), against the
        references ``gt`` (``Reference_i``) an uncertainty config reads beside it (an ensemble's landmarks, a
        segmentation it propagates), collected into ``output``."""
        gpu = default_gpus() if gpu is None else gpu
        self._write_inference_stack_to_dataset(inputs)
        if gt:
            KonfAIApp._stage_groups(gt, "Reference")
        self.app_repository.install_uncertainty(uncertainty_file)
        self._declare_dataset_roots(uncertainty_file)
        from konfai.evaluator import evaluate

        result_dir = self._stage_result_dir(output, tmp_dir, "Uncertainties")
        evaluate(True, gpu, cpu, quiet, False, Path(uncertainty_file).resolve(), result_dir)
        self._collect_result(output, tmp_dir, "Uncertainties")

    @run_distributed_app
    def inspect(
        self,
        inputs: list[list[Path | str]],
        gt: list[list[Path | str]] | None = None,
        output: Path = Path("./Output/"),
        mask: list[list[Path | str]] | None = None,
        provider: str = "scout",
        model: str | None = None,
        base_url: str | None = None,
        depth: str = "standard",
        allow_cloud_images: bool = False,
        labels: str | None = None,
        gpu: list[int] | None = None,
        cpu: int | None = None,
        quiet: bool = False,
        tmp_dir: Path | None = None,
    ) -> None:
        """
        Have KonfAI Scout look at results of this app as a reader does at a viewer, and write a report a case:
        ``<output>/<case>/report.md`` and ``report.json`` (the verdict, each error with its box in millimeters) and
        the views it looked at.

        ``inputs`` are what the app read, in its order, then what it wrote (``-i image -i segmentation``); ``gt``
        the reference, when there is one (a registration's landmarks too, as fiducial files): what the result gets
        wrong is then measured against it, within ``mask`` when one is given. The app says the
        rest: its task, and what its labels are called, unless ``labels`` names them (``1=liver,2=spleen``: a
        result rewritten in other ids, a benchmark's own). ``provider`` is who reads: Scout's own model on this machine
        (``scout``), a model of the user's (``codex``, ``claude-code``, ``anthropic``, ``openai`` with ``model``
        and ``base_url``), which is sent views of the case and only under ``allow_cloud_images``, or a heuristic
        (``mock``).
        """
        try:
            import konfai_scout
            from konfai_scout.case import run_roles
        except ImportError as error:
            raise AppRepositoryError(
                "Inspecting a result takes KonfAI Scout, which is not installed.", "pip install 'konfai-scout[scout]'"
            ) from error
        task = self.app_repository.get_task()
        if task not in konfai_scout.case.TASKS:
            raise AppRepositoryError(
                f"App '{self.app_repository.get_name()}' declares the task {task!r}, which Scout does not inspect.",
                f"Scout inspects a {', a '.join(konfai_scout.case.TASKS)}: the `task` of the app's app.json.",
            )
        given = [*inputs, *(gt or []), *(mask or [])[:1]]
        from .interactive import input_units

        units = input_units(given)
        if remote := next((str(source) for group in units for source in group if uri.is_uri(str(source))), None):
            raise AppRepositoryError(
                f"'{remote}' is a URI, and Scout reads the files of this machine.", "Copy the store locally first."
            )
        groups = [[Path(source) for source in group] for group in units]
        if len({len(group) for group in groups}) != 1:
            raise AppRepositoryError(
                f"The files given pair by position, a case each, and their counts differ: "
                f"{', '.join(str(len(group)) for group in groups)}.",
                "Give as many files to each -i, each --gt and --mask.",
            )
        if provider == "scout" and gpu == []:  # the CLI's device when --gpu is left out: the CPU
            raise AppRepositoryError(
                "KonfAI Scout's own model takes a GPU of 24 GB, and this run is given none.",
                "Name the GPU (--gpu 0), or have another reader inspect (--provider).",
            )
        # Scout's server starts on the run's first GPU; then this process sees its own again, for the next workflow.
        with (
            environment_variable("CUDA_VISIBLE_DEVICES", str(gpu[0])) if provider == "scout" and gpu else nullcontext()
        ):
            try:
                names = (
                    konfai_scout.case.label_names(labels)
                    if labels
                    else {value: entry.name for value, entry in (self.app_repository.get_terminology() or {}).items()}
                )
                config = konfai_scout.ScoutConfig(
                    provider=provider,
                    model=model,
                    base_url=base_url,
                    depth=depth,
                    allow_cloud_images=allow_cloud_images,
                    keep_evaluations=False,
                )
                konfai_scout.providers.check_privacy(config)  # refused here, before anything is read or written
                for name, files in zip(KonfAIApp._case_names(len(groups[0])), zip(*groups, strict=True), strict=True):
                    references = files[len(inputs) : len(inputs) + len(gt or [])]
                    roles = run_roles(task, files[: len(inputs)], references, files[-1] if mask else None)
                    report = konfai_scout.inspect(
                        konfai_scout.InspectionCase(task, name, roles, names), config, output / name
                    )
                    # Scout's links to the images, which are not the output's to keep
                    shutil.rmtree(output / name / "work", ignore_errors=True)
                    if report.conclusion is None:
                        raise AppRepositoryError(f"The inspection of {name} did not conclude: {report.error}")
                    errors = sum(observation.kind != "measured_property" for observation in report.observations)
                    print(
                        f"[KonfAI-Apps] {name}: {report.conclusion.verdict}, {errors} error(s) noted: "
                        f"{output / name / 'report.md'}"
                    )
            except (ValueError, konfai_scout.providers.ProviderError) as error:  # a case or a reader Scout refuses
                raise AppRepositoryError(str(error)) from error

    def pipeline(
        self,
        inputs: list[list[Path | str]],
        gt: list[list[Path | str]] | None,
        output: Path = Path("./Output/"),
        ensemble: int = 0,
        ensemble_models: list[str] = [],
        tta: int = 0,
        mc: int = 0,
        patch_size: list[int] | None = None,
        max_voxels: int | None = None,
        batch_size: int | None = None,
        config_overrides: list[str] | None = None,
        prediction_file: str = "Prediction.yml",
        mask: list[list[Path | str]] | None = None,
        evaluation_file: str = "Evaluation.yml",
        uncertainty: bool = True,
        uncertainty_file: str = "Uncertainty.yml",
        inspect: str | None = None,
        allow_cloud_images: bool = False,
        gpu: list[int] | None = None,
        cpu: int | None = None,
        quiet: bool = False,
        tmp_dir: Path | None = None,
    ) -> None:
        """
        Run a full pipeline locally: inference → evaluation → uncertainty → inspection.

        This is a convenience method that orchestrates multiple stages and organizes
        outputs into subfolders:

        - ``<output>/Predictions``
        - ``<output>/Evaluations``
        - ``<output>/Uncertainties``
        - ``<output>/Inspections``

        Behavior:

        - always runs inference
        - runs evaluation only if ``gt`` is provided, of what this run predicted: one group per output the app declares
        - runs uncertainty only if ``uncertainty=True``
        - has KonfAI Scout inspect each result only if ``inspect`` names who reads (a provider of
          :meth:`inspect`), ``gt`` being its reference for a segmentation or a synthesis
        """
        gpu = default_gpus() if gpu is None else gpu
        with self.app_repository.held():  # its stages run on one commit of the app
            self.infer(
                inputs=inputs,
                output=output / "Predictions",
                ensemble=ensemble,
                ensemble_models=ensemble_models,
                tta=tta,
                mc=mc,
                patch_size=patch_size,
                max_voxels=max_voxels,
                batch_size=batch_size,
                config_overrides=config_overrides,
                uncertainty=uncertainty,
                prediction_file=prediction_file,
                gpu=gpu,
                cpu=cpu,
                quiet=quiet,
                tmp_dir=tmp_dir,
            )
            predictions_dir = output / "Predictions"
            from .ensemble import is_stack
            from .interactive import JOURNAL, read_journal

            # What this run wrote, case by case, as infer journals it: another folder of the output is an earlier run's.
            written = [
                e["data"]["outputs"] for e in read_journal(predictions_dir / JOURNAL) if e["type"] == "Prediction"
            ]
            results: list[list[Path | str]] = [  # one group per output the app declares
                [predictions_dir / case[name]["path"] for case in written if name in case]
                for name in self.app_repository.get_outputs()
            ]
            if gt is not None:
                self.evaluate(results, gt, output / "Evaluations", mask, evaluation_file, gpu, cpu, quiet, tmp_dir)
            if uncertainty:
                # a stack is where its stage writes it, which may be a folder no output is in
                held = {
                    case: [volume for volume in files if is_stack(volume)]
                    for case, files in case_volumes(predictions_dir, len(written)).items()
                }
                if crowded := next((case for case, of_case in held.items() if len(of_case) > 1), None):
                    raise AppRepositoryError(
                        f"Case '{crowded}' has {len(held[crowded])} inference stacks under '{predictions_dir}',"
                        " and the uncertainty reads one a case.",
                        f"'{predictions_dir}' keeps what an earlier run wrote there: predict into an empty folder.",
                    )
                stacks: list[Path | str] = [stack for of_case in held.values() for stack in of_case]
                self.uncertainty([stacks], output / "Uncertainties", uncertainty_file, gpu, cpu, quiet, tmp_dir)
            if inspect:
                # a case's result is one volume, the app's first output; a registration's --gt is what its evaluation
                # file reads (images, landmarks), which is not Scout's reference: it is inspected without one
                reference = gt if self.app_repository.get_task() != "registration" else None
                self.inspect(
                    [*inputs, *results[:1]],
                    reference,
                    output / "Inspections",
                    mask if reference else None,  # the region the reference is scored in, as the evaluation's
                    provider=inspect,
                    allow_cloud_images=allow_cloud_images,
                    gpu=gpu,
                    cpu=cpu,
                    quiet=quiet,
                    tmp_dir=tmp_dir,
                )

    @staticmethod
    def _weights_only_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
        """
        Load a checkpoint and keep only its model weights.

        Fine-tuning must start from the pretrained weights but with fresh training counters,
        optimizer and LR schedule. Returning only the ``Model`` key (dropping ``epoch``/``it``/
        ``loss``, ``Model_EMA`` and the optimizer/scheduler state) makes a subsequent RESUME leave
        ``epoch``/``it`` at 0, so ``range(0, epochs)`` runs all fine-tuning epochs with a fresh LR
        schedule.
        """
        state_dict = safe_torch_load(checkpoint_path, "cpu")
        if "Model" not in state_dict:
            raise AppRepositoryError(f"Checkpoint '{checkpoint_path}' has no 'Model' weights to fine-tune from.")
        return {"Model": state_dict["Model"]}

    @run_distributed_app
    def fine_tune(
        self,
        dataset: Path,
        name: str = "Finetune",
        output: Path = Path("./Output/"),
        epochs: int = 10,
        it_validation: int = 1000,
        models: list[str] = [],
        gpu: list[int] | None = None,
        cpu: int | None = None,
        quiet: bool = False,
        config_file: str = "Config.yml",
        lr: float | None = None,
        batch_size: int | None = None,
        config_overrides: list[str] | None = None,
        tmp_dir: Path | None = None,
        keep_training_artifacts: bool = False,
        artifacts_root: Path | None = None,
    ) -> None:
        """Fine-tune the checkpoints ``models`` names (default: the first available) on ``dataset``, each resumed from
        its weights alone under its own ``train_name``. ``output`` is left a resolvable app (app.json, config, code,
        fine-tuned checkpoints) without the training's ``Checkpoints/`` and ``Statistics/``; ``keep_training_artifacts``
        writes those into the workspace instead, for a caller that runs there (konfai-mcp). The CLI passes
        ``tmp_dir=output``: the workspace is the output folder."""
        gpu = default_gpus() if gpu is None else gpu

        staged = Path("./Dataset")
        KonfAIApp._clear_dataset()  # before the install writes into the workspace
        selected_models = self.app_repository.install_fine_tune(
            config_file, Path("./"), name, epochs, it_validation, models, config_overrides, batch_size=batch_size
        )
        symlink(dataset, staged.absolute())
        if staged.is_dir() and not staged.is_symlink():  # the copy fallback is konfai-apps' own to delete
            (staged / _STAGED_MARKER).touch()

        from konfai.trainer import train

        # ``train_root`` holds the scaffolding (per-model config copies, sanitised init checkpoints, support
        # files): a discarded scratch dir by default (keeps the bundle a clean app), or the workspace itself
        # when the caller keeps the full run. ``art_root`` holds the training run (Checkpoints/Statistics),
        # defaulting to ``train_root`` unless a caller (konfai-mcp) redirects it to the session root.
        config_path = Path(config_file)
        work_dir: Path | None
        if keep_training_artifacts:
            work_dir = None
            train_root = Path(".").resolve()
        else:
            work_dir = Path(tempfile.mkdtemp(prefix="konfai_finetune_")).resolve()
            train_root = work_dir
            # Relative classpaths ('classpath: sub/UNet.yml') resolve against the config's parent, so the
            # app's support files must sit beside the per-model config copies in the scratch dir.
            _copy_workspace(
                train_root,
                lambda file: (
                    file.suffix.lower() in {".py", ".yml", ".yaml"} and file.resolve() != config_path.resolve()
                ),
            )
        art_root = artifacts_root.resolve() if artifacts_root is not None else train_root
        try:
            for checkpoint_name, checkpoint_src in selected_models:
                stem = Path(checkpoint_name).stem
                train_name = f"{name}_{stem}"

                sanitized_ckpt = train_root / f"{stem}_init.safetensors"
                save_weights(KonfAIApp._weights_only_checkpoint(checkpoint_src), sanitized_ckpt)

                model_config = train_root / f"{config_path.stem}_{stem}{config_path.suffix}"
                data = _load_yaml(config_path)
                data["Trainer"]["train_name"] = train_name
                _dump_yaml(data, model_config)

                # A loss-less RESUME still writes a checkpoint, so the `if not produced` check below cannot
                # catch it: refuse before the expensive run instead of returning an unchanged checkpoint.
                if not _finetune_target_has_loss((data.get("Trainer") or {}).get("Model")):
                    raise AppRepositoryError(
                        f"Cannot fine-tune '{checkpoint_name}': its training config '{config_path.name}' "
                        "attaches no loss (no 'outputs_criterions' carrying a real loss under "
                        "'Trainer.Model'). A RESUME with no loss runs forward-only, updates no weights, and "
                        "would write back a checkpoint identical to the input. Add an 'outputs_criterions' "
                        "loss to the app's config, or run this inference-only app with 'infer'."
                    )

                train(
                    State.RESUME,
                    True,
                    sanitized_ckpt,
                    gpu,
                    cpu,
                    quiet,
                    False,
                    model_config,
                    art_root / "Checkpoints",
                    art_root / "Statistics",
                    lr=lr,
                )

                produced_dir = art_root / "Checkpoints" / train_name
                produced = sorted(
                    (path for path in produced_dir.glob("*.pt") if path.name != "resume_latest.pt"),
                    key=lambda p: p.stat().st_mtime,
                )
                if not produced:
                    raise AppRepositoryError(
                        f"Fine-tuning of '{checkpoint_name}' produced no checkpoint in '{produced_dir}'."
                    )
                # Under the bundle's own name, so app.json still names it: published weights stay weights only.
                if checkpoint_name.endswith(".safetensors"):
                    save_weights(safe_torch_load(produced[-1], "cpu"), Path(checkpoint_name).name)
                else:
                    shutil.copy2(produced[-1], Path(checkpoint_name).name)
            # Honour `output` for every caller: the CLI passes tmp_dir=output (workspace IS the output
            # dir, nothing to do), but any other caller runs in a throwaway workspace that the decorator
            # deletes, so collect the resulting bundle files (app.json + configs + code + fine-tuned
            # checkpoints) into `output`, mirroring how infer collects ./Predictions.
            output_dir = Path(output).resolve()
            if Path.cwd().resolve() != output_dir:
                output_dir.mkdir(parents=True, exist_ok=True)
                # Walk the whole bundle so nested assets survive (a subpackaged .yml/.py, requirements.txt,
                # app.json, and the fine-tuned checkpoints): a root-only iterdir silently drops everything nested.
                # The ./Dataset symlink is the user's input, not a bundle asset, so it is excluded.
                _copy_workspace(output_dir, lambda file: "Dataset" not in file.parts)
        finally:
            if work_dir is not None:
                shutil.rmtree(work_dir, ignore_errors=True)
            self._clear_dataset()

    def __str__(self) -> str:
        return str(self.app_repository)


run_remote_job = KonfAIAppClient.run_remote_job


def volumes(folder: Path) -> dict[str, Path]:
    """The volumes a run wrote under ``folder``, by their path in it: a store or a series is one volume."""
    found: dict[str, Path] = {}

    def walk(path: Path) -> None:
        if path.is_dir() and directory_volume_form(path) is None:
            for child in sorted(path.iterdir(), key=lambda entry: entry.name):
                walk(child)
        elif path.is_dir() or KonfAIApp._match_supported(path):
            found[path.relative_to(folder).as_posix()] = path

    if folder.is_dir():
        walk(folder)
    # a detached header's pixel file (Analyze's .img, a MetaImage's .raw) is part of its entry, not a volume
    pixels: set[Path] = set()
    for path in found.values():
        if path.is_file():
            with suppress(DatasetManagerError):  # a header nothing reads, left by an earlier run: it names no pixels
                pixels.update(entry_files(path)[1:])
    return {name: path for name, path in found.items() if path not in pixels}


def case_volumes(root: Path, cases: int) -> dict[str, list[Path]]:
    """The :func:`volumes` under ``root`` (a run's output folder) of each of its first ``cases`` cases, as konfai-apps
    names them (``P000``, ...), in their order: a destination an earlier run wrote to keeps files of cases this run does
    not own. A volume is its case's when a folder above it, or itself (an h5's ``P000.h5`` holds the case whole), is
    named after the case."""
    found: dict[str, list[Path]] = {case: [] for case in KonfAIApp._case_names(cases)}
    for name, path in volumes(root).items():
        # the innermost folder named after a case, the root's own name included, else the volume's (P000.h5)
        *folders, leaf = [root.name, *name.split("/")]
        parts = [*reversed(folders), leaf]
        case = next((case for part in parts for case in (part, part.split(".", 1)[0]) if case in found), None)
        if case is not None:
            found[case].append(path)
    return found
