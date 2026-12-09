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
import time
from collections.abc import Callable
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any, ClassVar, cast
from urllib.parse import quote

import numpy as np
import requests
import SimpleITK as sitk
from konfai import RemoteServer, check_server, cuda_visible_devices
from konfai.utils import uri
from konfai.utils.dataset import (
    DENSE_TRANSFORMS_ENV,
    Attribute,
    Dataset,
    entry_links,
    is_an_image,
    is_displacement_entry,
)
from konfai.utils.runtime import MinimalLog, State, safe_torch_load, save_weights
from konfai.utils.utils import (
    SUPPORTED_EXTENSIONS,
    SUPPORTED_FORMATS,
    directory_volume_form,
    get_module,
    is_dicom_file,
    is_store_name,
    split_format_level,
    split_path_spec,
    storage_form,
)
from ruamel.yaml import YAML

from .app_repository import LocalAppRepository, get_app_repository_info
from .errors import AppRepositoryError, KonfAIAppClientError
from .remote_options import REMOTE_OPTION_FIELDS, collect_remote_options

#: The file an inference writes in its output folder: what ran (``LocalAppRepository.record``).
RUN_RECORD = "konfai-run.json"

# Marks the ``./Dataset`` directories konfai-apps staged: the only ones it may delete from a caller's workspace.
_STAGED_MARKER = ".konfai-apps-staged"


class CancelProcess(RuntimeError):
    """
    Exception used to convert SIGINT/SIGTERM signals into a regular Python error.

    This is primarily used to ensure that `finally` blocks are executed even when
    the process receives an interrupt/termination signal (Ctrl+C, system kill).

    Notes
    -----
    - This exception is intentionally raised from a signal handler.
    - It should typically be caught at a high level to perform cleanup.
    """

    pass


@contextmanager
def ensure_finally_on_signals():
    """
    Context manager that guarantees `finally` blocks run on SIGINT/SIGTERM.

    Inside this context:

    - SIGINT and SIGTERM handlers are temporarily replaced.
    - Receiving one of these signals raises `CancelProcess`, which unwinds the
      stack normally and therefore triggers `finally` clauses.

    On exit:

    - original signal handlers are restored.

    Typical usage
    -------------

    .. code-block:: python

       with ensure_finally_on_signals():
           try:
               ...
           finally:
               cleanup()

    Caveats
    -------
    - Signal handlers are process-global: using this concurrently in multiple
      threads is not recommended.
    - Only SIGINT/SIGTERM are handled here.
    """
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


def run_distributed_app(
    func: Callable[..., None],
) -> Callable[..., None]:
    """
    Decorator that runs a KonfAI app entrypoint inside an isolated temporary workspace.

    This wrapper:
    - Creates (or reuses) a temporary working directory (`tmp_dir`)
    - Changes the current working directory to that temporary directory
    - Adds that directory to `sys.path` (so local imports work)
    - Executes the wrapped function inside a minimal logging context (`MinimalLog`)
    - Restores the user's original working directory
    - Deletes the temporary directory if it was created automatically, also when a signal ends the process

    The decorated function may declare a `tmp_dir` argument. If provided, that
    directory is used and NOT automatically deleted (unless it lives under the
    system temp directory and the code chooses to clean it).

    Parameters
    ----------
    func : Callable[..., None]
        Function implementing a local app action (infer/evaluate/etc.).

    Returns
    -------
    Callable[..., None]
        Wrapped function with identical signature and behavior, executed in
        an isolated workspace.
    """

    sig = inspect.signature(func)

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()

        tmp_dir = bound.arguments.get("tmp_dir")
        auto_created = tmp_dir is None
        if auto_created:
            workspace_dir = Path(tempfile.mkdtemp(prefix="konfai_app_"))
        else:
            workspace_dir = Path(cast(str | os.PathLike[str], tmp_dir))
        workspace_dir = workspace_dir.resolve()
        user_dir = os.getcwd()
        added_to_syspath = False
        janitor = None
        try:
            if auto_created:
                janitor = _start_workspace_janitor(workspace_dir)
            # Resolve every caller-supplied path against the caller's directory before chdir'ing
            # into the workspace: a relative path would otherwise be interpreted inside the
            # (possibly auto-created and then deleted) temporary workspace. A URI names a store read
            # in place: as a path it would resolve to '<cwd>/s3:/bucket/...'.
            if bound.arguments.get("output") is not None:
                bound.arguments["output"] = Path(bound.arguments["output"]).resolve()
            for key in ("inputs", "gt", "mask"):
                value = bound.arguments.get(key)
                if value is not None:
                    bound.arguments[key] = [
                        [str(p) if uri.is_uri(str(p)) else Path(p).resolve() for p in group] for group in value
                    ]
            if bound.arguments.get("dataset") is not None:
                bound.arguments["dataset"] = Path(bound.arguments["dataset"]).resolve()
            os.makedirs(workspace_dir, exist_ok=True)
            os.chdir(str(workspace_dir))
            cwd = os.getcwd()
            if cwd not in sys.path:
                sys.path.insert(0, cwd)
                added_to_syspath = True
            with MinimalLog():
                func(*bound.args, **bound.kwargs)
        except KeyboardInterrupt:
            print("\n[KonfAI-Apps] Manual interruption (Ctrl+C)")
            raise SystemExit(130) from None
        finally:
            if added_to_syspath and str(workspace_dir) in sys.path:
                sys.path.remove(str(workspace_dir))
            # An app's own modules leave with its workspace: the next app in this process has a `model.py` too.
            for module_name, module in list(sys.modules.items()):
                source = getattr(module, "__file__", None)
                # realpath, not resolve: a symlink loop must not raise here and hide the error being cleaned up.
                if source and Path(os.path.realpath(source)).is_relative_to(workspace_dir):
                    del sys.modules[module_name]
            importlib.invalidate_caches()
            if Path(os.getcwd()).resolve() != Path(user_dir).resolve():
                os.chdir(user_dir)
            if auto_created:
                shutil.rmtree(str(workspace_dir), ignore_errors=True)
            if janitor is not None:
                janitor.kill()
                janitor.communicate()  # reaps it and closes the pipe

    return wrapper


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


def _link_or_copy(src: str | Path, dst: str | Path) -> None:
    """A hard link to ``src`` where the filesystem makes one (same volume, no privilege needed on
    Windows), else a copy. A link given as ``src`` is followed, as the copy does: a hard link to the
    link itself would resolve a relative target from ``dst``."""
    try:
        os.link(os.path.realpath(src), dst)
    except OSError:
        shutil.copy2(src, dst)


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
        """
        Create a client bound to a given application and remote server.

        Parameters
        ----------
        app : str
            Application identifier/path on the server.
        remote_server : RemoteServer
            Server connection parameters (base URL, auth headers).

        Raises
        ------
        KonfAIAppClientError
            If the server cannot be reached or does not respond as expected.
        """
        self.app = app
        self.remote_server = remote_server
        ok, msg = check_server(remote_server)
        if not ok:
            raise KonfAIAppClientError(
                f"{msg}."
                "Unable to connect to the KonfAI app server.\n\n"
                "Please verify the host and port, or select another remote server."
            )

    def stream_logs(self, job_id: str, connect_timeout: int = 60, read_timeout: int = 600):
        """
        Stream server-side job logs using Server-Sent Events (SSE).

        This method connects to:
            GET /jobs/{job_id}/logs

        It prints each received SSE "data:" message to stdout. The stream ends when
        one of the terminal markers is received:
        - "__DONE__"
        - "__ERROR__ ..."

        Parameters
        ----------
        job_id : str
            Remote job identifier returned by the server.
        connect_timeout : int
            Max seconds to wait for the initial connection.
        read_timeout : int
            Max seconds to wait for new bytes before considering the stream stalled.

        Raises
        ------
        RuntimeError
            For auth errors, forbidden access, stream stalls, or other request failures.
        """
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
        """
        Request termination of a remote job.

        Sends:
            POST /jobs/{job_id}/kill

        If successful, prints a confirmation message.

        Parameters
        ----------
        job_id : str
            Remote job identifier.
        timeout_s : float
            Timeout (seconds) for the kill request.

        Raises
        ------
        TimeoutError
            If the request times out.
        RuntimeError
            For auth errors or other HTTP failures.
        """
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
        """
        Download and unpack the result archive for a remote job.

        Polls:
            GET /jobs/{job_id}/result

        Server behavior expected:
        - HTTP 202: result not ready → keep polling
        - HTTP 200: returns a zip archive → download then unpack

        The downloaded archive is saved as:
            <out_dir>/result.zip

        Then extracted into `out_dir`.

        Parameters
        ----------
        job_id : str
            Remote job identifier.
        out_dir : Path
            Destination directory where the result is extracted.
        connect_timeout : int
            Connection timeout for each poll attempt.
        read_timeout : int
            Read timeout for each download attempt.
        max_wait_s : int
            Maximum total time to wait for the result to become available.

        Returns
        -------
        bool
            True if the result was successfully downloaded and extracted.

        Raises
        ------
        TimeoutError
            If the result does not become ready within `max_wait_s`.
        RuntimeError
            For request failures, auth issues, or download errors.
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        zip_path = out_dir / "result.zip"

        poll_interval = 0.5
        deadline = time.monotonic() + max_wait_s

        while True:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Result not ready after {max_wait_s:.0f}s")

            try:
                with requests.get(
                    f"{self.remote_server.get_url()}/jobs/{job_id}/result",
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
                            error = str(r.json().get("error") or "").strip()
                        except (ValueError, AttributeError):  # a proxy's page, not the server's answer
                            error = r.text.strip()
                        if r.status_code == 422:
                            raise KonfAIAppClientError(f"The server refused job {job_id}:", error)
                        raise RuntimeError(f"Remote job failed: {error}" if error else "Remote job failed")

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
        return True

    @staticmethod
    def run_remote_job(func: Callable[..., None]) -> Callable[..., None]:
        """
        Decorator for KonfAIAppClient methods that submit work to the remote server.

        The wrapped method is treated as an "action" endpoint. For example, wrapping
        ``infer()`` will call ``POST /apps/{self.app}/infer``.

        Behavior:

        1. Introspects the wrapped function signature to filter kwargs.
        2. Builds a multipart request containing file fields for inputs, ground
           truth, and masks, plus scalar fields for other parameters. The
           operation's tunables (``REMOTE_OPTION_FIELDS``) travel as one JSON
           ``options`` field; if the server does not acknowledge them via
           ``accepted_options``, the submission fails instead of silently
           running without them.
        3. Submits the job and retrieves a ``job_id``.
        4. Streams logs until completion markers are received.
        5. Downloads and extracts results into the requested output directory.
        6. On SIGINT or SIGTERM, triggers cleanup and kills the remote job if it
           is still running.
        7. Always closes local file handles.

        Signal handling
        ---------------
        Uses ``ensure_finally_on_signals()`` so that SIGINT or SIGTERM raises
        ``CancelProcess``. This ensures the ``finally`` block runs and the remote
        kill request is attempted when needed.

        Notes
        -----
        - The decorated methods are "declarative": they do not implement logic
          themselves and typically contain only ``pass``.
        - Output directory is taken from the wrapped method's ``output``
          argument.

        Returns
        -------
        Callable[..., None]
            Wrapped method that performs remote submission + monitoring + download.
        """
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

            output = bound.arguments.pop("output", None)
            options = collect_remote_options(func.__name__, bound.arguments)
            files: list[tuple[str, Any]] = []
            data = {}
            dataset_zip_dir: str | None = None
            unit_zip_dirs: list[str] = []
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
                                    for source, unit_suffix in KonfAIApp._list_input_units([Path(p) for p in group]):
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
                            "The server is running a konfai-apps version too old to honour them; it would "
                            "silently ignore them.",
                            "Upgrade konfai-apps on the server, or drop these options.",
                        )

                    self.stream_logs(job_id)
                    self.download_result(job_id, output)
                    finished = True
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

    #: The apps whose ``needs`` are running, outermost first: one met twice is a cycle.
    _running_needs: ClassVar[list[str]] = []

    def __init__(self, app: str, download: bool, force_update: bool) -> None:
        """
        Create a local KonfAI app runner from either a HuggingFace model spec
        or a local directory.

        Parameters
        ----------
        app : str
            Either:
            - "repo_id:app_name" (HuggingFace style), or
            - a local path identifying a model directory.

        Notes
        -----
        Sets `self.app_repository` to either:
        - LocalAppRepositoryFromHF
        - LocalAppRepositoryFromDirectory
        """
        #: The cases the last `infer` predicted, ``None`` when it was interrupted.
        self._predicted: list[str] | None = None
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
        """
        Check whether the file has an extension supported by KonfAI datasets.

        Parameters
        ----------
        file : Path
            Candidate file.

        Returns
        -------
        bool
            True if the file matches one of `SUPPORTED_EXTENSIONS`.
        """
        lower = file.name.lower()
        # ITK's text .tfm is a transform file konfai's own listing does not know: staged for itktransform.
        return lower.endswith(".tfm") or any(lower.endswith("." + ext) for ext in SUPPORTED_EXTENSIONS)

    @staticmethod
    def _supported_suffix(file: Path) -> str:
        """
        Return the registered format extension of `file`, with a leading dot.

        For names carrying extra dots (e.g. ``patient.1.nii.gz``) this returns the
        longest matching supported extension (``.nii.gz``) rather than every dotted
        segment (``.1.nii.gz``), so the ``Volume_i`` copy keeps a name KonfAI can read.

        Parameters
        ----------
        file : Path
            A file already known to have a supported extension.

        Returns
        -------
        str
            The extension (dot-prefixed); falls back to `file.suffix` if nothing matches.
        """
        return storage_form(file)

    @staticmethod
    def _list_supported_files(paths: list[Path | str]) -> list[Path]:
        """
        Expand a list of input paths into a flat list of supported files.

        Each element in `paths` may be:
        - a file: must match supported extensions
        - a directory: recursively scanned for supported files, listed in
          sorted path order so that cases pair consistently across groups

        Parameters
        ----------
        paths : list[Path]
            Files and/or directories provided by the user.

        Returns
        -------
        list[Path]
            All discovered supported files.

        Raises
        ------
        AppRepositoryError
            If a path does not exist, or contains no supported files.
        """
        files = []
        for path in paths:
            if isinstance(path, str):
                raise AppRepositoryError(
                    f"'{path}' is a URI, and this command stages local files only.", "Copy the volume locally first."
                )
            if not path.exists():
                raise AppRepositoryError(
                    f"Input path does not exist: '{path}'.", "Check the path given to -i, --gt or --mask."
                )

            if path.is_file():
                if KonfAIApp._match_supported(path):
                    files.append(path)
                else:
                    raise AppRepositoryError(
                        f"'{path}' is not a supported image format.",
                        "Give a volume KonfAI reads (.mha, .nii.gz, .nrrd, DICOM, OME-Zarr...).",
                    )
            else:
                files.extend(sorted(f for f in path.rglob("*") if f.is_file() and KonfAIApp._match_supported(f)))
                if not files:
                    raise AppRepositoryError(f"No supported volume found in '{path}'.")
        return files

    @staticmethod
    def _directory_volume_suffix(path: Path) -> str | None:
        """Return the staging suffix if ``path`` is a directory that is ITSELF one volume.

        A DICOM series and an OME-Zarr store are directories, not files, so they must be staged
        whole (not fragmented into their slices/chunks). Returns the extension the KonfAI dataset
        backend resolves the staged volume under (``.ome.zarr``/``.zarr`` for an OME-Zarr store,
        ``""`` for a DICOM series directory (read as a bare ``Volume_i`` directory)) or ``None``
        for a plain directory that holds separate per-case files.
        """
        return directory_volume_form(path)

    @staticmethod
    def _is_dicom_file(path: Path) -> bool:
        """Whether a file carries the DICOM Part-10 magic: ``DICM`` at offset 128."""
        return is_dicom_file(path)

    @staticmethod
    def _list_input_units(paths: list[Path | str]) -> list[tuple[Path | str, str]]:
        """Expand input paths into ordered ``(source, staged_suffix)`` units for the ``Dataset/`` layout.

        A unit is either a single supported file, or a directory that is itself one volume (an
        OME-Zarr store or a DICOM series directory: see :meth:`_directory_volume_suffix`), or an
        OME-Zarr store named by a URI, read in place. A plain directory is walked so each contained
        file / store / series becomes its own case, in sorted order so cases pair consistently across
        input groups.

        Raises
        ------
        AppRepositoryError
            If a path does not exist, is an unsupported file, or yields no volume.
        """
        units: list[tuple[Path | str, str]] = []
        visited: set[Path] = set()

        def walk(path: Path) -> None:
            directory_suffix = KonfAIApp._directory_volume_suffix(path)
            if path.is_file():
                if KonfAIApp._match_supported(path):
                    units.append((path, KonfAIApp._supported_suffix(path)))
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
                # the caller's to make. The store is probed once, so a typo in the URI or a missing credential
                # is refused here, in the filesystem's own words, not at the first read.
                if not is_store_name(path.rstrip("/")):
                    raise AppRepositoryError(
                        f"'{path}' is a URI, and only an OME-Zarr store is read in place.",
                        "Copy the file locally first, or convert it to an OME-Zarr store.",
                    )
                if not uri.is_dir(path):
                    raise AppRepositoryError(
                        f"Input path does not exist: '{path}'.", "Check the path given to -i, --gt or --mask."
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
                suffix = KonfAIApp._directory_volume_suffix(matches[0])
                return KonfAIApp._unit_backend(matches[0], storage_form(matches[0]) if suffix is None else suffix)
        return "mha"

    @staticmethod
    def _unit_backend(source: Path, suffix: str) -> str:
        """The backend token a staged unit is read through: an OME-Zarr store, a DICOM series (a bare
        directory, no suffix), an ITK transform file (a ``.h5`` no ITK image reader takes: a field, an
        affine or a composite, which a Resample or a TransformPoints reads as a transform) or an image file."""
        if suffix in (".ome.zarr", ".zarr"):
            return "omezarr"
        if suffix == "":
            return "dicom"
        if suffix.lower() == ".tfm" or (
            suffix.lower() == ".h5" and not sitk.ImageFileReader.GetImageIOFromFileName(str(source))
        ):
            return "itktransform"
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
        backend = KonfAIApp._unit_backend(source, suffix)
        root = Path("Dataset" if backend == primary else f"Dataset_{backend}")
        # In lower case: the transform backend looks an entry up as <entry>.h5 or .tfm, an image by its stem.
        KonfAIApp.link_entry(source, root / case / f"{entry}{suffix.lower()}")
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
        yaml = YAML()
        with open(path, encoding="utf-8") as file:
            data = yaml.load(file)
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
        with open(path, "w", encoding="utf-8") as file:
            yaml.dump(data, file)

    @staticmethod
    def link_entry(src: Path, dst: Path) -> None:
        """Link the image entry ``src`` as ``dst``, with the pixel file a detached header (.mhd, .hdr) reads where it
        reads it from ``dst`` (``entry_links``): the header alone reads as nothing."""
        (header, _), *companions = entry_links(src, dst)
        KonfAIApp.symlink(header, dst)
        for part, companion in companions:
            if companion.exists() and companion.resolve() != part.resolve():
                from konfai.utils.errors import DatasetManagerError

                raise DatasetManagerError(
                    f"'{src}' and another input of its case both keep their pixels at '{companion.name}'.",
                    "Convert one of them to .mha or .nii.gz, which hold their pixels in the same file.",
                )
            companion.parent.mkdir(parents=True, exist_ok=True)
            KonfAIApp.symlink(part, companion)

    @staticmethod
    def symlink(src: Path, dst: Path) -> None:
        """
        Create a symlink from `dst` pointing to `src`, with safe replacement.

        If `dst` already exists:
        - directories are removed (unless they are symlinks)
        - files are unlinked

        On platforms or filesystems that do not support symlinks (Windows without
        Developer Mode raises OSError WinError 1314), each file is hard-linked where
        the filesystem allows it (same volume) and copied otherwise; a directory is
        rebuilt around its files.

        Parameters
        ----------
        src : Path
            Source file or directory.
        dst : Path
            Destination symlink path.
        """
        # ``is_symlink()`` also catches a BROKEN link (its target is gone), which ``exists()`` reports
        # as absent: left in place it makes both os.symlink and the copy fallback fail on FileExists.
        if dst.is_symlink() or dst.exists():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        dst.parent.mkdir(parents=True, exist_ok=True)

        try:
            os.symlink(src, dst, target_is_directory=src.is_dir())
        except OSError:
            # Windows without Developer Mode (WinError 1314), or a filesystem without symlink support.
            if src.is_dir():
                shutil.copytree(src, dst, copy_function=_link_or_copy)
            else:
                _link_or_copy(src, dst)

    def _write_inputs_to_dataset(self, inputs: list[list[Path | str]]) -> None:
        """
        Build the on-disk Dataset/ structure for inference/evaluation inputs.

        Expected structure:
            ./Dataset/P{idx}/Volume_{i}{suffix}

        (a unit whose storage backend differs from the first input's goes to ``./Dataset_<backend>``, see
        :meth:`_stage`).

        Where:
        - i is the input-group index (e.g., channel/modalities)
        - idx is the patient/case index

        Parameters
        ----------
        inputs : list[list[Path | str]]
            Nested list of paths. Each inner list is scanned for supported files.
        """
        KonfAIApp._stage_dataset()
        KonfAIApp._stage_groups(inputs, "Volume")

    @staticmethod
    def _stage_groups(groups: list[list[Path | str]], prefix: str) -> None:
        """Link each group's volumes as ``P{idx}/{prefix}_{i}`` (``_stage``: in the root of their backend). The idx-th
        volume of every group is case idx, so each group must list one volume per staged case (the first input group
        sets them)."""
        listed = [KonfAIApp._list_input_units(group) for group in groups]
        staged = {case.name for root in KonfAIApp._dataset_roots() for case in root.iterdir() if case.is_dir()}
        staged.update(KonfAIApp._remote_manifest())  # the cases read in place
        cases = len(staged) or (len(listed[0]) if listed else 0)
        if prefix == "Volume":
            # ./Dataset, the root every config reads, takes the backend of the first input staged on disk: a
            # store read in place lands in no root.
            local = next(((s, suffix) for s, suffix in listed[0] if isinstance(s, Path)), None) if listed else None
            primary = KonfAIApp._unit_backend(*local) if local is not None else "mha"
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
            for idx, (source, suffix) in enumerate(units):
                KonfAIApp._stage(source, suffix, f"P{idx:03d}", f"{prefix}_{i}", primary)

    @staticmethod
    def _dataset_entry(config_file: str, dataset_dir: Path) -> tuple[str, int]:
        """The format token and the level ``dataset_dir`` will be read with, per the resolved config's
        ``dataset_filenames``, under whichever workflow (``Predictor``, ``Evaluator``) the config holds;
        ``("mha", 0)`` when no entry names it.

        ``@N`` is a property of a dataset ENTRY: every group of that entry is read at that one level. So a
        synthesised default must be readable at the same level as the inputs it stands in for, and the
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
        with open(path, encoding="utf-8") as file:
            data = YAML().load(file)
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
        """Case ``name`` of ``group`` as ``shape`` uint8 voxels all at ``value``, placed by ``attributes``.

        Written slab by slab along the first spatial axis, about 16 MiB a slab, so a default mask never holds its
        volume. A format that takes no region write gets it whole, within the rank's memory budget only.
        """
        shape = [int(extent) for extent in shape]
        plane = int(np.prod([shape[0], *shape[2:]]))
        region = [shape[0], max(1, min(shape[1], (1 << 24) // plane)), *shape[2:]]
        stream = dataset.open_data_stream(group, name, shape, np.dtype(np.uint8), attributes, region_shape=region)
        if stream is None:
            from konfai.utils.budget import format_bytes
            from konfai.utils.errors import DatasetManagerError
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
        """Synthesise declared defaults for optional inputs the caller did not provide.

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

    def _write_gt_to_dataset(self, gt: list[list[Path | str]]) -> None:
        """
        Write ground-truth volumes into the Dataset/ structure.

        Expected structure:
            ./Dataset/P{idx}/Reference_{i}{suffix}

        Parameters
        ----------
        gt : list[list[Path | str]]
            Ground truth file paths grouped similarly to inputs.
        """
        KonfAIApp._stage_groups(gt, "Reference")

    def _write_mask_or_default(self, mask: list[list[Path | str]] | None, config_file: str) -> None:
        """
        Write mask volumes into the Dataset/ structure or generate default masks.

        If `mask` is None:
        - creates a mask of ones for each case using the shape/metadata of Volume_0, at the level
          ``config_file`` declares for its root (:meth:`_staged_cases`)

        If `mask` is provided:
        - symlinks mask files as:
            ./Dataset/P{idx}/Mask_{i}{suffix}

        Parameters
        ----------
        mask : list[list[Path | str]] | None
            Optional mask paths.
        """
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
        for link in KonfAIApp._dataset_roots():
            if link.is_symlink():
                link.unlink()
            elif not (link / _STAGED_MARKER).is_file():
                raise AppRepositoryError(
                    f"'{link.resolve()}' was not staged by konfai-apps, and this workspace stages its inputs there.",
                    "Nothing was deleted. Move it, or choose another --output (fine-tune) or --tmp-dir.",
                )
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
                shutil.copytree(result, output, dirs_exist_ok=True)
        else:
            # What a criterion saves by itself (an evaluation's MAE or Dice map, at the ``dataset`` path its
            # config names, ``./Evaluations/...``) lands in the workspace rather than in ``output``: bring it
            # along, unless one of the two folders holds the other already.
            result, target = Path(f"./{name}").resolve(), output.resolve()
            if result.exists() and result != target and target not in result.parents and result not in target.parents:
                shutil.copytree(result, target, dirs_exist_ok=True)
            KonfAIApp._clear_dataset()

    @staticmethod
    def _case_volumes(root: Path, cases: list[str]) -> dict[str, list[Path]]:
        """The volumes under ``root`` of each of ``cases``, in their order: a destination an earlier run
        wrote to keeps files of cases this run does not own. A directory that is itself one volume (a DICOM
        series, an OME-Zarr store) is one volume, not its slices or chunks."""
        found: dict[str, list[Path]] = {case: [] for case in cases}

        def walk(path: Path, case: str | None) -> None:
            case = path.name if path.name in found else case
            if path.is_file() or KonfAIApp._directory_volume_suffix(path) is not None:
                if case is not None and (path.is_dir() or KonfAIApp._match_supported(path)):
                    found[case].append(path)
            elif path.is_dir():
                for child in sorted(path.iterdir(), key=lambda entry: entry.name):
                    walk(child, case)

        if root.exists():
            walk(root, None)
        return found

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
        """
        Run inference locally for the given inputs.

        Steps:
        1. Build Dataset/ from `inputs`
        2. Install inference assets (models/config) via `self.app_repository.install_inference`
        3. Call `konfai.predictor.predict(...)`
        4. Copy generated predictions into `output` if they exist

        Notes
        -----
        - Executes inside an isolated temporary workspace (via run_distributed_app).
        - GPU defaults to `cuda_visible_devices()`.
        """
        gpu = cuda_visible_devices() if gpu is None else gpu
        self._write_inputs_to_dataset(inputs)
        self._run_needs(inputs, gpu, cpu, quiet)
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
        predictor = predict(
            models_path,
            True,
            gpu,
            cpu,
            quiet,
            False,
            Path(prediction_file).resolve(),
            predictions_dir=result_dir,
        )
        self._predicted = getattr(predictor, "predicted", None)
        self._collect_result(output, tmp_dir, "Predictions")
        for case, volumes in KonfAIApp._case_volumes(output, self._predicted or []).items():
            print(f"[KonfAI-Apps] {case}: {', '.join(str(volume) for volume in volumes)}")
        # What ran, beside what it wrote: the app, its revision, its preset and every --set, in order.
        output.mkdir(parents=True, exist_ok=True)
        record = self.app_repository.record(config_overrides)
        (output / RUN_RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    def _run_needs(self, inputs: list[list[Path | str]], gpu: list[int], cpu: int | None, quiet: bool) -> None:
        """Run each app this one ``needs`` on the same cases first, and stage its output beside the case's inputs
        as the group it is needed as (``./Dataset/P000/total.mha``), where a stage of this app's chain reads it
        (``Crop: {source: total}``). The needed app takes as many of the inputs as it declares; it stages the
        cases in the same order, so they carry the same names."""
        for group, app_id in self.app_repository.get_needs().items():
            if app_id in KonfAIApp._running_needs:
                cycle = " -> ".join([*KonfAIApp._running_needs, app_id])
                raise AppRepositoryError(
                    f"The apps' needs form a cycle: {cycle}.", "An app cannot need itself, directly or through others."
                )
            KonfAIApp._running_needs.append(app_id)
            try:
                needed = KonfAIApp(app_id, download=True, force_update=False)
                output = Path(f"./Needs/{group}").resolve()
                declared = max(len(needed.app_repository.get_inputs()), 1)
                needed.infer(inputs[:declared], output, gpu=gpu, cpu=cpu, quiet=quiet)
                produced = next(iter(needed.app_repository.get_outputs()), None)
                primary = self._detect_group_format(Path("Dataset"), "Volume_0")
                for case, volumes in self._case_volumes(output, needed._predicted or []).items():
                    named = [volume for volume in volumes if volume.name.startswith(f"{produced}.")]
                    chosen = named or volumes
                    if len(chosen) != 1:
                        raise AppRepositoryError(
                            f"'{app_id}', which this app needs as '{group}', wrote {len(volumes)} volume(s) for case"
                            f" '{case}', and no single one of them is its output '{produced}'.",
                            "Give the needed app one output volume per case, named after its first app.json output.",
                        )
                    self._stage(chosen[0], self._supported_suffix(chosen[0]), case, group, primary)
            finally:
                KonfAIApp._running_needs.pop()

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
        """
        Run evaluation locally against ground-truth.

        Steps:
        1. Build Dataset/ from inputs and gt
        2. Ensure masks exist (provided or generated)
        3. Install evaluation assets via `self.app_repository.install_evaluation`
        4. Call `konfai.evaluator.evaluate(...)`
        5. Copy evaluation outputs into `output`

        Notes
        -----
        - Runs inside an isolated workspace (run_distributed_app).
        - GPU defaults to `cuda_visible_devices()`.
        """
        gpu = cuda_visible_devices() if gpu is None else gpu
        self._write_inputs_to_dataset(inputs)
        if gt:  # an evaluation of the prediction alone (a field's Jacobian) has no reference
            self._write_gt_to_dataset(gt)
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
        """
        Run uncertainty estimation locally: an evaluation of the stack (``Volume_0``), against the references ``gt``
        (``Reference_i``) an uncertainty config reads beside it (an ensemble's landmarks, a segmentation it
        propagates).

        Steps:
        1. Validate that inputs are multi-component inference stacks
        2. Install uncertainty assets via `self.app_repository.install_uncertainty`
        3. Call evaluator with an explicit output directory (./Uncertainties)
        4. Copy uncertainty results into `output`

        Notes
        -----
        - Runs inside an isolated workspace (run_distributed_app).
        - GPU defaults to `cuda_visible_devices()`.
        """
        gpu = cuda_visible_devices() if gpu is None else gpu
        self._write_inference_stack_to_dataset(inputs)
        if gt:
            self._write_gt_to_dataset(gt)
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
        ``<output>/<case>/report.md`` and ``report.json`` (the verdict, each error with its box in millimetres) and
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
        units = [[source for source, _ in self._list_input_units(group)] for group in given]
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
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if provider == "scout" and gpu is not None:  # its server starts on the run's first GPU
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu[0])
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
            for index, files in enumerate(zip(*groups, strict=True)):
                name = f"P{index:03d}"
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
        finally:  # the devices this process sees are its own again: the next workflow chooses among them all
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            if visible is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = visible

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
        - runs evaluation only if ``gt`` is provided
        - runs uncertainty only if ``uncertainty=True``
        - has KonfAI Scout inspect each result only if ``inspect`` names who reads (a provider of
          :meth:`inspect`), ``gt`` being its reference for a segmentation or a synthesis
        """
        gpu = cuda_visible_devices() if gpu is None else gpu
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
        # The stages below stage the predictions by position: a case the prediction set aside would put
        # every later prediction on the next case's reference, or score what an earlier run left in its place.
        staged = [f"P{idx:03d}" for idx in range(len(KonfAIApp._list_input_units(inputs[0])))]
        volumes = [volume for files in KonfAIApp._case_volumes(predictions_dir, staged).values() for volume in files]
        from .ensemble import is_stack

        outputs = [volume for volume in volumes if not is_stack(volume)]
        inference_stacks = [volume for volume in volumes if is_stack(volume)]
        missing = [case for case in staged if self._predicted is not None and case not in self._predicted]
        if (gt is not None or uncertainty or inspect) and missing:
            raise AppRepositoryError(
                f"Case(s) {', '.join(missing)} have no prediction: their inputs could not be"
                " read, and the stages after the prediction pair each prediction with its case by position.",
                f"Fix or leave out those inputs and run the pipeline again; the other predictions are in"
                f" '{predictions_dir}'.",
            )
        if gt is not None:
            self.evaluate([outputs], gt, output / "Evaluations", mask, evaluation_file, gpu, cpu, quiet, tmp_dir)
        if uncertainty:
            self.uncertainty([inference_stacks], output / "Uncertainties", uncertainty_file, gpu, cpu, quiet, tmp_dir)
        if inspect:
            # a case's result is one volume, the app's first output; a registration's --gt is what its evaluation
            # file reads (images, landmarks), which is not Scout's reference: it is inspected without one
            produced = next(iter(self.app_repository.get_outputs()), None)
            results = []
            for case, found in KonfAIApp._case_volumes(predictions_dir, staged).items():
                found = [volume for volume in found if not is_stack(volume)]
                named = [volume for volume in found if volume.name.startswith(f"{produced}.")] or found
                if len(named) != 1:
                    raise AppRepositoryError(
                        f"Case '{case}' has {len(named)} predicted volume(s) that can be the app's output"
                        f" '{produced}', and Scout inspects one result a case.",
                        f"'{predictions_dir}' keeps what an earlier run wrote there: inspect the one meant with"
                        " `konfai-apps inspect`, or predict into an empty folder.",
                    )
                results.append(named[0])
            reference = gt if self.app_repository.get_task() != "registration" else None
            self.inspect(
                [*inputs, results],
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
        """
        Fine-tune one or several checkpoints of the app locally.

        Steps:

        1. Install training assets/config and resolve the selected checkpoint(s) via
           `self.app_repository.install_fine_tune`.
        2. Link the user dataset into ./Dataset.
        3. For each selected checkpoint: sanitize it to weights-only, write a per-model config with a
           distinct ``train_name``, run `konfai.trainer.train(...)` in resume mode, then copy the
           produced checkpoint back into the output app.

        By default the output directory is left as a clean, resolvable app bundle (app.json + config +
        code + fine-tuned checkpoint(s)) with training artifacts (Checkpoints/Statistics) kept out of it.
        Pass ``keep_training_artifacts=True`` to instead write ``Checkpoints/``/``Statistics/`` into the
        workspace, so a caller that runs in the workspace (konfai-mcp) keeps the full, inspectable run.

        Notes
        -----
        - Runs inside an isolated workspace (run_distributed_app). The CLI passes ``tmp_dir=output``
          (the workspace IS the output dir); other callers get the bundle files copied into ``output``.
        - Fine-tuning requires a CUDA GPU when the loss relies on GPU-only components.
        - `models` selects which checkpoint(s) to fine-tune (default: the first available).
        """
        gpu = cuda_visible_devices() if gpu is None else gpu

        staged = Path("./Dataset")
        KonfAIApp._clear_dataset()  # before the install writes into the workspace
        selected_models = self.app_repository.install_fine_tune(
            config_file, Path("./"), name, epochs, it_validation, models, config_overrides, batch_size=batch_size
        )
        KonfAIApp.symlink(dataset, staged.absolute())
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
            for support in Path(".").rglob("*"):
                if not support.is_file() or "__pycache__" in support.parts:
                    continue
                if support.suffix.lower() not in {".py", ".yml", ".yaml"}:
                    continue
                if support.resolve() == config_path.resolve():
                    continue
                dest = train_root / support
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(support, dest)
        art_root = artifacts_root.resolve() if artifacts_root is not None else train_root
        try:
            for checkpoint_name, checkpoint_src in selected_models:
                stem = Path(checkpoint_name).stem
                train_name = f"{name}_{stem}"

                sanitized_ckpt = train_root / f"{stem}_init.safetensors"
                save_weights(KonfAIApp._weights_only_checkpoint(checkpoint_src), sanitized_ckpt)

                model_config = train_root / f"{config_path.stem}_{stem}{config_path.suffix}"
                yaml = YAML()
                with open(config_path) as file:
                    data = yaml.load(file)
                data["Trainer"]["train_name"] = train_name
                with open(model_config, "w") as file:
                    yaml.dump(data, file)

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
                skip = {"Dataset"}
                for artifact in Path(".").rglob("*"):
                    if not artifact.is_file() or "__pycache__" in artifact.parts or skip.intersection(artifact.parts):
                        continue
                    dst = output_dir / artifact.relative_to(".")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(artifact, dst)
        finally:
            if work_dir is not None:
                shutil.rmtree(work_dir, ignore_errors=True)
            self._clear_dataset()

    def __str__(self) -> str:
        return str(self.app_repository)


run_remote_job = KonfAIAppClient.run_remote_job
