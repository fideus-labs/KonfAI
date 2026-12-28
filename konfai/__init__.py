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

"""Top-level helpers and runtime utilities exposed by the KonfAI package."""

import datetime
import os
import ssl
from importlib import metadata
from itertools import takewhile
from pathlib import Path

# ``torch``, ``psutil`` and ``pynvml`` are imported at their point of use so that ``import konfai``
# stays light. The remote-server helpers speak plain HTTP over the stdlib.
from konfai.utils.errors import ConfigError, KonfAIError

try:
    __version__ = metadata.version("konfai")
except metadata.PackageNotFoundError:
    __version__ = "unknown"


def checkpoints_directory() -> Path:
    """Return the configured checkpoint output directory."""
    return Path(_get_env("KONFAI_CHECKPOINTS_DIRECTORY"))


def predictions_directory() -> Path:
    """Return the configured prediction output directory."""
    return Path(_get_env("KONFAI_PREDICTIONS_DIRECTORY"))


def evaluations_directory() -> Path:
    """Return the configured evaluation output directory."""
    return Path(_get_env("KONFAI_EVALUATIONS_DIRECTORY"))


def statistics_directory() -> Path:
    """Return the configured statistics output directory."""
    return Path(_get_env("KONFAI_STATISTICS_DIRECTORY"))


def transforms_directory() -> Path:
    """Return the configured transform output directory."""
    return Path(_get_env("KONFAI_TRANSFORMS_DIRECTORY"))


def config_file() -> Path:
    """Return the active configuration file used by the current workflow."""
    return Path(_get_env("KONFAI_config_file"))


def konfai_state() -> str:
    """Return the current KonfAI workflow state stored in the environment."""
    return _get_env("KONFAI_STATE")


def konfai_root() -> str:
    """Return the root configuration section name for the current workflow."""
    return _get_env("KONFAI_ROOT")


class RemoteServer:
    """Connection settings for a remote KonfAI Apps server."""

    def __init__(
        self, host: str, port: int, token: str | None, https: bool = False, ca_cert: str | None = None
    ) -> None:
        self.host = host
        self.port = port
        self.token = token
        # A certificate to trust is only ever an HTTPS server's.
        self.https = https or ca_cert is not None
        self.ca_cert = ca_cert
        self.timeout = 10

    def __str__(self) -> str:
        return f"{self.host}|{self.port}"

    def get_headers(self) -> dict[str, str]:
        """Return the HTTP headers required to talk to the remote server."""
        if self.token:
            return {"Authorization": f"Bearer {self.token}"}
        return {}

    def get_url(self) -> str:
        """Return the base URL of the remote server."""
        return f"{'https' if self.https else 'http'}://{self.host}:{self.port}"

    @property
    def verify(self) -> str | bool:
        """What an HTTPS server's certificate is checked against: ``ca_cert``, else the system's authorities."""
        return self.ca_cert or True

    def ssl_context(self) -> ssl.SSLContext | None:
        """The context ``urlopen`` checks an HTTPS server's certificate in, as :attr:`verify` says; None over HTTP."""
        return ssl.create_default_context(cafile=self.ca_cert) if self.https else None

    def get_json(self, path: str, timeout_s: float, params: list[tuple[str, int]] | None = None) -> dict:
        """The JSON body of ``GET <base url>/<path>``; a failed status raises (``HTTPError``), and so does a
        redirect: urllib would follow it with the token, to any host and over plain HTTP."""
        import json
        from urllib.parse import urlencode
        from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

        class _Refused(HTTPRedirectHandler):
            def redirect_request(self, *_args, **_kwargs) -> None:
                return None

        url = f"{self.get_url()}/{path}"
        if params:
            url += "?" + urlencode(params)
        opener = build_opener(_Refused, HTTPSHandler(context=self.ssl_context()))
        # The scheme is one of this class's two constants (get_url), never caller input: no file:// reach.
        with opener.open(Request(url, headers=self.get_headers()), timeout=timeout_s) as response:  # nosec B310
            return json.loads(response.read().decode("utf-8"))


def cuda_visible_devices() -> list[int]:
    """
    Return the GPU indices visible to the current process.

    Returns
    -------
    list[int]
        GPU ids exposed through ``CUDA_VISIBLE_DEVICES``, up to its first negative one as CUDA reads it, or counted
        without a call that would make this process keep them (``torch.cuda.is_available`` does).
    """
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        value = os.environ["CUDA_VISIBLE_DEVICES"]
        try:
            return list(takewhile(lambda gpu: gpu >= 0, (int(gpu) for gpu in value.split(",") if gpu != "")))
        except ValueError:
            # --gpu names these indices and the launcher writes the chosen ones back: a UUID fits neither.
            raise ConfigError(
                f"CUDA_VISIBLE_DEVICES={value!r} names a GPU by something other than its index.",
                "KonfAI selects GPUs by the integer indices CUDA_VISIBLE_DEVICES lists: export indices"
                " (e.g. CUDA_VISIBLE_DEVICES=0,1; `nvidia-smi -L` numbers the GPUs) or unset it.",
            ) from None
    else:
        import torch

        return list(range(torch.cuda.device_count()))


def get_available_devices(
    remote_server: RemoteServer | None = None, timeout_s: float = 2.0
) -> tuple[list[int], list[str]]:
    """
    Return the available GPU indices and their display names.

    Parameters
    ----------
    remote_server : RemoteServer | None, optional
        Remote server to query instead of the local machine.
    timeout_s : float, optional
        HTTP timeout used for remote requests.

    Returns
    -------
    tuple[list[int], list[str]]
        Available device indices and the corresponding device names.
    """
    if remote_server is not None:
        data = remote_server.get_json("available_devices", timeout_s)
        return data["devices_index"], data["devices_name"]
    else:
        from torch.cuda import get_device_name, is_available

        if not is_available():  # NVML counts a card this torch's CUDA cannot use (a driver too old)
            return [], []
        devices_index = cuda_visible_devices()
        # Torch reindexes devices after CUDA_VISIBLE_DEVICES masking: the names are resolved
        # through local ordinals (0..N-1), the returned ids stay the user-facing ones.
        return devices_index, [get_device_name(local_index) for local_index in range(len(devices_index))]


def get_ram(remote_server: RemoteServer | None = None, timeout_s: float = 2.0) -> tuple[float, float]:
    """
    Return used and total RAM in gigabytes.

    Parameters
    ----------
    remote_server : RemoteServer | None, optional
        Remote server to query instead of the local machine.
    timeout_s : float, optional
        HTTP timeout used for remote requests.

    Returns
    -------
    tuple[float, float]
        Used RAM and total RAM in gigabytes.
    """
    if remote_server is not None:
        data = remote_server.get_json("ram", timeout_s)
        return data["used_gb"], data["total_gb"]
    else:
        import psutil

        ram = psutil.virtual_memory()
        used_gb = (ram.total - ram.available) / (1024**3)
        total_gb = ram.total / (1024**3)
        return used_gb, total_gb


def get_vram(
    devices: list[int], remote_server: RemoteServer | None = None, timeout_s: float = 2.0
) -> tuple[float, float]:
    """
    Return used and total VRAM in gigabytes for the selected devices.

    Parameters
    ----------
    devices : list[int]
        GPU indices to inspect.
    remote_server : RemoteServer | None, optional
        Remote server to query instead of the local machine.
    timeout_s : float, optional
        HTTP timeout used for remote requests.

    Returns
    -------
    tuple[float, float]
        Used VRAM and total VRAM in gigabytes.
    """
    if remote_server is not None:
        data = remote_server.get_json("vram", timeout_s, params=[("devices", device) for device in devices])
        return data["used_gb"], data["total_gb"]
    else:
        try:
            import pynvml
        except ImportError:
            raise KonfAIError(
                "GPU monitoring",
                "nvidia-ml-py is required for local VRAM queries. Install it with `pip install konfai[monitoring]`.",
            ) from None
        used_gb = 0.0
        total_gb = 0.0
        pynvml.nvmlInit()
        for device_index in devices:
            info = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(device_index))
            used_gb += info.used / (1024**3)
            total_gb += info.total / (1024**3)
        return used_gb, total_gb


def current_date() -> str:
    """Return the current timestamp formatted for KonfAI output folders."""
    return datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")


def _get_env(var: str) -> str:
    value = os.environ.get(var)
    if value is None:
        raise RuntimeError(f"Environment variable '{var}' is not set.")
    return value


#: What an install must carry for the check below to pass, as ``pip name -> import name``. Every entry
#: is declared by konfai or by konfai-apps, so a correct install satisfies it: an optional extra does
#: not belong here, it would fail the check on an install that has nothing wrong with it.
_KONFAI_DEPS: dict[str, str] = {
    "torch": "torch",
    "tqdm": "tqdm",
    "numpy": "numpy",
    "ruamel.yaml": "ruamel.yaml",
    "psutil": "psutil",
    "SimpleITK": "SimpleITK",  # konfai-apps
    "nvidia-ml-py": "pynvml",  # konfai-apps, via konfai[monitoring]; IMPORTANT: pip != import
}


def _try_import(import_name: str) -> str | None:
    try:
        __import__(import_name)
        return None
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def check_server(remote_server: RemoteServer, timeout_s: float = 2.0) -> tuple[bool, str]:
    """
    Check whether a remote KonfAI Apps server is reachable and healthy.

    Parameters
    ----------
    remote_server : RemoteServer
        Remote server connection settings.
    timeout_s : float, optional
        HTTP timeout used for the health check.

    Returns
    -------
    tuple[bool, str]
        A boolean success flag and a human-readable status message.
    """
    from urllib.error import HTTPError, URLError

    try:
        # Through the server object's own get_json: Slicer hands in a RemoteServer of its own.
        data = remote_server.get_json("health", timeout_s)
        if data.get("status") != "ok":
            return False, f"Unexpected response: {data}"

        return True, "OK"

    except HTTPError as error:
        if error.code == 401:
            return False, "Unauthorized (invalid or missing token)"
        if error.code == 403:
            return False, "Forbidden"
        return False, f"HTTP {error.code}"
    except URLError as error:
        if isinstance(error.reason, TimeoutError):
            return False, "Timeout"
        if isinstance(error.reason, ConnectionRefusedError):
            return False, "Connection refused"
        return False, str(error.reason)
    except TimeoutError:
        return False, "Timeout"
    except Exception as e:
        return False, str(e)


def check_konfai_install() -> tuple[bool, dict]:
    """
    Checks that KonfAI dependencies are importable.

    Returns
    -------
    tuple[bool, dict]
        A pair containing a global success flag and a report dictionary with the
        keys ``missing``, ``errors``, and ``versions``.
    """
    missing: list[str] = []
    errors: dict[str, str] = {}
    versions: dict[str, str] = {}

    deps = dict(_KONFAI_DEPS)
    for pip_name, import_name in deps.items():
        # best effort version lookup
        try:
            versions[pip_name] = metadata.version(pip_name)
        except metadata.PackageNotFoundError:
            versions[pip_name] = "not installed"
        except Exception:
            versions[pip_name] = "unknown"

        err = _try_import(import_name)
        if err is None:
            continue

        if versions[pip_name] == "not installed":
            missing.append(pip_name)
        else:
            errors[pip_name] = err

    return len(missing) == 0 and len(errors) == 0, {
        "missing": missing,
        "errors": errors,
        "versions": versions,
    }


class KonfAIPackagesError(RuntimeError):
    """Raised when required Python packages for KonfAI are missing/broken."""


def assert_konfai_install() -> None:
    """
    Raise :class:`KonfAIPackagesError` if the KonfAI dependency check fails.
    """
    is_konfai_install, report = check_konfai_install()
    if not is_konfai_install:
        lines = ["KonfAI dependency check failed."]

        if report["missing"]:
            lines.append("\nMissing packages:")
            lines.extend(f"  - {p}" for p in report["missing"])

        if report["errors"]:
            lines.append("\nImport/runtime errors:")
            for p, e in report["errors"].items():
                lines.append(f"  - {p}: {e}")

        raise KonfAIPackagesError("\n".join(lines))


#: The Python workflow API (:mod:`konfai.api`), re-exported lazily: torch and the engines load
#: on first use only.
_API_EXPORTS = (
    "transform",
    "plan_transform",
    "evaluate",
    "predict",
    "train",
    "train_model",
    "predict_model",
    "import_bundle",
    "export_bundle",
    "TransformResult",
    "EvaluationResult",
)


def __getattr__(name: str):
    if name in _API_EXPORTS:
        from konfai import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals()) + list(_API_EXPORTS))
