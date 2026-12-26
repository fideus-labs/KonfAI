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


"""Logs and TensorBoard: the console capture, the run log, the data-log strategies."""

import logging
import os
import re
import shutil
import socket
import subprocess  # nosec B404
import sys
import time
import traceback
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, TextIO, cast

import numpy as np
import tqdm

from konfai import (
    __version__,
    evaluations_directory,
    konfai_state,
    predictions_directory,
    statistics_directory,
    transforms_directory,
)
from konfai.utils.errors import ConfigError, KonfAIError, KonfAIWarning

if TYPE_CHECKING:
    # TRAIN and PREDICTION import the writer they open; TensorBoard stays out of the other workflows.
    from torch.utils.tensorboard.writer import SummaryWriter

    from konfai.data.data_manager import BatchSample
    from konfai.network.network import Network


class NullSummaryWriter:
    """Stands in for TensorBoard's ``SummaryWriter`` when the extra is absent: every ``add_*`` and
    ``close`` call is absorbed; only the curves are lost."""

    def __getattr__(self, name: str):
        def _absorb(*args, **kwargs) -> None:
            return None

        return _absorb


def summary_writer(log_dir: Path, rank: int) -> "SummaryWriter | NullSummaryWriter":
    """The TensorBoard writer of a run. Rank 0 alone writes the curves, and a missing TensorBoard never
    refuses the run: only the curves are lost."""
    if rank != 0:
        return NullSummaryWriter()
    try:
        from torch.utils.tensorboard.writer import SummaryWriter
    except ImportError:
        print(
            "[KonfAI] TensorBoard is not installed: no curves or images will be logged"
            " (pip install konfai[tensorboard] to keep them)."
        )
        return NullSummaryWriter()
    return SummaryWriter(log_dir=log_dir)


def _log_signal_format(array: np.ndarray) -> dict[str, np.ndarray]:
    return {str(i): channel for i, channel in enumerate(array)}


def _log_image_format(array: np.ndarray) -> np.ndarray:
    if len(array.shape) == 2:
        array = np.expand_dims(array, axis=0)

    if len(array.shape) == 3 and array.shape[0] != 1:
        array = np.expand_dims(array, axis=0)
    if len(array.shape) == 4:
        array = array[:, array.shape[1] // 2]

    array = array.astype(float)
    b = -np.min(array)
    if (np.max(array) + b) > 0:
        return (array + b) / (np.max(array) + b)
    else:
        return 0 * array


def _log_images_format(array: np.ndarray) -> np.ndarray:
    result = []
    for n in range(array.shape[0]):
        result.append(_log_image_format(array[n]))
    return np.stack(result, axis=0)


def _log_video_format(array: np.ndarray) -> np.ndarray:
    result_list = []
    for t in range(array.shape[1]):
        result_list.append(_log_images_format(array[:, t, ...]))
    result = np.stack(result_list, axis=1)

    # [B, T, C, Y, X]: the channels (axis 2) become the three colors of each sample's frame.
    nb_channel = result.shape[2]
    if nb_channel < 3:
        channel_split = [result[:, :, :1] for i in range(3)]
    else:
        channel_split = np.array_split(result, 3, axis=2)
    array = np.zeros((result.shape[0], result.shape[1], 3, *list(result.shape[3:])))
    for i, channels in enumerate(channel_split):
        array[:, :, i] = np.mean(channels, axis=2)
    return array


class DataLog(Enum):
    """TensorBoard logging strategy selected in YAML runtime configs."""

    SIGNAL = "SIGNAL"
    IMAGE = "IMAGE"
    IMAGES = "IMAGES"
    VIDEO = "VIDEO"
    AUDIO = "AUDIO"

    @classmethod
    def parse(cls, entries: list[str] | None) -> dict[str, tuple["DataLog", int]]:
        """``{target: (strategy, count)}`` from ``"group_or_module/STRATEGY/N"`` entries; a ``:``-spelled
        module path is keyed by its dotted name."""
        parsed: dict[str, tuple[DataLog, int]] = {}
        for entry in entries or []:
            try:
                target, strategy, count = entry.split("/")
                parsed[target.replace(":", ".")] = (cls[strategy], int(count))
            except (ValueError, KeyError) as error:
                raise ConfigError(
                    f"Invalid data_log entry '{entry}'.",
                    f"Write 'group_or_module/STRATEGY/N', STRATEGY one of {', '.join(cls.__members__)}"
                    " and N the number of samples to log.",
                ) from error
        return parsed

    def __call__(self, tb: "SummaryWriter | NullSummaryWriter", name: str, layer: np.ndarray, it: int):
        if self == DataLog.SIGNAL:
            for b in range(layer.shape[0]):
                tb.add_scalars(name, _log_signal_format(layer[b, :, 0]), layer.shape[0] * it + b)
        elif self == DataLog.IMAGE:
            return tb.add_image(name, _log_image_format(layer[0]), it)
        elif self == DataLog.IMAGES:
            return tb.add_images(name, _log_images_format(layer), it)
        elif self == DataLog.VIDEO:
            return tb.add_video(name, _log_video_format(layer), it)
        elif self == DataLog.AUDIO:
            return tb.add_audio(name, _log_image_format(layer), it)
        else:
            raise ValueError(f"Unsupported DataLog type: {self}")


def draw_data_log(
    data_log: dict[str, tuple[DataLog, int]],
    tb: "SummaryWriter | NullSummaryWriter",
    prefix: str,
    batch_sample: "BatchSample",
    models: "dict[str, Network]",
    it: int,
) -> None:
    """Draw the targets of ``data_log`` under ``prefix``: a group from the batch, a layer from each of ``models``,
    named with the suffix that keys it."""
    layers = []
    for name, (draw, count) in data_log.items():
        if name in batch_sample:
            draw(tb, f"{prefix}/{name}", batch_sample[name].tensor[:count].detach().cpu().numpy(), it)
        else:
            layers.append(name)
    if layers:
        inputs = [item.tensor for item in batch_sample.values() if item.is_input]
        for suffix, model in models.items():
            for name, layer, _ in model.get_layers(inputs, layers):
                draw, count = data_log[name]
                draw(tb, f"{prefix}/{name}{suffix}", layer[:count].detach().cpu().numpy(), it)


def _bar_key(line: str) -> str:
    """What identifies a progress bar across its redraws: its text up to the first digit."""
    return re.split(r"\d", line, maxsplit=1)[0]


ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")

_KONFAI_ROOT = str(Path(__file__).resolve().parents[2])


def _show_warning(message, category, filename, lineno, file=None, line=None) -> None:
    """KonfAI's own warnings read as its other messages; a third party's keep Python's format. Own is a
    ``KonfAIWarning``, whose frame a ``stacklevel`` may place in the caller's code, or a warning raised
    from a file under the package's directory. That prefix has no separator, so the sibling packages
    (``konfai_apps``, ``konfai_mcp``, ``konfai_studio``, or ``konfai-apps/`` beside ``konfai/`` in a
    source tree) count as own too."""
    if issubclass(category, KonfAIWarning) or str(filename).startswith(_KONFAI_ROOT):
        text = f"[KonfAI] WARNING: {message}\n"
    else:
        text = warnings.formatwarning(message, category, filename, lineno, line)
    try:
        (file or sys.stderr).write(text)
    except (OSError, ValueError):
        pass


@contextmanager
def konfai_warnings() -> Iterator[None]:
    """Show KonfAI's warnings as its other messages inside the block, as a run's ``Log`` does."""
    previous = warnings.showwarning
    warnings.showwarning = _show_warning
    try:
        yield
    finally:
        warnings.showwarning = previous


class _ConsoleHandler(logging.Handler):
    """The ``konfai`` logger's records, spelled as the console's other messages, to the current stderr."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            sys.stderr.write(f"[KonfAI] {record.levelname}: {record.getMessage()}\n")
        except (OSError, ValueError):
            pass


_CONSOLE_HANDLER = _ConsoleHandler(logging.WARNING)


class ProgressBar(tqdm.tqdm):
    """A tqdm bar that draws its final state before it clears itself (``leave=False``).

    tqdm skips the frames inside its refresh interval and clears such a bar without drawing the last
    one, so the run's log, which records what is drawn, would end on a stale frame.
    """

    def close(self) -> None:
        if not self.disable and not self.leave:
            self.refresh()
        super().close()


class MinimalLog:
    """Capture stdout/stderr while keeping a one-line rolling status buffer."""

    # Off a terminal, at most one redrawn progress-bar frame is mirrored per this many seconds.
    _MIRROR_REDRAW_EVERY = 2.0

    def __init__(self, rank: int = 0) -> None:
        self._stdout_bak = sys.stdout
        self._stderr_bak = sys.stderr
        self._buffered_line = ""
        self.verbose = os.environ.get("KONFAI_VERBOSE", "True") == "True"
        self.rank = rank
        try:
            self._mirror_is_tty = bool(self._stdout_bak.isatty())
        except (AttributeError, ValueError, OSError):
            self._mirror_is_tty = False
        self._mirror_last_redraw = 0.0
        self._mirror_at_line_start = True
        # Folded frames withheld by the throttle, one slot per bar (interleaved bars keep their own).
        self._mirror_pending: dict[str, str] = {}

    def __enter__(self):
        sys.stdout = cast(TextIO, self)
        sys.stderr = cast(TextIO, self)
        self._show_warning_bak = warnings.showwarning
        warnings.showwarning = _show_warning
        logger = logging.getLogger("konfai")
        self._owns_handler = _CONSOLE_HANDLER not in logger.handlers
        if self._owns_handler:
            logger.addHandler(_CONSOLE_HANDLER)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # The throttled frames are emitted here, so the sink ends on the bar's final state.
        self._mirror_emit_pending()
        if self._owns_handler:
            logging.getLogger("konfai").removeHandler(_CONSOLE_HANDLER)
        warnings.showwarning = self._show_warning_bak
        sys.stdout = self._stdout_bak
        sys.stderr = self._stderr_bak

    def write(self, msg: str):
        if not msg:
            return
        msg_clean = ANSI_ESCAPE_RE.sub("", msg)
        # A CRLF line ending is not a redraw.
        redraw = "\r" in msg_clean.replace("\r\n", "\n") or "[A" in msg
        if redraw:
            self._buffered_line = msg_clean.split("\r")[-1].strip()
        else:
            self._buffered_line = msg_clean.strip()

        if self.verbose and (self.rank == 0 or "KONFAI_CLUSTER" in os.environ):
            self._mirror(msg, redraw)

    def _mirror(self, msg: str, redraw: bool) -> None:
        # Off a terminal the mirror sends the folded line instead of every frame, throttled; a skipped
        # frame is kept pending so a bar's final state lands before whatever message follows it.
        if not self._mirror_is_tty:
            if redraw and not self._buffered_line:
                return  # a bar clearing itself: nothing to show
            if redraw:
                now = time.monotonic()
                if now - self._mirror_last_redraw < self._MIRROR_REDRAW_EVERY:
                    self._mirror_pending[_bar_key(self._buffered_line)] = self._buffered_line
                    return
                self._mirror_last_redraw = now
                held = self._mirror_take_pending(exclude=_bar_key(self._buffered_line))
                msg = f"{held}{self._buffered_line}\n"
            elif not msg.strip() and self._mirror_at_line_start:
                # A bar's cursor positioning (a bare newline) would leave a blank line in a log.
                return
            else:
                msg = f"{self._mirror_take_pending()}{msg}"
            self._mirror_at_line_start = msg.endswith("\n")
        self._mirror_write(msg)

    def _mirror_write(self, text: str) -> None:
        # Best-effort: a broken pipe (the mirror's reader is gone) never stops the job.
        try:
            try:
                self._stdout_bak.write(text)
            except UnicodeEncodeError as error:
                # A console outside UTF-8 (a Windows pipe) shows what it cannot encode escaped. The
                # stream names its code page; the error of a single-byte one only says 'charmap'.
                encoding = getattr(self._stdout_bak, "encoding", None) or error.encoding
                self._stdout_bak.write(text.encode(encoding, "backslashreplace").decode(encoding))
            self._stdout_bak.flush()
        except (BrokenPipeError, ValueError):
            pass

    def flush(self):
        try:
            self._stdout_bak.flush()
        except (BrokenPipeError, ValueError):
            pass

    def isatty(self) -> bool:
        """Never a terminal to whoever writes here: what is mirrored is folded for a log. A library that asks its
        stream (a server's log formatter choosing its colors) is answered, where the missing method raised."""
        return False

    def _mirror_take_pending(self, exclude: str | None = None) -> str:
        """The withheld frames as mirror-ready lines, cleared; ``exclude`` skips the bar being emitted."""
        if not self._mirror_pending:
            return ""
        lines = [line for key, line in self._mirror_pending.items() if key != exclude]
        self._mirror_pending.clear()
        return "".join(f"{line}\n" for line in lines)

    def _mirror_emit_pending(self) -> None:
        held = self._mirror_take_pending()
        if held:
            self._mirror_write(held)

    def fileno(self):
        if sys.__stdout__ is None:
            raise RuntimeError("sys.__stdout__ is None, cannot get fileno")
        return sys.__stdout__.fileno()


class Log(MinimalLog):
    """Mirror console output to a rank-specific log file."""

    file: TextIO

    def __init__(self, name: str, rank: int) -> None:
        super().__init__(rank)
        directories = {
            "PREDICTION": predictions_directory,
            "EVALUATION": evaluations_directory,
            "TRANSFORM": transforms_directory,
        }
        path = directories.get(konfai_state(), statistics_directory)()
        # ``name`` is train_name from the config; it must stay inside the run's output directory.
        self.log_path = path / name
        if not self.log_path.resolve().is_relative_to(path.resolve()):
            raise ConfigError(
                f"train_name '{name}' resolves outside the output directory.",
                "Use a plain run name, without an absolute path or '..' segments.",
            )
        self.log_path.mkdir(parents=True, exist_ok=True)
        file_path = self.log_path / f"log_{rank}.txt"
        # Opened for append, which follows a link: the file itself must stay inside the output directory too.
        if not file_path.resolve().is_relative_to(path.resolve()):
            raise ConfigError(
                f"'{file_path}' links outside the output directory.",
                "Remove the link: the run writes its log in its own directory.",
            )
        # A rank run inline under the launcher's Log on the same file: the outer one already writes it.
        self.outer = sys.stdout if isinstance(sys.stdout, Log) and Path(sys.stdout.file.name) == file_path else None
        if self.outer is not None:
            return
        # Append, never truncate: this file is opened before the overwrite prompt runs.
        self.file = open(file_path, "a", buffering=1, encoding="utf-8")
        self._last_logged: str | None = None
        # Re-runs append to one file: each opens with a line saying which run follows.
        self.file.write(
            f"[KonfAI] ==== {konfai_state()} '{name}' rank {rank} | {datetime.now():%Y-%m-%d %H:%M:%S}"
            f" | konfai {__version__} ====\n"
        )

    def __enter__(self):
        if self.outer is not None:
            return self.outer
        super().__enter__()
        self.file.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.outer is not None:
            return
        if exc_val is not None:
            # The run ends on it: the file says why, as the console does. A designed refusal is its message.
            if isinstance(exc_val, KonfAIError):
                self.file.write(f"{str(exc_val).strip()}\n")
            elif not isinstance(exc_val, KeyboardInterrupt):
                self.file.write("".join(traceback.format_exception(exc_type, exc_val, exc_tb)))
        super().__exit__(exc_type, exc_val, exc_tb)
        self.file.__exit__(exc_type, exc_val, exc_tb)

    def write(self, msg: str):
        super().write(msg)
        # Only consecutive repeats fold (a progress bar arrives as several write() calls per frame).
        if self._buffered_line and self._buffered_line != self._last_logged:
            self._last_logged = self._buffered_line
            self.file.write(self._buffered_line + "\n")
            self.file.flush()

    def flush(self):
        super().flush()
        self.file.flush()


def record(message: str) -> Path | None:
    """Keep ``message`` in the run's log without printing it, and answer where it went. Answers None
    when no ``Log`` is installed."""
    sink = sys.stdout
    if not isinstance(sink, Log):
        return None
    sink.file.write(message if message.endswith("\n") else message + "\n")
    sink.file.flush()
    return Path(sink.file.name)


def _network_address(family: socket.AddressFamily = socket.AF_INET) -> str:
    """This host's address on its default route: where a browser on another machine reaches a wildcard bind."""
    probe_target, loopback = (
        (("10.255.255.255", 1), "127.0.0.1") if family == socket.AF_INET else (("2001:db8::1", 1), "::1")
    )
    try:
        with socket.socket(family, socket.SOCK_DGRAM) as probe:
            probe.connect(probe_target)
            return probe.getsockname()[0]
    except OSError:
        return loopback


class TensorBoard:
    """Lifecycle helper that optionally starts a TensorBoard side process."""

    def __init__(self, name: str) -> None:
        self.process: subprocess.Popen | None = None
        self.name = name

    def __enter__(self):
        if "KONFAI_TENSORBOARD_PORT" in os.environ:
            tensorboard_exe = shutil.which("tensorboard")
            if tensorboard_exe is None:
                raise ConfigError("KONFAI_TENSORBOARD_PORT is set, and no 'tensorboard' executable is on PATH.")

            logdir = predictions_directory() if konfai_state() == "PREDICTION" else statistics_directory() / self.name

            port = os.environ["KONFAI_TENSORBOARD_PORT"]
            if not port.isdigit():
                raise ConfigError(f"KONFAI_TENSORBOARD_PORT={port!r} is not a port number.")

            # TensorBoard has no authentication: the network is opened only on an explicit address.
            host = os.environ.get("KONFAI_TENSORBOARD_HOST") or "127.0.0.1"
            command = [tensorboard_exe, "--logdir", str(logdir), "--port", port, "--host", host]
            self.process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # nosec B603
            if host == "0.0.0.0":  # nosec B104 - reads the address asked for, binds nothing
                host = _network_address()
            elif host == "::":
                host = f"[{_network_address(socket.AF_INET6)}]"
            elif ":" in host:
                host = f"[{host}]"
            print(f"[KonfAI] Tensorboard : http://{host}:{port}/")
        return self

    def __exit__(self, exc_type, value, traceback):
        if self.process is not None:
            self.process.terminate()
            self.process.wait()
