# Copyright (c) 2026 Valentin Boussot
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

"""A session's protocol (``konfai-apps infer <app> --session -o OUT``): one app kept loaded, told what to predict by
events, one JSON a line on its standard input, answering with events, each a line of its standard output after
``konfai-session:``. Every event it takes and every prediction it makes go to its journal, ``OUT/konfai-session.jsonl``:
what the client asked and what it got, in order. ``session.schema.json`` is the protocol's schema.

An event is ``{"id": <UUIDv7>, "type", "kind", "source": [<who>, <RFC 3339 time>], "path", "data"}``:

- ``Session`` (``/session``): written by the session when it starts, with the app as it runs and the versions. Sent by
  the client, it starts the session again: a reset, nothing of the earlier one kept; ``{"incremental": true}``, the
  client applies boxes (below).
- ``Image`` add or remove (``/images/<id>``): ``{"uri": <file>}``. The session adds its identity: the hash of its
  values when it holds them, else its file's signature, a partial check. Removed, its objects go with it.
- ``Object`` add, update or remove (``/images/<id>/objects/<id>``): ``{"inputs": [...]}``, every input of the object in
  the app's order, each ``{"image": <id>}``, ``{"points": [[x, y, z], ...], "kinds": [...]}`` (physical points in mm,
  LPS, ITK's order; each positive, negative or box) or ``{"file": <path>}``. Add and update ask for a prediction, of a
  case of the object's own: what the app keeps of it goes when it is removed. The journal holds the inputs as the session took them: a .fcsv of prompts in clear, another file copied by its hash.
- ``Prediction`` (``.../predictions/<id>``), written by the session: ``cause``, the id of the Object event it answers;
  each output's path and hash; the hashes of the records KonfAI wrote of the run (``Prediction.yml``,
  ``Weights.json``, ``Plan.json``, kept in ``OUT/records``); its seconds. Or the error: a run that fails ends the
  session, and every event but a ``Session`` is refused until one comes.

An incremental session keeps each object's outputs from one prediction to the next and says them as the boxes where
they moved (an app on a server: its session there does, and its events come back with their files), on a revision of
the session it counts from 0. An Object add or update is answered with a ``PredictionStarted`` (its ``cause``,
``base``: the revision it starts from), the events of its outputs, then its ``Prediction``: ``status`` completed
(``base``, ``revision``, each output's hash, :func:`tiled_hash`) or failed (its ``error``; the session goes on from its
revision). An output's events, at ``<object>/outputs/<group>``, each with its ``cause``, ``base``, ``revision`` and
``sequence`` in its revision:

- ``OutputDescription`` add: the output made anew, its ``size`` (x, y, z), ``channels``, ``dtype`` (NumPy's), its
  ``origin``, ``spacing`` and ``direction``; its values follow as the update of its whole grid.
- ``OutputUpdate`` update: ``box``, ``[start, stop)`` pixels of each axis (x, y, z) of the output's grid, in place of
  what it held there; its values in ``path``, a MetaImage on the box's grid; their ``hash`` (:func:`content_hash`).
- ``OutputRemoved`` remove: the output is gone (its object removed, or its image, or a revert).

A ``Resync`` (``/session``, ``{"since": <revision>}``), from a client that missed events, is answered with every box
that changed since, one by output (the whole output where the session's history does not go back so far, an
OutputRemoved for an output gone), then the Resync with the ``revision`` now and every output's hash: any other is
gone. A ``Revert`` (``/session``, ``{"to": <revision>}``) writes the outputs back as they were then, a revision of its
own, no further back than an image's removal; an object is there after it while it has an output.

An event refused (malformed, a file missing, an object unknown) changes nothing and is answered ``{"refused": <id>,
"reason"}``. An event sent again (its id and data the same) in the same session is answered with what it got the
first time, every event of it, not run again; its id with other data is refused.

A batch ``konfai-apps infer`` writes the same journal (:func:`journal_run`): each case an Object of its inputs and the
Prediction of its outputs. ``konfai-apps replay`` sends a journal again (:func:`replay`).
"""

import hashlib
import itertools
import json
import os
import shutil
import sys
import tempfile
import time
import uuid
from collections import deque
from collections.abc import Collection, Mapping, MutableSequence
from contextlib import ExitStack, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO, cast

import numpy as np
from konfai import RemoteServer
from konfai.utils.dataset import memory_file

from .options import installed_version

PREFIX = "konfai-session:"
#: The protocol's version, said by every Session event
SCHEMA = 1
JOURNAL = "konfai-session.jsonl"
IMAGE_SUFFIXES = (".mha", ".mhd", ".nii", ".nii.gz", ".nrrd")
POINT_KINDS = ("positive", "negative", "box")
#: Each type's kinds, and the path it takes (``None`` an id)
EVENTS: dict[str, tuple[tuple[str, ...], list[str | None]]] = {
    "Session": (("add",), ["session"]),
    "Image": (("add", "remove"), ["images", None]),
    "Object": (("add", "update", "remove"), ["images", None, "objects", None]),
    "Resync": (("add",), ["session"]),
    "Revert": (("add",), ["session"]),
}
#: The events an incremental session says of its outputs, which a client applies to its copy of them (:func:`apply`): a
#: response whose files did not come says none of them, a description alone would make an output anew, of zeros.
OUTPUT_EVENTS = ("OutputDescription", "OutputUpdate", "OutputRemoved")
#: The side, in pixels, of the tiles an incremental session hashes an output by (:func:`tiled_hash`)
TILE = 64
SESSION_PREDICT_SECONDS = 3600.0  # a server's deadline for one prediction, the first building and loading the model
#: The apps being run as another's needs, by the sessions that run them: a need met twice is a cycle.
NEEDS_CHAIN = "KONFAI_APPS_NEEDING"


def uuid7() -> str:
    """A UUIDv7 (RFC 9562): the time in milliseconds, then random bits."""
    value = (time.time_ns() // 1_000_000) << 80 | int.from_bytes(os.urandom(10), "big")
    value = value & ~(0xF << 76) | 0x7 << 76  # the version
    return str(uuid.UUID(int=value & ~(0x3 << 62) | 0x2 << 62))  # the variant


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def content_hash(values: np.ndarray, attributes: Mapping[str, Any]) -> str:
    """BLAKE2b-256 of data as KonfAI holds it, computed the same way in Python and in Rust: ``konfai-data/1``; the NumPy
    type (``dtype.str``); the shape, each extent a little-endian u64; the origin, spacing and direction, little-endian
    f64; then the values in C order, little-endian, channel first. A file written again, compressed or with another
    header, keeps it."""
    digest, values, little = _hashed_header(b"konfai-data/1", values, attributes)
    digest.update(memoryview(np.ascontiguousarray(values, dtype=little)).cast("B"))
    return digest.hexdigest()


def tiled_hash(values: np.ndarray, attributes: Mapping[str, Any], digests: Mapping[tuple, bytes] | None = None) -> str:
    """BLAKE2b-256 of an output as an incremental session says it: ``konfai-tiles/1``; its type, shape, origin, spacing
    and direction as :func:`content_hash` takes them; the tiles' side (:data:`TILE`), a little-endian u64; then each
    tile's BLAKE2b-256 (:func:`tile_digests`, or ``digests``) in the C order of the tile grid. An update computes again
    the tiles it reaches, not the output."""
    digest, values, _ = _hashed_header(b"konfai-tiles/1", values, attributes)
    digest.update(np.asarray([TILE], "<u8").tobytes())
    digests = tile_digests(values) if digests is None else digests
    for index in itertools.product(*(range(-(-extent // TILE)) for extent in values.shape[1:])):
        digest.update(digests[index])
    return digest.hexdigest()


def tile_digests(
    values: np.ndarray, digests: dict[tuple, bytes] | None = None, boxes: list[tuple[slice, ...]] | None = None
) -> dict[tuple, bytes]:
    """Each tile's BLAKE2b-256 (its values in C order, little-endian, channel first), by its index on the grid of
    :data:`TILE`-pixel tiles of ``values``' spatial axes: every tile, or those ``boxes`` reach, in ``digests``."""
    little = values.dtype.newbyteorder("<") if values.dtype.byteorder == ">" else values.dtype
    if digests is None or boxes is None:
        digests, boxes = {}, [tuple(slice(0, extent) for extent in values.shape[1:])]
    reached = {
        index
        for box in boxes
        for index in itertools.product(*(range(side.start // TILE, -(-side.stop // TILE)) for side in box))
    }
    for index in reached:
        tile = values[(slice(None), *(slice(at * TILE, (at + 1) * TILE) for at in index))]
        digests[index] = hashlib.blake2b(np.ascontiguousarray(tile, dtype=little).tobytes(), digest_size=32).digest()
    return digests


def _hashed_header(prefix: bytes, values: np.ndarray, attributes: Mapping[str, Any]) -> tuple[Any, np.ndarray, Any]:
    """A digest begun with ``prefix``, the values' type and shape and the attributes' geometry; the values, their
    little-endian type."""
    from konfai.utils.dataset import Attribute

    attributes = Attribute(dict(attributes))
    values = np.asarray(values)
    little = values.dtype.newbyteorder("<") if values.dtype.byteorder == ">" else values.dtype
    digest = hashlib.blake2b(prefix, digest_size=32)
    digest.update(little.str.encode())
    digest.update(np.asarray(values.shape, "<u8").tobytes())
    for key in ("Origin", "Spacing", "Direction"):
        digest.update(np.asarray(attributes.get_np_array(key) if key in attributes else [], "<f8").tobytes())
    return digest, values, little


def file_signature(path: str | Path) -> tuple[str, int, int] | None:
    """What names a file's values while it does not change: its path, size and time; None for a detached header (.mhd,
    .hdr) or a folder (a DICOM series, an OME-Zarr store), whose pixels are in files of their own that it does not
    follow."""
    if str(path).lower().endswith((".mhd", ".hdr")) or Path(path).is_dir():
        return None
    stat = Path(path).stat()
    return (str(path), stat.st_size, stat.st_mtime_ns)


def given(key: str, value: Any) -> bool:
    """Whether a run's option ``key`` was given: set, and not as :meth:`KonfAIApp.infer` runs without it (an explicit
    ``--batch-size 0`` is)."""
    import inspect

    from .app import KonfAIApp

    default = inspect.signature(KonfAIApp.infer).parameters.get(key)
    return value is not None and value is not False and value != [] and (default is None or value != default.default)


def opened(record: dict, options: dict[str, Any], gpu: list[int]) -> dict:
    """What a Session event says of the app as it runs: its record (its revision, preset and ``--set``), the options
    it runs with, the versions of KonfAI and konfai-apps, its device."""
    import konfai

    device = "cpu"
    if gpu:
        import torch

        # The run's GPU is CUDA's current one: ``gpu`` holds the ids --gpu takes, not CUDA's ordinals in its mask.
        device = torch.cuda.get_device_name() if torch.cuda.is_available() else f"cuda:{gpu[0]}"
    return {
        "app": record,
        "options": {k: v for k, v in options.items() if k != "config_overrides" and given(k, v)},
        "versions": {"konfai": konfai.__version__, "konfai_apps": installed_version("konfai-apps", "unknown")},
        "device": device,
    }


def kept_records(output: Path, records: list[Path]) -> dict[str, str]:
    """The records KonfAI wrote of a run, kept in ``output/records/`` by the hash of their bytes: one file while it does
    not change. Returns each one's hash, by its name."""
    return {record.name: _kept_copy(record, output / "records").stem for record in records}


def record_file(name: str, digest: str) -> str:
    """Where :func:`kept_records` keeps a run's record ``name`` of hash ``digest``, under the session's output."""
    return f"records/{digest}{Path(name).suffix.lower()}"


def _kept_copy(path: Path, folder: Path) -> Path:
    """``path`` copied into ``folder`` once, named by the hash of its bytes: the copy."""
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, lambda: hashlib.blake2b(digest_size=32)).hexdigest()
    target = folder / f"{digest}{path.suffix.lower()}"
    if not target.exists():
        folder.mkdir(exist_ok=True)
        shutil.copyfile(path, target)
    return target


def _prompts(path: Path) -> dict | None:
    """A .fcsv's points in clear when they are prompts, each labeled a kind of point; None for landmarks."""
    from konfai.utils.dataset.landmarks import read_landmarks

    points, labels = read_landmarks(path)
    return Events._points(points, labels) if all(label in POINT_KINDS for label in labels) else None


def _signature(path: Path) -> dict:
    """An image's identity when the session does not hold its values: its file's size and time, a partial check."""
    stat = path.stat()
    return {"signature": [stat.st_size, stat.st_mtime_ns]}


def _taken_out(store: Any, cases: Collection[str]) -> list:
    """The writes that take every output and state of ``cases`` out of a session's store."""
    return [(group, case, None, None, None) for group, case in store.entries() if case in cases]


def say(message: dict) -> None:
    """One message of the protocol on the standard output."""
    print(PREFIX, json.dumps(message, separators=(",", ":")), flush=True)


def ask(stdin: TextIO, stdout: Any, sent: dict, log: MutableSequence[str], every: bool = False) -> Any:
    """Send ``sent`` to a session and read its answer, the other lines kept in ``log``: its refusal, the Prediction it
    caused (an Object add or update), or the event as the session took it. With ``every``, the list of every message
    it said of ``sent``, the answer last: an Object as taken, an incremental session's events of its outputs."""
    with suppress(OSError):  # the pipe of a session that stopped: what it last said, read below, tells why
        stdin.write(json.dumps(sent) + "\n")
        stdin.flush()
    predicting = sent.get("type") == "Object" and sent.get("kind") != "remove"  # a malformed one: refused
    said = []
    for line in stdout:
        if not line.startswith(PREFIX):
            log.append(line.rstrip("\n"))
            continue
        answer = json.loads(line[len(PREFIX) :])
        if "refused" in answer:
            done = answer["refused"] == sent.get("id")
        elif predicting:
            done = answer.get("type") == "Prediction" and answer["data"]["cause"] == sent.get("id")
        else:
            done = answer.get("id") == sent.get("id")
        if done or sent.get("id") in (answer.get("id"), answer.get("data", {}).get("cause")):
            said.append(answer)
        if done:
            return said if every else answer
    raise RuntimeError("the session stopped: " + " | ".join(log))


def session_process(app: str, output: Path | str, options: list[str], cwd: Path, **popen: Any) -> Any:
    """``konfai-apps infer <app> --session -o <output> <options>`` in a process of its own, run in ``cwd``: its events
    on its standard input, what it says on its standard output (:func:`ask`, :func:`started`)."""
    import subprocess  # nosec B404

    return subprocess.Popen(  # nosec B603
        [sys.executable, "-m", "konfai_apps", "infer", app, "--session", "-o", str(output), *options],
        cwd=cwd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        **popen,
    )


def started(stdout: Any, log: MutableSequence[str]) -> dict | None:
    """The Session event a session (``konfai-apps infer --session``) says once it is up, the lines before it kept in
    ``log``; None if it stopped first."""
    for line in stdout or ():
        if line.startswith(PREFIX):
            return json.loads(line[len(PREFIX) :])
        log.append(line.rstrip("\n"))
    return None


def event(type_: str, kind: str, path: str, data: dict, source: str = "konfai-apps") -> dict:
    """A new event of ``type_`` (Session, Image, Object, Prediction) and ``kind`` (add, update, remove) at ``path``."""
    return {"id": uuid7(), "type": type_, "kind": kind, "source": [source, now()], "path": path, "data": data}


class Refused(ValueError):
    """An event the session does not take: it changes nothing."""


class Journal:
    """The session's journal: each event appended and flushed (it outlives a killed process); a prediction and the end
    synced to disk too (they outlive a power cut). A session's says each on the standard output as well."""

    def __init__(self, folder: Path, said: bool = True) -> None:
        self.said = said
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / JOURNAL
        if path.is_file():  # a last line a killed process left cut short goes, before anything is appended
            held = path.read_bytes()
            if held and not held.endswith(b"\n"):
                with open(path, "r+b") as torn:
                    torn.truncate(held.rfind(b"\n") + 1)
        self.file = open(path, "a", encoding="utf-8")  # held for the session

    def write(self, entry: dict, durable: bool = False) -> dict:
        self.file.write(json.dumps(entry, separators=(",", ":")) + "\n")
        self.file.flush()
        if durable:
            os.fsync(self.file.fileno())
        if self.said:
            say(entry)
        return entry

    def close(self) -> None:
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()


class Events:
    """The protocol over a runner (the app in this process, or a server's session): what it takes, refuses, journals,
    and asks the runner to predict. A request's relative paths are the caller's."""

    def __init__(self, runner: Any, output: Path) -> None:
        self.runner, self.caller = runner, os.getcwd()
        self.output = Path(self.caller, output)
        self.journal = Journal(self.output)
        self.seen: dict[str, tuple[str, list[dict]]] = {}  # each event's id: its digest, what it was answered
        self.answers: list[dict] = []  # what the event being taken is answered, in order
        self.images: dict[str, Path] = {}
        self.objects: set[tuple[str, str]] = set()  # each object, by its image and its id
        self.ended = False
        self.incremental = False
        self.cases: dict[str, str] = {}  # an incremental session's case of each object, by the object's path
        self.tiles: dict[tuple[str, str], dict] = {}  # each output's tile digests, by its group and case
        self.floor = 0  # the revision a Revert goes back to at most: the last image's removal
        self.relay = False  # an incremental session whose app runs on a server: its events run there
        self.outputs: dict[str, set[str]] = {}  # a relayed session's outputs said, by their object's path

    def start(self, sent: dict | None = None) -> dict:
        """The session (again): its Session event, the client's when it sent one, completed by the runner's. A client
        that applies boxes says so (``"incremental": true``)."""
        self.images.clear()
        self.objects.clear()
        self.cases.clear()
        self.tiles.clear()
        self.outputs.clear()
        self.floor = 0
        self.ended = False
        sent = sent or event("Session", "add", "/session", {})
        self.incremental = self.runner.incremental = self._incremental(sent)
        opened = self.runner.open()
        self.relay = self.incremental and not hasattr(self.runner, "update")
        data = {**sent.get("data", {}), "schema": SCHEMA, **opened}
        return self.journal.write({**sent, "data": data}, True)

    def _write(self, entry: dict, durable: bool = False) -> dict:
        """Journal and say ``entry``, as part of the answer to the event being taken."""
        self.answers.append(entry)
        return self.journal.write(entry, durable)

    def handle(self, line: str) -> None:
        """Take one event: its answer (the event as taken; the Prediction it caused, after the events of its outputs;
        or its refusal) said, and kept as the answer to the same event sent again."""
        sent: Any = None
        digest = None
        self.answers = []
        try:
            sent = json.loads(line)
            digest = self._check(sent)
            if sent["id"] in self.seen:
                known, answers = self.seen[sent["id"]]
                if known != digest:
                    digest = None  # not its first answer to keep
                    raise Refused(f"event {sent['id']} was sent before with other data")
                for answer in answers:
                    say(answer)
                return
            if self.ended and sent["type"] != "Session":
                raise Refused("the session ended after a failed prediction: send a Session to start it again")
            getattr(self, f"_{sent['type'].lower()}")(sent)
        except (Refused, json.JSONDecodeError) as error:
            self.answers.append({"refused": sent.get("id") if isinstance(sent, dict) else None, "reason": str(error)})
            say(self.answers[-1])
        except Exception as error:  # a fault of the session's: refused, said why; the session goes on
            self.answers.append({"refused": sent.get("id"), "reason": f"{type(error).__name__}: {error}"})
            say(self.answers[-1])
        if digest is not None:
            self.seen[sent["id"]] = (digest, self.answers)

    def _check(self, sent: Any) -> str:
        if not isinstance(sent, dict) or not isinstance(sent.get("id"), str):
            raise Refused("an event is a JSON object with an id")
        try:
            made = uuid.UUID(sent["id"])
        except ValueError:
            made = None
        if made is None or made.version != 7 or made.variant != uuid.RFC_4122:
            raise Refused(f"an event's id is a UUIDv7, not {sent['id']!r}")
        kinds, shape = EVENTS.get(str(sent.get("type")), ((), []))
        if sent.get("kind") not in kinds:
            raise Refused(f"'{sent.get('type')} {sent.get('kind')}' is no event of this protocol")
        path = sent.get("path")
        parts = path[1:].split("/") if isinstance(path, str) and path.startswith("/") else []
        if len(parts) != len(shape) or not all(parts) or any(s and p != s for p, s in zip(parts, shape, strict=True)):
            raise Refused(f"a {sent['type']} event is at /" + "/".join(s or "<id>" for s in shape))
        if not isinstance(sent.setdefault("data", {}), dict):
            raise Refused("an event's data is a JSON object")
        canonical = json.dumps([sent["type"], sent["kind"], sent["path"], sent["data"]], sort_keys=True)
        return hashlib.blake2b(canonical.encode(), digest_size=16).hexdigest()

    def _session(self, sent: dict) -> None:
        self._incremental(sent)  # refused before anything goes
        self.seen.clear()  # an earlier session's answers are not this one's
        self.answers.append(self.start(sent))

    @staticmethod
    def _incremental(sent: dict) -> bool:
        """Whether a Session's client applies boxes (``"incremental": true``)."""
        incremental = sent.get("data", {}).get("incremental", False)
        if not isinstance(incremental, bool):
            raise Refused("a Session's incremental is true or false")
        return incremental

    def _image(self, sent: dict) -> dict:
        image = sent["path"].split("/")[2]
        if sent["kind"] == "remove":
            if image not in self.images:
                raise Refused(f"there is no image {image}")
            if self.relay:
                sent = self._relayed(sent)
            elif self.incremental:  # its objects' outputs go, in one revision
                sent = self._removed(sent, [case for path, case in self.cases.items() if path.split("/")[2] == image])
                self.floor = self._revision()
            self.runner.drop(f"/images/{image}")  # a server's first: an image it still holds stays here too
            del self.images[image]
            self.objects = {(held, name) for held, name in self.objects if held != image}
            return self._write(sent)
        if image in self.images:
            raise Refused(f"image {image} is there already: remove it first")
        uri = sent["data"].get("uri")
        if not isinstance(uri, str) or not Path(self.caller, uri).exists():
            raise Refused(f"an Image names an existing file: uri, not {uri!r}")
        path = Path(self.caller, uri)
        try:
            identity = self.runner.image(image, path)
        except Exception as error:  # a file the app cannot read is refused, the session goes on
            raise Refused(f"{uri}: {' '.join(str(error).split())}") from error
        self.images[image] = path
        return self._write({**sent, "data": {**sent["data"], "uri": str(path), "identity": identity}})

    def _object(self, sent: dict) -> dict:
        _, image, _, name = sent["path"].strip("/").split("/")
        if image not in self.images:
            raise Refused(f"there is no image {image}")
        there = (image, name) in self.objects
        if sent["kind"] == "remove":
            if not there:
                raise Refused(f"there is no object {name}")
            if self.relay:
                sent = self._relayed(sent)
            elif self.incremental and sent["path"] in self.cases:  # its outputs go
                sent = self._removed(sent, [self.cases[sent["path"]]])
            self.runner.drop(sent["path"])  # a dense session's outputs and states of it go
            self.objects.discard((image, name))
            return self._write(sent)
        if (sent["kind"] == "add") == there:
            raise Refused(f"object {name} " + ("is there already" if there else "is not there: add it"))
        inputs = sent["data"].get("inputs")
        if not isinstance(inputs, list) or not inputs:
            raise Refused("an Object lists its inputs")
        taken = [self._input(item) for item in inputs]
        self.journal.write({**sent, "data": {**sent["data"], "inputs": taken}})  # said, but no answer to send again
        if self.relay:  # there once the server's session took it
            answer = self._relayed({**sent, "data": {**sent["data"], "inputs": taken}})
            self.objects.add((image, name))
            return self._write(answer, durable=True)
        self.objects.add((image, name))
        prediction = event("Prediction", "add", f"{sent['path']}/predictions/{uuid7()}", {"cause": sent["id"]})
        folder = self.output / prediction["path"].rsplit("/", 1)[1]
        start = time.perf_counter()
        if self.incremental:
            self._predict(sent, prediction, taken, folder)
        else:
            try:
                outputs, records = self.runner.predict(taken, folder, sent["path"])
                prediction["data"] |= {"outputs": outputs, "records": kept_records(self.output, records)}
            except Exception as error:  # a run that fails ends the session, whatever failed in it
                self.ended = True
                self.runner.reset()
                prediction["data"]["error"] = " ".join(str(error).split()) or type(error).__name__
        prediction["data"]["seconds"] = round(time.perf_counter() - start, 3)
        prediction["source"] = ["konfai-apps", now()]
        return self._write(prediction, durable=True)

    # ---------------------------------------------------------------------------------- an incremental session
    # Its outputs last in the runner's store from one prediction to the next, each object's under a case of its own.
    # A revision (a prediction, a removal, a revert) is said as the writes it made: an OutputDescription and the update
    # of its whole grid for an output written whole, an OutputUpdate for each box, an OutputRemoved; each update's
    # values in a MetaImage on its box's grid, under the folder of what caused it. Then its last event: the Prediction,
    # or the event it answers, with the revision before (``base``) and the session's revision now.

    def _predict(self, sent: dict, prediction: dict, taken: list[dict], folder: Path) -> None:
        case = self.cases.setdefault(sent["path"], f"O{len(self.cases):04d}")
        base = self._revision()
        self._write(event("PredictionStarted", "add", prediction["path"], {"cause": sent["id"], "base": base}))
        try:
            writes = self.runner.update(taken, case)
            revision = self._revision()
            self._deliver(writes, sent["id"], base, revision, folder)
            groups = [group for group, held in self._held(self.runner.store) if held == case]
            prediction["data"] |= {
                "status": "completed",
                "base": base,
                "revision": revision,
                "outputs": {group: {"hash": self._hash(group, case)} for group in groups},
                "records": kept_records(self.output, self.runner.records),
            }
        except Exception as error:  # the run is dropped, the session goes on from its revision
            error_text = " ".join(str(error).split()) or type(error).__name__
            prediction["data"] |= {"status": "failed", "base": base, "revision": self._revision(), "error": error_text}

    def _resync(self, sent: dict) -> None:
        """What changed since the revision the client holds (``since``): each output's boxes, as one box from the
        revision now; the whole grid of every output where the history does not go back so far. Its answer names every
        output and its hash, for the client to drop any other."""
        if self.relay:
            self._write(self._relayed(sent))
            return
        store, since = self._store(sent), sent["data"].get("since")
        if not isinstance(since, int) or isinstance(since, bool) or since < 0:
            raise Refused("a Resync gives the revision its client holds: since, an integer from 0")
        changes = store.since(since)
        entries = dict.fromkeys(self._held(store))
        touched: dict[tuple[str, str], list | None] = dict(entries) if changes is None else {}
        for group, case, box in changes or ():
            boxes = touched.setdefault((group, case), [])
            touched[(group, case)] = None if box is None or boxes is None else [*boxes, box]
        writes: list[tuple] = []
        for (group, case), boxes in touched.items():
            if (group, case) not in entries:
                writes.append((group, case, None, None, None))
                continue
            values, attributes = store.take(group, case)
            box = None if boxes is None else memory_file.bounding(boxes)  # the one box holding them
            writes.append((group, case, box, values if box is None else values[(slice(None), *box)], attributes))
        revision = self._revision()
        self._deliver(writes, sent["id"], since, revision, self.output / sent["id"], computed=False)
        paths = self._paths()
        outputs = {f"{paths[case]}/outputs/{group}": self._hash(group, case) for group, case in entries}
        self._write({**sent, "data": {**sent["data"], "revision": revision, "outputs": outputs}})

    def _revert(self, sent: dict) -> None:
        """The session's outputs back as they were at revision ``to``: a revision of its own, made of the history's
        writes, without a run, no further back than the last image's removal. An object is there after it while it has
        an output."""
        from konfai.utils.errors import DatasetManagerError

        if self.relay:
            self._write(self._relayed(sent))
            return
        store, to = self._store(sent), sent["data"].get("to")
        if not isinstance(to, int) or isinstance(to, bool):
            raise Refused("a Revert gives a revision of the session to go back to: to, an integer")
        if to < self.floor:
            raise Refused(f"revision {to} is before an image's removal: a Revert goes back to {self.floor} at most")
        base = store.revision
        try:
            writes = store.revert(to)
        except DatasetManagerError as error:
            raise Refused(" ".join(str(error).split())) from error
        known = self._paths()
        outputs = {case for _, case in self._held(store)}
        for case in {case for _, case, _, _, _ in writes if case in known}:
            image, name = known[case].split("/")[2::2]
            (self.objects.add if case in outputs else self.objects.discard)((image, name))
        failed = self._said(writes, sent["id"], base, store.revision, self.output / sent["id"])
        self._write({**sent, "data": {**sent["data"], "base": base, "revision": store.revision, **failed}})

    def _relayed(self, sent: dict) -> dict:
        """An event run by the server's session (:meth:`RemoteRunner.relay`): each event it said of it said here, but
        the event as it took it (said here already); its answer returned. An object is there while it has an output:
        a Resync's answer names every output there is."""
        *said, answer = self.runner.relay(sent)
        touched = set()
        for entry in said:
            if entry.get("id") == sent["id"]:
                continue
            self._write(entry)
            held, _, group = entry["path"].rpartition("/outputs/")
            if entry["type"] in ("OutputDescription", "OutputRemoved"):
                kept = self.outputs.setdefault(held, set())
                (kept.add if entry["type"] == "OutputDescription" else kept.discard)(group)
                touched.add(held)
        if answer.get("type") == "Resync":
            touched |= set(self.outputs)
            self.outputs = {}
            for path in answer["data"]["outputs"]:
                held, _, group = path.rpartition("/outputs/")
                self.outputs.setdefault(held, set()).add(group)
                touched.add(held)
        for held in touched:
            image, name = held.split("/")[2::2]
            there = self.outputs.get(held) and image in self.images
            (self.objects.add if there else self.objects.discard)((image, name))
        return answer

    def _removed(self, sent: dict, cases: list[str]) -> dict:
        """The revision that takes every output (and state) of ``cases`` out, said; ``sent`` with its revisions."""
        store = self.runner.store
        base, failed = self._revision(), {}
        if store is not None:  # its states too
            writes = _taken_out(store, cases)
            store.commit(base, writes)
            failed = self._said(writes, sent["id"], base, store.revision, self.output / sent["id"])
        return {**sent, "data": {**sent["data"], "base": base, "revision": self._revision(), **failed}}

    def _said(self, *args: Any) -> dict:
        """:meth:`_deliver` a revision the store committed: a failure to say it (a file not written) is told with the
        revision, ``{"error"}``, not refused; the client resyncs."""
        try:
            self._deliver(*args)
        except Exception as error:
            return {"error": " ".join(str(error).split()) or type(error).__name__}
        return {}

    def _deliver(self, writes: list, cause: str, base: int, revision: int, folder: Path, computed: bool = True) -> None:
        """Say ``writes`` (``(group, case, box, values, attributes)``, a revision's) as events, but a state's or an
        object's whose image is gone, and bring the tiles of each output they ``computed`` up to date."""
        try:
            touched = self._say(writes, cause, base, revision, folder)
        except BaseException:  # the store holds the revision: its outputs' tiles are computed again when asked
            for group, case, *_ in writes:
                self.tiles.pop((group, case), None)
            raise
        for (group, case), boxes in touched.items() if computed else ():
            values = self.runner.store.take(group, case)[0]
            self.tiles[(group, case)] = tile_digests(values, self.tiles.get((group, case)), boxes)

    def _say(self, writes: list, cause: str, base: int, revision: int, folder: Path) -> dict:
        """The events of ``writes``, each numbered in its revision (``sequence``); the boxes of each output they wrote,
        ``None`` where they wrote it whole."""
        import SimpleITK as sitk
        from konfai.data.geometry import Grid
        from konfai.utils.dataset import Attribute, data_to_image

        states = self.runner.states
        paths = self._paths()
        touched: dict[tuple[str, str], list | None] = {}
        order = itertools.count()
        store = self.runner.store
        for group, case, box, values, attributes in writes:
            if group in states or case not in paths:
                continue
            path = f"{paths[case]}/outputs/{group}"
            said = {"cause": cause, "base": base, "revision": revision}
            if values is None:
                self.tiles.pop((group, case), None)
                touched.pop((group, case), None)
                self._write(event("OutputRemoved", "remove", path, {**said, "sequence": next(order)}))
                continue
            if box is None:
                header = Attribute(attributes)
                box = tuple(slice(0, extent) for extent in values.shape[1:])
                touched[(group, case)] = None
                geometry = {
                    key.lower(): header.get_np_array(key).tolist()
                    for key in ("Origin", "Spacing", "Direction")
                    if key in header
                }
                described = {"size": list(values.shape[:0:-1]), "channels": values.shape[0], "dtype": values.dtype.str}
                described |= {**geometry, "fill": None, "sequence": next(order)}
                self._write(event("OutputDescription", "add", path, {**said, **described}))
            else:
                whole, header = store.take(group, case)
                header = Attribute(header)
                boxes = touched.setdefault((group, case), [])
                if boxes is not None:
                    boxes.append(box)
                grid, _ = Grid.from_header(list(whole.shape[1:]), header, f"output '{group}'")
                while "Origin" in header:  # the box's own, not one more of the output's (a reader takes the last)
                    header.pop("Origin")
                header["Origin"] = grid.sub_grid(box).origin_xyz
            said["sequence"] = next(order)
            file = folder / f"{said['sequence']:04d}.mha"
            file.parent.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(data_to_image(values, header), str(file), True)
            update = {
                "box": [[side.start, side.stop] for side in reversed(box)],
                "path": file.relative_to(self.output).as_posix(),
            }
            self._write(event("OutputUpdate", "update", path, {**said, **update, "hash": content_hash(values, header)}))
        return touched

    def _hash(self, group: str, case: str) -> str:
        """The :func:`tiled_hash` of ``group/case`` as the store holds it now."""
        values, attributes = self.runner.store.take(group, case)
        if (group, case) not in self.tiles:
            self.tiles[(group, case)] = tile_digests(values)
        return tiled_hash(values, attributes, self.tiles[(group, case)])

    def _paths(self) -> dict[str, str]:
        """Each object's path, by its case, of the objects on an image the session holds."""
        return {case: path for path, case in self.cases.items() if path.split("/")[2] in self.images}

    def _held(self, store: Any) -> list[tuple[str, str]]:
        """The ``(group, case)`` of each entry of the store that is an output of an object of the session, on an image
        it holds: no state."""
        cases, states = self._paths(), self.runner.states
        return [(group, case) for group, case in store.entries() if case in cases and group not in states]

    def _store(self, sent: dict) -> Any:
        if not self.incremental:
            raise Refused(f"a {sent['type']} is an incremental session's: open the session with incremental: true")
        if self.runner.store is None:
            raise Refused(f"a {sent['type']} before the first image: the session holds no output")
        return self.runner.store

    def _revision(self) -> int:
        store = self.runner.store
        return 0 if store is None else store.revision

    def _input(self, item: Any) -> dict:
        """An input as the journal holds it: an image of the session, points in clear, a file copied by its hash."""
        if isinstance(item, dict) and set(item) == {"image"} and isinstance(item["image"], str):
            if item["image"] not in self.images:
                raise Refused(f"there is no image {item['image']}")
            return {"image": item["image"]}
        if isinstance(item, dict) and set(item) == {"points", "kinds"}:
            return self._points(item["points"], item["kinds"])
        kept = isinstance(item, dict) and set(item) in ({"file"}, {"file", "hash"})  # a file, or one kept before
        if kept and isinstance(item["file"], str) and Path(self.caller, item["file"]).is_file():
            path = Path(self.caller, str(item["file"]))
            try:
                prompts = _prompts(path) if path.name.lower().endswith(".fcsv") else None
                return prompts or self._keep(path)  # prompts in clear; an image, or landmarks, kept
            except Refused:
                raise
            except Exception as error:  # a file that cannot be read is refused
                raise Refused(f"{item['file']}: {' '.join(str(error).split())}") from error
        raise Refused(f"an input is an image of the session, points or an existing file, not {item!r}")

    @staticmethod
    def _points(points: Any, kinds: Any) -> dict:
        try:
            array = np.asarray(points, dtype=float).reshape(-1, 3)
        except (TypeError, ValueError):
            array = None
        if array is None or not isinstance(kinds, (list, tuple)) or len(kinds) != len(array):
            raise Refused("points are [[x, y, z], ...] with a kind each")
        if any(kind not in POINT_KINDS for kind in kinds):
            raise Refused(f"a point's kind is one of {', '.join(POINT_KINDS)}")
        return {"points": array.tolist(), "kinds": list(kinds)}

    def _keep(self, path: Path) -> dict:
        """A file the client gave (a mask edited by hand), kept by the hash of its data, compressed; landmarks by the
        hash of their bytes: the client may write over it, and the journal must still name it."""
        import SimpleITK as sitk
        from konfai.utils.dataset import image_to_data

        if path.name.lower().endswith(".fcsv"):
            kept = _kept_copy(path, self.output / "inputs")
            return {"file": kept.relative_to(self.output).as_posix(), "hash": kept.stem}
        image = sitk.ReadImage(str(path))
        digest = content_hash(*image_to_data(image))
        kept = self.output / "inputs" / f"{digest}.mha"
        if not kept.exists():
            kept.parent.mkdir(exist_ok=True)
            sitk.WriteImage(image, str(kept), True)
        return {"file": kept.relative_to(self.output).as_posix(), "hash": digest}

    def close(self) -> None:
        self.runner.reset()
        self.journal.close()


class LocalRunner:
    """The app in this process, in a prediction session (:meth:`KonfAIApp.session`), opened at the first image."""

    def __init__(self, app: str, gpu: list[int], options: dict[str, Any], output: Path) -> None:
        from .app import KonfAIApp

        self.app, self.gpu, self.options = KonfAIApp(app, False, False), gpu, options
        self.output = output
        self.opened = ExitStack()
        self.session: Any = None
        self.held: dict[str, Any] = {}  # each image of the session: what the app is handed
        self.incremental = False  # set by the Session event, before the app session opens
        # A dense session's case of each object, by its path: its outputs and states its own, as an incremental one's.
        self.cases: dict[str, str] = {}

    def open(self) -> dict:
        self.reset()
        return opened(self.app.app_repository.record(self.options.get("config_overrides")), self.options, self.gpu)

    def _session(self) -> Any:
        if self.session is None:
            session = self.app.session(gpu=self.gpu, incremental=self.incremental, **self.options)
            self.session = self.opened.enter_context(session)
        return self.session

    def image(self, image: str, path: Path) -> dict:
        """Held in memory when the app reads a whole file (its identity, the hash of its values), else handed by its
        path (a store, a .mhd: its identity, a signature of its file, a partial check)."""
        if path.is_file() and path.name.lower().endswith(IMAGE_SUFFIXES) and not path.name.lower().endswith(".mhd"):
            held = self.held[image] = self._session().image(path)
            return {"hash": content_hash(held.data, held.attributes)}
        self.held[image] = path
        return _signature(path)

    def drop(self, path: str) -> None:
        """An image (``/images/<id>``) or an object the session let go, with the outputs and states of its objects."""
        if "/objects/" not in path:
            self.held.pop(path.split("/")[2], None)
        gone = {case for each, case in self.cases.items() if each == path or each.startswith(f"{path}/")}
        if gone and self.store is not None:
            self.store.commit(self.store.revision, _taken_out(self.store, gone))

    def _handed(self, inputs: list[dict]) -> list[Any]:
        """The inputs as the app session takes them."""
        handed = []
        for item in inputs:
            if "image" in item:
                handed.append(self.held[item["image"]])
            elif "points" in item:
                handed.append((np.asarray(item["points"]), item["kinds"]))
            else:
                handed.append(self.output / item["file"])
        return handed

    def update(self, inputs: list[dict], case: str) -> list:
        """An incremental session's prediction of object ``case``: the writes of its revision of :attr:`store`."""
        return self._session().update({case: self._handed(inputs)})

    @property
    def store(self) -> Any:
        """The session's outputs and states, by revision; None before the app session opens."""
        return None if self.session is None else self.session.store

    @property
    def states(self) -> frozenset[str]:
        return frozenset() if self.session is None else self.session.states

    @property
    def records(self) -> list[Path]:
        return [] if self.session is None else self.session.records

    def predict(self, inputs: list[dict], folder: Path, path: str) -> tuple[dict, list[Path]]:
        case = self.cases.setdefault(path, f"O{len(self.cases):04d}")
        written = self._session().write({case: self._handed(inputs)}, folder)[case]
        outputs = {
            group: {
                "path": (file.relative_to(self.output) if file.is_relative_to(self.output) else file).as_posix(),
                "hash": digest,
            }
            for group, (file, digest) in written.items()
        }
        return outputs, self.session.records

    def reset(self) -> None:
        """The session closed: the next image opens another, nothing of this one kept."""
        self.opened.close()
        self.session = None
        self.held.clear()
        self.cases.clear()


class RemoteRunner:
    """A konfai-apps server's session, the events sent on to it: ``POST /apps/<app>/sessions`` opens it, ``POST
    /sessions/<id>/events`` takes each event with the files it names, ``GET /sessions/<id>/files/<path>`` gives what it
    wrote, ``DELETE /sessions/<id>`` closes it. An image is sent once, as a compressed MetaImage. An incremental
    session's events run there and come back with every event they caused (:meth:`relay`)."""

    def __init__(self, server: RemoteServer, app: str, gpu: list[int], output: Path) -> None:
        self.server, self.app, self.gpu, self.output = server, app, gpu, output
        self.incremental = False  # set by the Session event, before the server's session opens
        self.session_id: str | None = None
        self.objects: set[str] = set()  # the objects the server holds, by their path
        self.fetched = tempfile.TemporaryDirectory(prefix="konfai-records-")  # the last run's records, removed at exit

    def _call(self, method: str, path: str, timeout: float, headers: dict[str, str] | None = None, **kwargs: Any):
        import requests

        response = requests.request(
            method,
            f"{self.server.get_url()}{path}",
            headers={**self.server.get_headers(), **(headers or {})},
            verify=self.server.verify,
            timeout=(30, timeout),
            allow_redirects=False,  # the token is not sent elsewhere
            **kwargs,
        )
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise RuntimeError(f"{method} {path}: {response.status_code} {detail}")
        return response

    def _send(self, sent: dict, files: dict[str, Path] | None = None, every: bool = False) -> Any:
        """``sent`` to the server's session, with ``files`` (each by the name the event gives it); its answer, or with
        ``every`` every event the server said of it, the answer last."""
        from .app import _multipart_body

        timeout = SESSION_PREDICT_SECONDS + 120
        data = {"event": json.dumps(sent), **({"every": "true"} if every else {})}
        with ExitStack() as opened:  # read in chunks as the connection takes them, not whole first
            uploads = [("files", (name, opened.enter_context(path.open("rb")))) for name, path in (files or {}).items()]
            body = _multipart_body(uploads, data)
            path = f"/sessions/{self.session_id}/events"
            answer = self._call("POST", path, timeout, data=body, headers={"Content-Type": body.content_type}).json()
        last = answer[-1] if every else answer
        if "refused" in last:
            raise Refused(last["reason"])
        return answer

    def _fetch(self, path: str, target: Path) -> Path:
        """The server's file ``path`` written to ``target``, which lies in this session's folders: a path the server
        names is not trusted."""
        from urllib.parse import quote

        if not any(target.resolve().is_relative_to(Path(root).resolve()) for root in (self.output, self.fetched.name)):
            raise RuntimeError(f"the server names a file outside the session's folders: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self._call("GET", f"/sessions/{self.session_id}/files/{quote(path)}", 600).content)
        return target

    def open(self) -> dict:
        """Another session: in the process of the last one, which has imported all it needs, while the server holds it."""
        from urllib.parse import quote

        self.objects.clear()
        if self.session_id is not None:
            try:
                return self._started()
            except Exception:  # closed there
                self.reset()
        opened = self._call(
            "POST",
            f"/apps/{quote(self.app, safe='/:@')}/sessions",  # an app#preset's preset is no URL fragment
            3600,  # the server resolves the app first: a download
            data={"gpu": ",".join(str(g) for g in self.gpu)},
        ).json()
        self.session_id = opened["session_id"]
        return self._started() if self.incremental else self._ran(opened["session"])

    def _started(self) -> dict:
        """The server's session started again, for a client that says boxes or not."""
        sent = event("Session", "add", "/session", {"incremental": self.incremental})
        return self._ran(self._send(sent, every=True)[-1])

    def _ran(self, session: dict) -> dict:
        return {**session["data"], "server": self.server.get_url()}  # the app as the server runs it

    def image(self, image: str, path: Path) -> dict:
        with tempfile.TemporaryDirectory() as scratch:
            upload = _compressed(path, Path(scratch) / "image.mha")
            sent = event("Image", "add", f"/images/{image}", {"uri": upload.name})
            return self._send(sent, {upload.name: upload})["data"]["identity"]  # the server's: the hash of its values

    def drop(self, path: str) -> None:
        """An image or an object the session let go: the server's too, an object once it predicted there. An
        incremental session's removal ran there already (:meth:`relay`)."""
        image = "/objects/" not in path
        if not self.incremental and (image or path in self.objects):
            self._send(event("Image" if image else "Object", "remove", path, {}))
        self.objects = {held for held in self.objects if held != path and not held.startswith(f"{path}/")}

    def _given(self, inputs: list[dict]) -> tuple[dict[str, Path], list[dict]]:
        """The files of an Object's inputs, by their names, and its inputs as the server takes them: each file by it."""
        files = {Path(item["file"]).name: self.output / item["file"] for item in inputs if "file" in item}
        return files, [{"file": Path(item["file"]).name} if "file" in item else item for item in inputs]

    def relay(self, sent: dict) -> list[dict]:
        """An incremental session's event run by the server's session: every event it said of it, the answer last;
        each update's file and a Prediction's records fetched to their paths in the journal, under :attr:`output`. A
        file not fetched is told in the answer, ``{"error"}`` (a Prediction failed), and no output event is said, for
        the client to resync: the server's session took the event."""
        files, given = self._given(sent["data"].get("inputs", []))
        said = self._send({**sent, "data": {**sent["data"], "inputs": given}} if given else sent, files, every=True)
        try:
            for entry in said:
                if entry.get("type") == "OutputUpdate":
                    self._fetch(entry["data"]["path"], self.output / entry["data"]["path"])
                for name, digest in entry["data"].get("records", {}).items():  # a Prediction's
                    kept = record_file(name, digest)
                    if not (self.output / kept).exists():
                        self._fetch(kept, self.output / kept)
        except Exception as error:
            answer = said[-1]
            failed = {"status": "failed"} if answer["type"] == "Prediction" else {}
            error_text = " ".join(str(error).split()) or type(error).__name__
            said = [entry for entry in said[:-1] if entry.get("type") not in OUTPUT_EVENTS]
            said.append({**answer, "data": {**answer["data"], **failed, "error": error_text}})
        return said

    def predict(self, inputs: list[dict], folder: Path, path: str) -> tuple[dict, list[Path]]:
        files, given = self._given(inputs)
        answer = self._send(
            event("Object", "update" if path in self.objects else "add", path, {"inputs": given}), files
        )
        self.objects.add(path)
        if "error" in answer["data"]:
            raise RuntimeError(answer["data"]["error"])
        outputs = {}
        for group, written in answer["data"]["outputs"].items():
            target = self._fetch(written["path"], folder / Path(*Path(written["path"]).parts[1:]))
            outputs[group] = {"path": target.relative_to(self.output).as_posix(), "hash": written["hash"]}
        records = [
            self._fetch(record_file(name, digest), Path(self.fetched.name, name))
            for name, digest in answer["data"].get("records", {}).items()
        ]
        return outputs, records

    def reset(self) -> None:
        if self.session_id is not None:
            with suppress(Exception):  # a session the server no longer holds is closed already
                self._call("DELETE", f"/sessions/{self.session_id}", 60)
        self.session_id = None
        self.objects.clear()


def serve(app: str, gpu: list[int], server: RemoteServer | None, output: Path, **options: Any) -> None:
    """Take the events read on the standard input until it closes, the outputs and the journal in ``output``.
    ``options`` are :meth:`KonfAIApp.session`'s (``tta``, ``ensemble``, ``ensemble_models``, ``config_overrides``,
    ``prediction_file``, ``patch_size``, ``max_voxels``, ``batch_size``), for an app run here."""
    output = Path(os.getcwd(), output)
    if server is None and gpu:  # its own process: CUDA, once something starts it, sees the session's GPU alone
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu))
    runner = LocalRunner(app, gpu, options, output) if server is None else RemoteRunner(server, app, gpu, output)
    session = Events(runner, output)
    try:
        session.start()
        for line in sys.stdin:
            if line.strip():
                session.handle(line)
    finally:
        session.close()


def input_units(inputs: list[list[Path | str]]) -> list[list[Path | str]]:
    """Each input group's volumes, one per case, as infer pairs them: read before the run, which may write among them."""
    from .app import KonfAIApp

    return [[source for source, _ in KonfAIApp._list_input_units(group)] for group in inputs]


def _journaled(volume: Path, output: Path) -> str:
    """How a journal names an output: relative to its folder, or whole where the config writes it elsewhere."""
    return volume.relative_to(output).as_posix() if volume.is_relative_to(output) else volume.as_posix()


def journal_run(
    output: Path,
    session: dict,
    units: list[list[Path | str]],
    records: list[Path],
    set_aside: Collection[str] = (),
    roots: Collection[Path] = (),
) -> None:
    """What a batch infer ran, as a session's journal in ``output`` (this run's alone): its Session event (``session``,
    its data), then each case (``P000``, ...: its inputs, one of each group of ``units``, :func:`input_units`) as an
    Image of each input file, the Object of its inputs (a .fcsv's prompts in clear) and the Prediction of its volumes
    in ``roots``, the folders of ``output`` the run writes (``output`` whole without them; none for a case of
    ``set_aside``: what is there is an earlier run's), the images removed after it. It holds no data: each file is
    named by its signature."""

    from .app import KonfAIApp, case_volumes
    from .ensemble import group_of

    cases = [list(case) for case in zip(*units, strict=True)]
    names = KonfAIApp._case_names(len(cases))
    roots = roots or [output]  # another run's folder in output is not this run's
    found: dict[str, list[Path]] = {name: [] for name in names}
    for root in roots:
        for case, volumes in case_volumes(root, len(names)).items():
            found[case] += volumes
    (output / JOURNAL).unlink(missing_ok=True)  # an earlier run's: a journal is one run's recipe
    journal = Journal(output, said=False)
    try:
        journal.write(event("Session", "add", "/session", {"schema": SCHEMA, **session, "batch": True}))
        kept = kept_records(output, records)
        for name, files in zip(names, cases, strict=True):
            images: list[str] = []
            given: list[dict] = []
            for source in files:
                file = Path(source)
                if file.exists():  # absolute: a replay reads it from anywhere (a store's URI stays as given)
                    source = file = file.resolve()
                if file.name.lower().endswith(".fcsv"):  # a case set aside may be for this file: it is not read
                    given.append((name not in set_aside and _prompts(file)) or {"file": str(file)})
                    continue
                image = uuid7()
                known = _signature(file) if file.exists() else {}  # a store read in place: its URI alone, as given
                journal.write(event("Image", "add", f"/images/{image}", {"uri": str(source), "identity": known}))
                images.append(image)
                given.append({"image": image})
            taken = journal.write(event("Object", "add", f"/images/{images[0]}/objects/{uuid7()}", {"inputs": given}))
            # a store holding the case whole (P000.h5) is no folder of it; a case set aside has none
            volumes = (
                []
                if name in set_aside
                else found[name]
                or sorted(path for root in roots for path in root.glob(f"**/{name}.*") if path.is_file())
            )
            outputs = {  # seg.v1.mha is seg.v1's, not seg's
                group_of(volume): {"path": _journaled(volume, output), **_signature(volume)} for volume in volumes
            }
            data = {"cause": taken["id"], "records": kept, "outputs": outputs}
            if name in set_aside:  # not a run that delivered nothing: a replay that does is no match for it
                data["error"] = "The run set this case aside: its inputs could not be read."
            journal.write(event("Prediction", "add", f"{taken['path']}/predictions/{uuid7()}", data))
            for image in images:
                journal.write(event("Image", "remove", f"/images/{image}", {}))
    finally:
        journal.close()


def localized(path: Path, units: list[list[Path | str]]) -> None:
    """A server's batch journal at ``path``, each file it names made the one the client sent (``units``, as
    :func:`input_units` gives them), absolute: the server pairs them into the same cases, in the same order, and a
    replay reads them from wherever it runs."""
    events, cases, uris = read_journal(path), iter(zip(*units, strict=True)), {}
    for sent in events:
        if sent["type"] == "Object" and sent["kind"] == "add":  # a case: each input, one of its files
            for item, source in zip(sent["data"]["inputs"], next(cases), strict=True):
                local = str(Path(source).resolve())
                if "image" in item:
                    uris[item["image"]] = local
                if "file" in item:
                    item["file"] = local
    for sent in events:
        if sent["type"] == "Image" and sent["kind"] == "add":
            sent["data"]["uri"] = uris[sent["path"].split("/")[2]]
    path.write_text("".join(json.dumps(sent, separators=(",", ":")) + "\n" for sent in events), encoding="utf-8")


def read_journal(path: Path) -> list[dict]:
    """A journal's events, in order; a last line cut short (the process killed while writing it) left out."""
    events = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            if index < len(lines) - 1:
                raise
    return events


def replay(
    journal: Path,
    output: Path,
    gpu: list[int],
    app: str | None = None,
    config_overrides: list[str] | None = None,
) -> dict:
    """Send a journal's events again to a new session of its app (or of ``app``, with ``config_overrides``: a benchmark
    of another app or setting on the same interactions), its outputs and journal in ``output``, and compare each
    Prediction with the journal's of the same cause: the same hash (identical), else a Dice (a mask) or the largest
    difference (an image). Whether an identical result was to be expected: the same app revision, KonfAI and device,
    and a run seeded (``manual_seed``). A journal another runtime wrote (its Session's ``runtime``: KonfAI Edge's
    ``konfai-edge``) is replayed here without the options only that runtime takes, and never expected identical."""
    import contextlib
    import inspect

    from .app import KonfAIApp
    from .errors import AppRepositoryError

    if (output / JOURNAL).exists():  # its Predictions would be compared with another replay's
        raise AppRepositoryError(f"{output} holds a journal already.", "Replay into a folder of its own (-o).")
    events = read_journal(journal)
    folder = journal.parent
    taken = inspect.signature(KonfAIApp.session).parameters

    def runner_of(ran: dict) -> LocalRunner:
        """A session of the app a Session event names, as it ran; or of ``app``. ``config_overrides`` after."""
        if app is None and "app" not in ran:
            raise AppRepositoryError("An ensemble's journal names no one app to replay.", "Name one with --app.")
        options = ran.get("options", {})
        if "runtime" in ran:  # another runtime's run: its own options (a backend, a precision) are not konfai-apps'
            options = {key: value for key, value in options.items() if key in taken}
        if set(options) - set(taken):  # a batch's -uncertainty: another config, which a session does not run
            raise AppRepositoryError(
                f"The run took {', '.join(sorted(set(options) - set(taken)))}, which a session does not.",
                "Replay a run made without it.",
            )
        name, overrides = (app, []) if app is not None else (ran["app"]["app"], list(ran["app"].get("set", [])))
        return LocalRunner(name, gpu, {**options, "config_overrides": [*overrides, *(config_overrides or [])]}, output)

    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        session = Events(runner_of(events[0]["data"]), output)
        try:
            incremental = events[0]["data"].get("incremental") is True
            batch = events[0]["data"].get("batch") is True
            session.start(event("Session", "add", "/session", {"incremental": True}) if incremental else None)
            for sent in events[1:]:
                if sent["type"] not in EVENTS:  # the session's own: what it said
                    continue
                if batch and session.ended and sent["type"] == "Image" and sent["kind"] == "add":
                    session.start()  # a batch's cases are each its own: one that failed ends no other
                if sent["type"] == "Session" and app is None:  # the journal goes on with another run: its recipe
                    session.runner.reset()
                    session.runner = runner_of(sent["data"])
                if sent["type"] == "Image" and sent["kind"] == "add":
                    sent = {**sent, "data": {"uri": sent["data"]["uri"]}}
                if sent["type"] == "Object" and sent["kind"] != "remove":
                    inputs = [
                        {**item, "file": str(folder / item["file"])} if "file" in item else item  # kept, or its path
                        for item in sent["data"]["inputs"]
                    ]
                    sent = {**sent, "data": {**sent["data"], "inputs": inputs}}
                session.handle(json.dumps(sent))
        finally:
            session.close()
    replayed = read_journal(output / JOURNAL)
    then = {e["data"]["cause"]: e for e in events if e["type"] == "Prediction"}
    now_ = {e["data"]["cause"]: e for e in replayed if e["type"] == "Prediction"}
    compared = []
    rebuilt: list[tuple[dict, str, str, str]] = []  # an incremental session's: compared once its outputs are rebuilt
    for cause, before in then.items():
        after = now_.get(cause)
        row: dict[str, Any] = {"cause": cause}
        if after is None or "error" in after["data"] or "error" in before["data"]:
            row["outcome"] = "error" if after is not None else "missing"
            row["error"] = (after or {}).get("data", {}).get("error") or before["data"].get("error")
        else:
            outs, news = before["data"]["outputs"], after["data"]["outputs"]
            named = {group: group for group in news}
            if len(outs) == len(news) == 1:  # one output each (another app's, a server's): the same, whatever its name
                named = {next(iter(outs)): next(iter(news))}
                news = {next(iter(outs)): next(iter(news.values()))}
            row["outputs"] = {}
            for group, out in outs.items():
                if group not in news:
                    row["outputs"][group] = {"identical": False, "missing": True}
                elif out.get("hash") is not None and out.get("hash") == news[group].get("hash"):
                    row["outputs"][group] = {"identical": True}
                elif "path" in out:
                    row["outputs"][group] = _compare(folder / out["path"], output / news[group]["path"])
                else:
                    rebuilt.append((row, cause, group, named[group]))
            row["outputs"] |= {group: {"identical": False, "new": True} for group in news.keys() - outs.keys()}
        compared.append(row)
    if rebuilt:
        causes = {cause for _, cause, _, _ in rebuilt}
        before_copies, after_copies = rebuild(events, folder, causes), rebuild(replayed, output, causes)
        for row, cause, group, renamed in rebuilt:
            first, second = before_copies[cause][group], after_copies[cause][renamed]
            if isinstance(first, str) or isinstance(second, str):
                row["outputs"][group] = {"identical": False, "unread": first if isinstance(first, str) else second}
            else:
                row["outputs"][group] = _differ(first, second)
    for row in compared:
        if "outputs" in row:
            row["outcome"] = "identical" if all(o.get("identical") for o in row["outputs"].values()) else "differs"
    now_images = {e["id"]: e["data"]["identity"] for e in replayed if e["type"] == "Image" and e["kind"] == "add"}

    def verified(before: dict) -> bool:
        """The image read again as the journal knew it: the same hash, or its file's signature the same now."""
        known, uri = before["data"].get("identity") or {}, Path(before["data"]["uri"])
        if "hash" in known:
            return now_images.get(before["id"], {}).get("hash") == known["hash"]
        return bool(known) and uri.exists() and _signature(uri) == known

    images: dict[str, bool] = {}  # by path, each add at it checked (a path taken again holds another image)
    for added in (e for e in events if e["type"] == "Image" and e["kind"] == "add"):
        images[added["path"]] = images.get(added["path"], True) and verified(added)
    return {
        "app": app if app is not None else events[0]["data"]["app"]["app"],
        "predictions": compared,
        "identical": sum(row["outcome"] == "identical" for row in compared),
        "images": images,
        "exact_expected": _comparable(events, replayed[0], folder),
    }


def _compare(before: Path, after: Path) -> dict:
    """Two output files, or folders (an OME-Zarr store), that may differ (:func:`_differ`)."""
    from konfai.utils.errors import KonfAIError

    from .app import read_volume

    try:
        a, b = read_volume(before), read_volume(after)
    except (RuntimeError, OSError, KonfAIError) as error:  # gone (a client lets go of what it showed), or unread
        return {"identical": False, "unread": " ".join(str(error).split())}
    return _differ(a, b)


def _differ(before: tuple[np.ndarray, Any], after: tuple[np.ndarray, Any]) -> dict:
    """Two outputs, ``(values, attributes)``: the same values on the same grid, or how they differ: the geometry keys
    that do not match (to a micrometer), the shapes, else a Dice for masks (integer values: their non-zero pixels) or
    the largest difference."""
    (a, first), (b, second) = before, after
    moved = [
        key.lower()
        for key in ("Origin", "Spacing", "Direction")
        if (key in first) != (key in second)
        or (key in first and not np.allclose(first.get_np_array(key), second.get_np_array(key), rtol=0, atol=1e-3))
    ]
    found: dict[str, Any] = {"identical": False, "geometry": moved} if moved else {}
    if a.shape != b.shape:
        return {"identical": False, **found, "shapes": [list(a.shape), list(b.shape)]}
    if np.array_equal(a, b):  # the same values (a batch run hashes its files read back, a session its data)
        return found or {"identical": True}
    if np.issubdtype(a.dtype, np.integer) and np.issubdtype(b.dtype, np.integer):
        total = int((a > 0).sum() + (b > 0).sum())
        dice = round(2 * float(((a > 0) & (b > 0)).sum()) / total, 6) if total else 1.0
        return {"identical": False, **found, "dice": dice}
    return {"identical": False, **found, "max_difference": float(np.abs(a.astype(float) - b.astype(float)).max())}


def apply(copies: dict[str, tuple[np.ndarray, Any]], said: dict, folder: Path) -> None:
    """A client's copy of each output of an incremental session, ``(values, attributes)`` by the output's path, after
    one event the session said (its files under ``folder``): an OutputDescription makes the output anew, of its size,
    type, channels and geometry; an OutputUpdate puts its file's values in its box, in place of what it held; an
    OutputRemoved takes the output out, a Resync's answer every output it does not name, a Session every output. Any
    other event changes nothing."""
    import SimpleITK as sitk
    from konfai.utils.dataset import Attribute, image_to_data

    data = said.get("data", {})
    if said.get("type") == "OutputDescription":
        geometry = {key.capitalize(): data[key] for key in ("origin", "spacing", "direction") if key in data}
        values = np.zeros((data["channels"], *data["size"][::-1]), np.dtype(data["dtype"]))
        copies[said["path"]] = (values, Attribute(geometry))
    elif said.get("type") == "OutputUpdate":
        values, _ = image_to_data(sitk.ReadImage(str(folder / data["path"])))
        box = tuple(slice(start, stop) for start, stop in reversed(data["box"]))
        copies[said["path"]][0][(slice(None), *box)] = values
    elif said.get("type") == "OutputRemoved":
        copies.pop(said["path"], None)
    elif said.get("type") == "Resync" and "outputs" in data:  # the session's answer: every output it holds
        for path in set(copies) - set(data["outputs"]):
            del copies[path]
    elif said.get("type") == "Session":  # a reset: nothing of the earlier session
        copies.clear()


def rebuild(events: list[dict], folder: Path, causes: set[str]) -> dict[str, dict[str, tuple[np.ndarray, Any] | str]]:
    """The outputs of the object each Prediction of ``causes`` predicted, by group, as a client builds them from an
    incremental session's events (:func:`apply`; its journal and files in ``folder``) up to that Prediction: an output
    an update's file of which was not read is why, until it is made anew."""
    copies: dict[str, tuple[np.ndarray, Any]] = {}
    unread: dict[str, str] = {}  # each output an update's file of which was not read, why: until it is made anew
    found: dict[str, dict[str, tuple[np.ndarray, Any] | str]] = {}
    for said in events:
        try:
            apply(copies, said, folder)
            if said["type"] in ("OutputDescription", "OutputRemoved"):
                unread.pop(said["path"], None)
        except RuntimeError as error:  # a file gone (a client lets go of what it showed)
            unread[said["path"]] = " ".join(str(error).split())
        if said["type"] == "Prediction" and said["data"]["cause"] in causes:
            outputs = said["path"].rsplit("/predictions/", 1)[0] + "/outputs/"
            found[said["data"]["cause"]] = {
                path.removeprefix(outputs): unread.get(path) or (values.copy(), attributes)
                for path, (values, attributes) in copies.items()
                if path.startswith(outputs)
            }
    return found


def _comparable(events: list[dict], after: dict, folder: Path) -> dict:
    """Whether the two sessions could give identical results: the same runtime, app revision, KonfAI and device; a run
    seeded (its Prediction.yml's ``Predictor.manual_seed``)."""
    from ruamel.yaml import YAML

    before = events[0]["data"]
    same = {key: before.get(key) == after["data"].get(key) for key in ("runtime", "app", "versions", "device")}
    digest = next(
        (e["data"]["records"]["Prediction.yml"] for e in events if "Prediction.yml" in e["data"].get("records", {})),
        None,
    )
    record = (
        YAML(typ="safe").load((folder / record_file("Prediction.yml", digest)).read_text("utf-8")) if digest else {}
    )
    seed = ((record or {}).get("Predictor") or {}).get("manual_seed")
    return {**same, "seeded": seed not in (None, "None")}  # KonfAI writes an unset seed as the text None


class Worker:
    """An app kept loaded in a process of its own (``konfai-apps infer <app> --session``), asked one prediction at a
    time: how a session runs an app it needs (two apps' modules, each its own ``model.py``, and two workflows do not
    share one process)."""

    def __init__(self, app: str, gpu: list[int], chain: list[str], cwd: Path) -> None:
        device = ["--gpu", *map(str, gpu)] if gpu else ["--cpu", "1"]
        self.output = cwd / "out"
        env = {**os.environ, NEEDS_CHAIN: json.dumps(chain)}
        self.proc = session_process(app, self.output, ["--output-format", "mha", *device], cwd, env=env)
        self.app, self.log, self.last = app, deque[str](maxlen=50), None
        if started(self.proc.stdout, self.log) is None:
            self.close()
            raise RuntimeError(f"'{app}' did not start: " + " | ".join(self.log))

    def predict(self, files: list[str]) -> dict[str, Path]:
        """Its outputs on ``files`` (its inputs in its order, the first its image), by group, until the next call."""
        stdin, stdout = cast(TextIO, self.proc.stdin), self.proc.stdout
        if self.last is not None:  # the last prediction's outputs, read since
            shutil.rmtree(self.last, ignore_errors=True)
        image = uuid7()
        added = ask(stdin, stdout, event("Image", "add", f"/images/{image}", {"uri": files[0]}), self.log)
        if "refused" in added:
            raise RuntimeError(f"'{self.app}': {added['reason']}")
        try:
            inputs = [{"image": image}, *({"file": path} for path in files[1:])]
            asked = event("Object", "add", f"/images/{image}/objects/{uuid7()}", {"inputs": inputs})
            answer = ask(stdin, stdout, asked, self.log)
        finally:
            ask(stdin, stdout, event("Image", "remove", f"/images/{image}", {}), self.log)
            # its journal's copy of each input given as a file: no one replays a worker's, and it lives with the session
            shutil.rmtree(self.output / "inputs", ignore_errors=True)
        if "refused" in answer:
            raise RuntimeError(f"'{self.app}': {answer['reason']}")
        self.last = self.output / answer["path"].rsplit("/", 1)[1]
        if "error" in answer["data"]:  # a failed run ended its session: started again for the next case
            ask(stdin, stdout, event("Session", "add", "/session", {}), self.log)
            raise RuntimeError(f"'{self.app}': {answer['data']['error']}")
        return {group: self.output / written["path"] for group, written in answer["data"]["outputs"].items()}

    def close(self) -> None:
        import subprocess  # nosec B404

        with suppress(Exception):
            cast(TextIO, self.proc.stdin).close()
        try:
            self.proc.wait(30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def _compressed(path: Path, target: Path) -> Path:
    """``path`` as a compressed MetaImage at ``target`` when it is an image (a mask is mostly zeros), else itself."""
    if not path.name.lower().endswith(IMAGE_SUFFIXES):
        return path
    import SimpleITK as sitk

    sitk.WriteImage(sitk.ReadImage(str(path)), str(target), True)
    return target


if __name__ == "__main__":
    sys.exit(
        "python -m konfai_apps.interactive is no longer a command: a session runs as "
        "`konfai-apps infer <app> --session -o <folder>` (konfai_apps/session.schema.json)."
    )
