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

"""The session's protocol (konfai_apps.interactive.Events) over a runner that predicts nothing: what it takes,
refuses, answers again and journals."""

import json
import subprocess
import sys
import uuid
from contextlib import suppress
from pathlib import Path

import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")

from konfai.utils.dataset import Attribute, image_to_data, write_landmarks  # noqa: E402
from konfai_apps.interactive import (  # noqa: E402
    JOURNAL,
    Events,
    _comparable,
    _compare,
    ask,
    content_hash,
    event,
    journal_run,
    read_journal,
    replay,
    uuid7,
)


class _Runner:
    """Writes one output a prediction, and its record; fails on demand."""

    def __init__(self, tmp_path: Path) -> None:
        self.record = tmp_path / "Prediction.yml"
        self.record.write_text("Predictor: {}\n")
        self.fail, self.resets, self.predicted = False, 0, []

    def open(self) -> dict:
        return {"app": {"app": "fake"}}

    def image(self, image: str, path: Path) -> dict:
        return {"hash": f"of {path.name}"}

    def drop(self, path: str) -> None:
        pass

    def predict(self, inputs: list[dict], folder: Path, path: str) -> tuple[dict, list[Path]]:
        if self.fail:
            raise RuntimeError("out of memory")
        self.predicted.append(inputs)
        folder.mkdir(parents=True)
        (folder / "mask.mha").write_text("")
        return {"Mask": {"path": str(folder.name) + "/mask.mha", "hash": "h"}}, [self.record]

    def reset(self) -> None:
        self.resets += 1


def _said(capsys: pytest.CaptureFixture[str]) -> list[dict]:
    return [json.loads(line.removeprefix("konfai-session: ")) for line in capsys.readouterr().out.splitlines()]


def test_a_session_takes_refuses_answers_again_and_journals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    image = sitk.Image([4, 4, 4], sitk.sitkFloat32)
    sitk.WriteImage(image, str(tmp_path / "image.mha"))
    sitk.WriteImage(sitk.Image([4, 4, 4], sitk.sitkUInt8), str(tmp_path / "mask.mha"))
    write_landmarks(np.array([[1.0, 2.0, 3.0]]), tmp_path / "click.fcsv", ["positive"])
    runner = _Runner(tmp_path)
    session = Events(runner, Path("out"))
    session.start()
    added = event("Object", "add", "/images/i/objects/o", {"inputs": [{"image": "i"}, {"file": "click.fcsv"}]})
    for sent in (
        event("Image", "add", "/images/i", {"uri": "image.mha"}),
        added,
        added,  # sent again
        {**added, "data": {"inputs": [{"image": "i"}]}},  # its id, other data
        event("Object", "update", "/images/i/objects/o", {"inputs": [{"image": "i"}, {"file": "mask.mha"}]}),
        event("Object", "update", "/images/i/objects/unknown", {"inputs": [{"image": "i"}]}),
        event("Image", "add", "/images/j", {"uri": "missing.mha"}),
        {"id": "x", "type": "Object", "kind": "add", "path": "/objects/o"},
    ):
        session.handle(json.dumps(sent))
    session.handle("not json")
    said = _said(capsys)
    kinds = [message.get("type", "refused" if "refused" in message else None) for message in said]
    assert (
        kinds
        == ["Session", "Image", "Object", "Prediction", "Prediction", "refused", "Object", "Prediction"]
        + ["refused"] * 4
    )
    session_event, taken_image, taken, prediction, again = said[:5]
    assert session_event["data"] == {"schema": 1, "app": {"app": "fake"}}
    assert taken_image["data"] == {"uri": str(tmp_path / "image.mha"), "identity": {"hash": "of image.mha"}}
    # the .fcsv taken as its points in clear; the mask kept by the hash of its data
    assert taken["data"]["inputs"] == [{"image": "i"}, {"points": [[1.0, 2.0, 3.0]], "kinds": ["positive"]}]
    assert again == prediction and prediction["data"]["cause"] == added["id"] and len(runner.predicted) == 2
    kept = said[6]["data"]["inputs"][1]
    digest = content_hash(*image_to_data(sitk.ReadImage(str(tmp_path / "mask.mha"))))
    assert kept == {"file": f"inputs/{digest}.mha", "hash": digest} and (tmp_path / "out" / kept["file"]).is_file()
    record = prediction["data"]["records"]["Prediction.yml"]
    assert (tmp_path / "out" / "records" / f"{record}.yml").read_text() == "Predictor: {}\n"
    assert said[5]["refused"] == added["id"] and said[10]["refused"] == "x" and said[11]["refused"] is None
    assert "not there" in said[8]["reason"] and "missing.mha" in said[9]["reason"]
    session.close()
    journal = [json.loads(line) for line in (tmp_path / "out" / JOURNAL).read_text().splitlines()]
    assert journal == [message for index, message in enumerate(said) if "refused" not in message and index != 4]


def test_a_message_to_a_session_that_stopped_says_what_the_session_last_said() -> None:
    process = subprocess.Popen(
        [sys.executable, "-c", "print('No module named demo')"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    process.wait()
    with process.stdout, pytest.raises(RuntimeError, match="the session stopped: No module named demo"):
        ask(process.stdin, process.stdout, {"type": "Session", "id": "1"}, [])
    with suppress(OSError):  # what the pipe still holds
        process.stdin.close()


def test_a_failed_prediction_ends_the_session_until_a_session_event_and_a_removed_image_takes_its_objects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    sitk.WriteImage(sitk.Image([4, 4, 4], sitk.sitkFloat32), str(tmp_path / "image.mha"))
    runner = _Runner(tmp_path)
    session = Events(runner, Path("out"))
    session.start()
    session.handle(json.dumps(event("Image", "add", "/images/i", {"uri": "image.mha"})))
    runner.fail = True
    session.handle(json.dumps(event("Object", "add", "/images/i/objects/o", {"inputs": [{"image": "i"}]})))
    runner.fail = False
    session.handle(json.dumps(event("Image", "add", "/images/j", {"uri": "image.mha"})))  # ended: refused
    session.handle(json.dumps(event("Session", "add", "/session", {})))  # a reset
    session.handle(json.dumps(event("Object", "add", "/images/i/objects/o", {"inputs": [{"image": "i"}]})))
    session.handle(json.dumps(event("Image", "add", "/images/i", {"uri": "image.mha"})))
    session.handle(json.dumps(event("Object", "add", "/images/i/objects/o", {"inputs": [{"image": "i"}]})))
    session.handle(json.dumps(event("Image", "remove", "/images/i", {})))
    session.handle(json.dumps(event("Object", "update", "/images/i/objects/o", {"inputs": [{"image": "i"}]})))
    said = _said(capsys)
    failed = said[3]
    assert failed["type"] == "Prediction" and failed["data"]["error"] == "out of memory" and runner.resets >= 1
    assert "ended" in said[4]["reason"]
    assert said[5]["type"] == "Session" and "no image" in said[6]["reason"]  # the reset kept nothing
    assert [message.get("type") for message in said[7:]] == ["Image", "Object", "Prediction", "Image", None]
    assert "no image" in said[-1]["reason"]
    session.close()


def test_the_content_hash_is_of_the_data_not_its_file_and_a_uuid7_is_one(tmp_path: Path) -> None:
    values = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
    attributes = Attribute({"Origin": [1.0, 2.0, 3.0], "Spacing": [1.0, 1.0, 2.0], "Direction": np.eye(3).ravel()})
    digest = content_hash(values, attributes)
    assert content_hash(values.astype(">f4"), attributes) == digest  # big-endian values: the same data
    moved = Attribute({**attributes, "Origin": [0.0, 2.0, 3.0]})
    assert content_hash(values, moved) != digest and content_hash(values + 1, attributes) != digest
    image = sitk.GetImageFromArray(np.arange(64, dtype=np.uint8).reshape(4, 4, 4))
    sitk.WriteImage(image, str(tmp_path / "plain.mha"))
    sitk.WriteImage(image, str(tmp_path / "packed.nii.gz"), True)
    plain, packed = (image_to_data(sitk.ReadImage(str(tmp_path / name))) for name in ("plain.mha", "packed.nii.gz"))
    assert content_hash(*plain) == content_hash(*packed)
    made = uuid.UUID(uuid7())
    assert made.version == 7 and made.variant == uuid.RFC_4122


def test_an_object_is_named_within_its_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    sitk.WriteImage(sitk.Image([4, 4, 4], sitk.sitkFloat32), str(tmp_path / "image.mha"))
    session = Events(_Runner(tmp_path), Path("out"))
    session.start()
    for image in ("i", "j"):
        session.handle(json.dumps(event("Image", "add", f"/images/{image}", {"uri": "image.mha"})))
        session.handle(json.dumps(event("Object", "add", f"/images/{image}/objects/o", {"inputs": [{"image": image}]})))
    assert [message.get("type") for message in _said(capsys)].count("Prediction") == 2
    session.close()


def test_a_malformed_event_is_refused_once_for_all_and_a_torn_journal_line_goes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    sitk.WriteImage(sitk.Image([4, 4, 4], sitk.sitkFloat32), str(tmp_path / "image.mha"))
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / JOURNAL).write_text('{"id": "a"}\n{"id": "b", "ty')  # a process killed while writing
    runner = _Runner(tmp_path)
    session = Events(runner, Path("out"))
    session.start()
    early = event("Object", "add", "/images/i/objects/o", {"inputs": [{"image": "i"}]})
    for sent in (
        early,  # no image yet
        {**event("Image", "add", "/images/i", {"uri": "image.mha"}), "path": "images/i"},  # no leading /
        {**early, "id": str(uuid.uuid4())},  # not a UUIDv7
        event("Image", "add", "/images/i", {"uri": "image.mha"}),
        event("Object", "add", "/images/i/objects/p", {"inputs": [{"image": []}]}),
        early,  # sent again once the image is there: its first answer, not a run
    ):
        session.handle(json.dumps(sent))
    monkeypatch.setattr(session, "_session", lambda sent: 1 / 0)
    session.handle(json.dumps(event("Session", "add", "/session", {})))  # a fault of the session's: refused
    said = _said(capsys)
    assert [message.get("type", "refused") for message in said] == ["Session", *["refused"] * 3, "Image"] + [
        "refused"
    ] * 3
    assert said[1] == said[6] and "no image" in said[1]["reason"] and runner.predicted == []
    assert "/images/<id>" in said[2]["reason"] and "UUIDv7" in said[3]["reason"]
    assert "ZeroDivisionError" in said[7]["reason"]
    session.close()
    journal = [json.loads(line) for line in (tmp_path / "out" / JOURNAL).read_text().splitlines()]
    assert journal[0] == {"id": "a"} and [entry["type"] for entry in journal[1:]] == ["Session", "Image"]


@pytest.mark.parametrize(("seed", "seeded"), [("", False), (" None", False), (" 3", True)])
def test_a_run_is_seeded_when_its_record_holds_a_seed(tmp_path: Path, seed: str, seeded: bool) -> None:
    (tmp_path / "records").mkdir()
    (tmp_path / "records" / "d.yml").write_text(
        f"Predictor:\n  manual_seed:{seed}\n"
    )  # KonfAI writes an unset one as None
    opened = event("Session", "add", "/session", {"app": {"app": "a"}})
    events = [opened, event("Prediction", "add", "/p", {"records": {"Prediction.yml": "d"}})]
    expected = {"runtime": True, "app": True, "versions": True, "device": True, "seeded": seeded}
    assert _comparable(events, opened, tmp_path) == expected


def test_an_output_gone_since_is_reported_as_differing_not_a_crash(tmp_path: Path) -> None:
    sitk.WriteImage(sitk.Image([4, 4, 4], sitk.sitkUInt8), str(tmp_path / "after.mha"))
    compared = _compare(tmp_path / "shown-and-deleted.mha", tmp_path / "after.mha")
    assert compared["identical"] is False and "shown-and-deleted.mha" in compared["unread"]


def test_two_output_stores_are_compared_through_their_backend(tmp_path: Path) -> None:
    """A replay compares an OME-Zarr output, a folder SimpleITK does not read, as KonfAI reads it."""
    from konfai.utils.dataset import Dataset

    geometry = Attribute({"Origin": np.zeros(3), "Spacing": np.ones(3), "Direction": np.eye(3).flatten()})
    mask = np.zeros((1, 3, 3, 3), np.uint8)
    for run, value in (("a", 1), ("b", 1), ("c", 0)):
        mask[0, 1] = value
        Dataset(str(tmp_path / run), "omezarr").write("seg", "P000", mask, geometry)
    a, b, c = (next((tmp_path / run).rglob("*.ome.zarr")) for run in "abc")
    assert _compare(a, b) == {"identical": True}
    assert _compare(a, c) == {"identical": False, "dice": 0.0}


def test_a_needed_app_s_worker_keeps_no_copy_of_the_files_it_was_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker of an app a session needs lives as long as the session: the copy its journal keeps of each file it
    is given (``out/inputs``) goes once it has answered."""
    import collections
    import types

    import konfai_apps.interactive as interactive

    def ask(stdin: object, stdout: object, sent: dict, log: object) -> dict:
        if sent["type"] != "Object":
            return {}
        (tmp_path / "out" / "inputs").mkdir(parents=True, exist_ok=True)
        (tmp_path / "out" / "inputs" / "kept.mha").write_bytes(b"a copy")  # as the worker's _keep does
        return {"path": "/images/i/objects/o/predictions/p", "data": {"outputs": {}}}

    monkeypatch.setattr(interactive, "ask", ask)
    worker = interactive.Worker.__new__(interactive.Worker)
    worker.proc, worker.output = types.SimpleNamespace(stdin=None, stdout=None), tmp_path / "out"
    worker.app, worker.log, worker.last = "needed", collections.deque(), None
    assert worker.predict(["image.mha", "mask.mha"]) == {}
    assert not (tmp_path / "out" / "inputs").exists()


def test_a_batch_run_journals_its_cases_by_signature_this_run_alone(tmp_path: Path) -> None:
    """A batch infer's journal: each case its Image, Object and Prediction, the files named by their signature (no
    data held); a .fcsv of prompts in clear, landmarks as their file; a case's store (P000.h5) found; an earlier run's
    journal gone."""
    for name, label in (("a", "F-1"), ("b", "positive")):
        sitk.WriteImage(sitk.Image([4, 4, 4], sitk.sitkFloat32), str(tmp_path / f"{name}.mha"))
        write_landmarks(np.array([[1.0, 2.0, 3.0]]), tmp_path / f"{name}.fcsv", [label])
    out = tmp_path / "out"
    (out / "Run").mkdir(parents=True)
    (out / "Run" / "P000.h5").write_bytes(b"h5")
    (out / JOURNAL).write_text('{"an earlier run": 1}\n')
    images = [tmp_path / "a.mha", tmp_path / "b.mha"]
    journal_run(out, {"app": {"app": "fake"}}, [images, [tmp_path / "a.fcsv", tmp_path / "b.fcsv"]], [])
    journal = read_journal(out / JOURNAL)
    assert [entry["type"] for entry in journal] == ["Session", *["Image", "Object", "Prediction", "Image"] * 2]
    assert set(journal[1]["data"]["identity"]) == {"signature"}
    assert journal[2]["data"]["inputs"][1] == {"file": str(tmp_path / "a.fcsv")}
    assert journal[6]["data"]["inputs"][1] == {"points": [[1.0, 2.0, 3.0]], "kinds": ["positive"]}
    assert journal[3]["data"]["outputs"]["P000"]["path"] == "Run/P000.h5"


def test_a_batch_journal_holds_the_run_s_folders_alone_and_no_set_aside_case_s_prompts(tmp_path: Path) -> None:
    """What another run left in the output is no output of this one, and a case set aside is journaled without its
    .fcsv being read again (it may be what could not be read)."""
    for name in ("a", "b"):
        sitk.WriteImage(sitk.Image([4, 4, 4], sitk.sitkFloat32), str(tmp_path / f"{name}.mha"))
        write_landmarks(np.array([[1.0, 2.0, 3.0]]), tmp_path / f"{name}.fcsv", ["positive"])
    (tmp_path / "b.fcsv").write_text((tmp_path / "b.fcsv").read_text().replace(",1.0,", ",one,"))
    out = tmp_path / "out"
    for folder in ("Zold", "Run/Dataset"):
        (out / folder / "P000").mkdir(parents=True)
        sitk.WriteImage(sitk.Image([4, 4, 4], sitk.sitkUInt8), str(out / folder / "P000" / "sCT.mha"))
    sitk.WriteImage(sitk.Image([4, 4, 4], sitk.sitkUInt8), str(out / "Run/Dataset/P000/sCT.v1.mha"))
    units = [[tmp_path / "a.mha", tmp_path / "b.mha"], [tmp_path / "a.fcsv", tmp_path / "b.fcsv"]]
    journal_run(out, {"app": {"app": "fake"}}, units, [], {"P001"}, [out / "Run" / "Dataset"])
    journal = read_journal(out / JOURNAL)
    assert journal[3]["data"]["outputs"]["sCT"]["path"] == "Run/Dataset/P000/sCT.mha"
    assert journal[3]["data"]["outputs"]["sCT.v1"]["path"] == "Run/Dataset/P000/sCT.v1.mha"  # a group of its own
    assert journal[6]["data"]["inputs"][1] == {"file": str(tmp_path / "b.fcsv")}
    # the case set aside was refused, not run to nothing
    assert "error" not in journal[3]["data"] and "set this case aside" in journal[7]["data"]["error"]
    # a config that writes outside the output: the journal names the file whole
    (tmp_path / "elsewhere" / "P000").mkdir(parents=True)
    sitk.WriteImage(sitk.Image([4, 4, 4], sitk.sitkUInt8), str(tmp_path / "elsewhere" / "P000" / "sCT.mha"))
    journal_run(out, {"app": {"app": "fake"}}, units, [], {"P001"}, [tmp_path / "elsewhere"])
    outputs = read_journal(out / JOURNAL)[3]["data"]["outputs"]
    assert outputs["sCT"]["path"] == (tmp_path / "elsewhere" / "P000" / "sCT.mha").as_posix()


def test_a_batch_journal_of_relative_files_replays_from_another_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batch run given an image and a .fcsv of landmarks relative to its folder: a replay run from another folder
    hands the app both."""
    import konfai_apps.interactive as interactive

    sitk.WriteImage(sitk.Image([4, 4, 4], sitk.sitkFloat32), str(tmp_path / "a.mha"))
    write_landmarks(np.array([[1.0, 2.0, 3.0]]), tmp_path / "a.fcsv", ["F-1"])  # landmarks: kept as its file
    (tmp_path / "out").mkdir()
    monkeypatch.chdir(tmp_path)
    journal_run(tmp_path / "out", {"app": {"app": "fake"}}, [["a.mha"], ["a.fcsv"]], [])
    runner = _Runner(tmp_path)
    monkeypatch.setattr(interactive, "LocalRunner", lambda name, gpu, options, output: runner)
    monkeypatch.chdir(tmp_path / "out")
    replay(tmp_path / "out" / JOURNAL, tmp_path / "replayed", [])
    assert [[sorted(item) for item in inputs] for inputs in runner.predicted] == [[["image"], ["file", "hash"]]]


def test_a_replay_runs_each_session_of_a_journal_with_its_own_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import konfai_apps.interactive as interactive

    sitk.WriteImage(sitk.Image([4, 4, 4], sitk.sitkFloat32), str(tmp_path / "image.mha"))
    ran = []

    def runner(name: str, gpu: list[int], options: dict, output: Path) -> _Runner:
        ran.append((name, options["config_overrides"]))
        return _Runner(tmp_path)

    monkeypatch.setattr(interactive, "LocalRunner", runner)
    write_landmarks(np.array([[1.0, 2.0, 3.0]]), tmp_path / "landmarks.fcsv", ["F-1"])  # a batch's, kept as a file
    lines = []
    for app, preset in (("first", ["a=1"]), ("second", [])):
        lines += [
            event("Session", "add", "/session", {"app": {"app": app, "set": preset}}),
            event("Image", "add", f"/images/{app}", {"uri": str(tmp_path / "image.mha")}),
            event("Object", "add", f"/images/{app}/objects/o", {"inputs": [{"image": app}]}),
            event(
                "Object",
                "add",
                f"/images/{app}/objects/p",
                {"inputs": [{"image": app}, {"file": str(tmp_path / "landmarks.fcsv")}]},
            ),
        ]
    (tmp_path / JOURNAL).write_text("".join(json.dumps(line) + "\n" for line in lines))
    report = replay(tmp_path / JOURNAL, tmp_path / "replay", [], config_overrides=["b=2"])
    assert ran == [("first", ["a=1", "b=2"]), ("second", ["b=2"])] and report["app"] == "first"
    landmarks = [entry for entry in read_journal(tmp_path / "replay" / JOURNAL) if entry["path"].endswith("objects/p")]
    assert [entry["data"]["inputs"][1]["file"][-5:] for entry in landmarks] == [".fcsv"] * 2  # kept as its file


def test_a_journal_another_runtime_wrote_replays_without_its_own_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KonfAI Edge's journal names its runtime and the options only it takes: konfai-apps replays the app without
    them, and never expects the results identical. A journal of konfai-apps' own with such an option is refused."""
    import konfai_apps.interactive as interactive
    from konfai_apps.errors import AppRepositoryError

    sitk.WriteImage(sitk.Image([4, 4, 4], sitk.sitkFloat32), str(tmp_path / "image.mha"))
    taken = []

    def runner(name: str, gpu: list[int], options: dict, output: Path) -> _Runner:
        taken.append({key: value for key, value in options.items() if key != "config_overrides"})
        return _Runner(tmp_path)

    monkeypatch.setattr(interactive, "LocalRunner", runner)
    ran = {"app": {"app": "fake"}, "options": {"tta": 2, "backend": "burn-wgpu"}, "versions": {"konfai_edge": "0.0.0"}}
    lines = [
        event("Session", "add", "/session", {**ran, "runtime": "konfai-edge"}),
        event("Image", "add", "/images/i", {"uri": str(tmp_path / "image.mha")}),
        event("Object", "add", "/images/i/objects/o", {"inputs": [{"image": "i"}]}),
    ]
    (tmp_path / JOURNAL).write_text("".join(json.dumps(line) + "\n" for line in lines))
    report = replay(tmp_path / JOURNAL, tmp_path / "replay", [])
    assert taken == [{"tta": 2}] and report["exact_expected"]["runtime"] is False

    lines[0] = event("Session", "add", "/session", ran)
    (tmp_path / JOURNAL).write_text("".join(json.dumps(line) + "\n" for line in lines))
    with pytest.raises(AppRepositoryError, match="backend"):
        replay(tmp_path / JOURNAL, tmp_path / "again", [])


#: The outputs' grid: a rotation, an anisotropic spacing
GEOMETRY = {"Origin": [10.0, -20.0, 5.0], "Spacing": [0.5, 1.0, 2.0], "Direction": [0.0, 1, 0, -1, 0, 0, 0, 0, 1]}


class _Boxes(_Runner):
    """An app run here over a real store of revisions, as a KonfAI session writes it: a mask of a cube around each
    positive point (its voxel indices, x y z) cleared around each negative one, written whole the first time, then as
    the box where it moved; a state beside it, never said. A lone box point fails the run. Dense: the mask whole."""

    def __init__(self, tmp_path: Path, history_bytes: int | None = 10**9) -> None:
        super().__init__(tmp_path)
        self.incremental, self.store, self.states, self.records = False, None, frozenset({"State"}), [self.record]
        self.history_bytes, self.runs = history_bytes, 0

    def open(self) -> dict:
        self.reset()
        return super().open()

    def image(self, image: str, path: Path) -> dict:
        from konfai.utils.dataset.memory_file import RevisedStore

        self.store = self.store or RevisedStore(f":memory:boxes-{uuid7()}", self.history_bytes)
        return super().image(image, path)

    def mask(self, inputs: list[dict]) -> np.ndarray:
        values = np.zeros((1, 6, 10, 12), np.uint8)
        for item in inputs:
            if item.get("kinds") == ["box"]:
                raise RuntimeError("a box is two corners")
            for (x, y, z), kind in zip(item.get("points", []), item.get("kinds", []), strict=True):
                cube = (0, slice(max(int(z) - 1, 0), int(z) + 2), slice(max(int(y) - 2, 0), int(y) + 3))
                values[(*cube, slice(max(int(x) - 2, 0), int(x) + 3))] = kind == "positive"
        return values

    def update(self, inputs: list[dict], case: str) -> list:
        from konfai.utils.dataset.memory_file import take

        self.runs += 1
        mask = self.mask(inputs)
        writes = []
        for group, values in (("Mask", mask), ("State", mask * np.float32(0.5))):
            try:
                moved = (take(self.store.store, group, case)[0] != values).any(0)
            except KeyError:
                writes.append((group, case, None, values, Attribute(GEOMETRY)))
                continue
            if moved.any():
                box = tuple(slice(int(at.min()), int(at.max()) + 1) for at in np.nonzero(moved))
                writes.append((group, case, box, values[(..., *box)], None))
        self.store.commit(self.store.revision, writes)
        return writes

    def predict(self, inputs: list[dict], folder: Path, path: str) -> tuple[dict, list[Path]]:
        from konfai.utils.dataset import data_to_image

        self.runs += 1
        values = self.mask(inputs)
        folder.mkdir(parents=True)
        sitk.WriteImage(data_to_image(values, Attribute(GEOMETRY)), str(folder / "Mask.mha"))
        digest = content_hash(values, Attribute(GEOMETRY))
        return {"Mask": {"path": f"{folder.name}/Mask.mha", "hash": digest}}, [self.record]

    def reset(self) -> None:
        super().reset()
        self.store = None


def _clicks(image: str = "i") -> list[dict]:
    """A client's interactions, one object grown, moved, shrunk, predicted again unchanged, a run failed, removed and
    brought back, then edited twice; ``Resync`` and ``Revert`` with the revision they name filled in later."""

    def obj(kind: str, name: str, points: list, kinds: list) -> dict:
        inputs = [{"image": image}, {"points": points, "kinds": kinds}]
        return event("Object", kind, f"/images/{image}/objects/{name}", {"inputs": inputs})

    return [
        event("Image", "add", f"/images/{image}", {"uri": "image.mha"}),
        obj("add", "o", [[3, 3, 2]], ["positive"]),
        obj("update", "o", [[3, 3, 2], [8, 6, 3]], ["positive"] * 2),  # grown
        obj("update", "o", [[4, 3, 2], [8, 6, 3]], ["positive"] * 2),  # a prompt moved
        obj("update", "o", [[4, 3, 2], [8, 6, 3], [8, 6, 3]], ["positive", "positive", "negative"]),  # shrunk
        obj("add", "p", [[9, 8, 4]], ["positive"]),
        obj("update", "p", [[9, 8, 4]], ["positive"]),  # unchanged: no box
        obj("update", "p", [[1, 1, 1]], ["box"]),  # fails
        obj("update", "p", [[10, 7, 4]], ["positive"]),
        event("Object", "remove", f"/images/{image}/objects/o", {}),
        event("Revert", "add", "/session", {"to": None}),  # back before the removal
        obj("update", "o", [[4, 4, 2]], ["positive"]),
        obj("update", "o", [[9, 7, 4]], ["positive"]),
        event("Resync", "add", "/session", {"since": None}),  # a client that missed the last two predictions
        event("Image", "remove", f"/images/{image}", {}),
    ]


def _check_said(said: list[dict], folder: Path) -> None:
    """Every event of the protocol's schema; each update's file on its box's grid, its hash of its values."""
    import konfai_apps
    from konfai.data.geometry import Grid

    try:
        import jsonschema
    except ImportError:  # the schema left unchecked, not what the events say: a skip would drop the test's checks
        jsonschema = None  # type: ignore[assignment]
    schema = json.loads((Path(konfai_apps.__file__).parent / "session.schema.json").read_text())
    described: dict[str, dict] = {}
    sequences: dict[str, list[int]] = {}
    for message in said:
        if "refused" in message:
            continue
        if jsonschema is not None:
            jsonschema.validate(message, schema)
        if "sequence" in message["data"]:
            sequences.setdefault(message["data"]["cause"], []).append(message["data"]["sequence"])
        if message["type"] == "OutputDescription":
            described[message["path"]] = message["data"]
        if message["type"] == "OutputUpdate":
            data, grid = message["data"], described[message["path"]]
            attributes = Attribute({key.capitalize(): grid[key] for key in ("origin", "spacing", "direction")})
            whole, _ = Grid.from_header(grid["size"][::-1], attributes, "output")
            values, held = image_to_data(sitk.ReadImage(str(folder / data["path"])))
            box = tuple(slice(start, stop) for start, stop in reversed(data["box"]))
            sub = whole.sub_grid(box)
            assert list(values.shape[1:]) == [side.stop - side.start for side in box]
            np.testing.assert_allclose(held.get_np_array("Origin"), sub.origin_xyz, rtol=0, atol=1e-9)
            np.testing.assert_allclose(held.get_np_array("Direction"), np.ravel(grid["direction"]), rtol=0, atol=0)
            assert content_hash(values, held) == data["hash"]
    assert all(found == list(range(len(found))) for found in sequences.values()), sequences


def test_an_incremental_session_says_boxes_a_client_rebuilds_into_what_a_dense_session_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The same clicks to a dense session and an incremental one: after each prediction, the client's copy built from
    the incremental session's events alone is the dense output bit for bit, on its grid (the content hash of one, the
    tiled hash of the other); a state is never said; a failed run leaves the session at its revision; a removed object
    frees its entries and a Revert brings them back; a Resync brings a client that missed a prediction level; an
    event sent again gets its whole answer; a replay of either journal is identical."""
    import konfai_apps.interactive as interactive
    from konfai.utils.dataset.memory_file import held
    from konfai_apps.interactive import _differ, apply, rebuild, tiled_hash

    monkeypatch.chdir(tmp_path)
    sitk.WriteImage(sitk.Image([12, 10, 6], sitk.sitkFloat32), str(tmp_path / "image.mha"))
    clicks = _clicks()
    failed, removed, revert, missing, last, resync = (
        clicks[7],
        clicks[9],
        clicks[10],
        clicks[11],
        clicks[12],
        clicks[13],
    )
    dense = Events(_Boxes(tmp_path), Path("dense"))
    dense.start()
    for sent in clicks:
        if sent not in (failed, removed, revert, resync):  # a failure ends a dense session; it reverts nothing
            dense.handle(json.dumps(sent))
    dense.close()
    written = {e["data"]["cause"]: e for e in read_journal(tmp_path / "dense" / JOURNAL) if e["type"] == "Prediction"}
    capsys.readouterr()

    runner = _Boxes(tmp_path)
    session = Events(runner, Path("out"))
    session.start(event("Session", "add", "/session", {"incremental": True}))
    opened = _said(capsys)
    answers: dict[str, list[dict]] = {}
    for sent in clicks:
        if sent is revert:
            sent["data"]["to"] = answers[removed["id"]][-1]["data"]["base"]
        if sent is resync:
            sent["data"]["since"] = answers[missing["id"]][-1]["data"]["base"]
        if sent is clicks[-1]:
            store = runner.store
        session.handle(json.dumps(sent))
        answers[sent["id"]] = _said(capsys)
        if sent["type"] == "Object" and sent["kind"] != "remove":  # said as taken first, no answer to send again
            assert answers[sent["id"]].pop(0)["id"] == sent["id"]
        if sent is removed:  # its state too
            assert not [key for key in held(runner.store.store) if key.endswith("/O0000")]
        if sent is revert:
            assert sorted(held(runner.store.store)) == ["Mask/O0000", "Mask/O0001", "State/O0000", "State/O0001"]
    runs = runner.runs
    session.handle(json.dumps(clicks[3]))  # sent again
    again = _said(capsys)
    session.handle(json.dumps(event("Revert", "add", "/session", {"to": 1})))  # the image gone: its objects stay gone
    (past,) = _said(capsys)
    assert "before an image's removal" in past["reason"]
    session.close()

    def types(sent: dict) -> list[str]:
        return [message.get("type", "refused") for message in answers[sent["id"]]]

    assert opened[0]["data"]["incremental"] is True and opened[0]["data"]["schema"] == 1
    assert types(clicks[1]) == ["PredictionStarted", "OutputDescription", "OutputUpdate", "Prediction"]
    for sent in clicks[2:5]:  # grown, moved, shrunk: one box, not the whole grid
        assert types(sent) == ["PredictionStarted", "OutputUpdate", "Prediction"]
        assert answers[sent["id"]][1]["data"]["box"] != [[0, 12], [0, 10], [0, 6]]
    assert types(clicks[6]) == ["PredictionStarted", "Prediction"]  # nothing moved
    started, outcome = answers[failed["id"]]
    assert outcome["data"]["status"] == "failed" and outcome["data"]["error"] == "a box is two corners"
    assert outcome["data"]["revision"] == outcome["data"]["base"] == started["data"]["base"]
    assert types(clicks[8]) == ["PredictionStarted", "OutputUpdate", "Prediction"]  # the session went on
    assert types(removed) == ["OutputRemoved", "Object"] and types(revert) == [
        "OutputDescription",
        "OutputUpdate",
        "Revert",
    ]
    assert types(resync) == ["OutputUpdate", "Resync"]  # within the history: one box holding both that moved
    assert types(clicks[-1]) == ["OutputRemoved", "OutputRemoved", "Image"] and not held(store.store)
    assert again == answers[clicks[3]["id"]] and runner.runs == runs  # its whole answer, not run again
    said = [message for sent in clicks for message in answers[sent["id"]]]
    assert not [message for message in said if message.get("path", "").endswith("/outputs/State")]
    _check_said(opened + said, tmp_path / "out")

    journal = read_journal(tmp_path / "out" / JOURNAL)
    predictions = [e for e in journal if e["type"] == "Prediction" and e["data"]["status"] == "completed"]
    built = rebuild(journal, tmp_path / "out", {prediction["data"]["cause"] for prediction in predictions})
    for prediction in predictions:  # the client's copy, from the events alone, after each one
        copy, dense_output = built[prediction["data"]["cause"]]["Mask"], written[prediction["data"]["cause"]]
        dense_output = dense_output["data"]["outputs"]["Mask"]
        expected = image_to_data(sitk.ReadImage(str(tmp_path / "dense" / dense_output["path"])))
        assert _differ(copy, expected) == {"identical": True}
        assert content_hash(*copy) == dense_output["hash"]
        assert tiled_hash(*copy) == prediction["data"]["outputs"]["Mask"]["hash"]
    assert len(predictions) == 9
    gone = tmp_path / "out" / answers[clicks[2]["id"]][1]["data"]["path"]
    gone.rename(gone.with_suffix(".away"))  # a file a client let go of: that output unread until it is made anew
    assert isinstance(rebuild(journal, tmp_path / "out", {clicks[2]["id"]})[clicks[2]["id"]]["Mask"], str)
    gone.with_suffix(".away").rename(gone)

    missed: dict = {}  # a client that missed the last two predictions' events, then asked for a Resync
    for message in said[: said.index(answers[resync["id"]][0])]:
        if message.get("data", {}).get("cause") not in (missing["id"], last["id"]):
            apply(missed, message, tmp_path / "out")
    last_written = written[last["id"]]["data"]["outputs"]["Mask"]["path"]
    expected = image_to_data(sitk.ReadImage(str(tmp_path / "dense" / last_written)))
    assert _differ(missed["/images/i/objects/o/outputs/Mask"], expected)["dice"] < 1  # behind
    for message in answers[resync["id"]]:
        apply(missed, message, tmp_path / "out")
    hashes = answers[resync["id"]][-1]["data"]["outputs"]
    assert set(hashes) == set(missed) and all(tiled_hash(*missed[path]) == hashes[path] for path in hashes)
    assert _differ(missed["/images/i/objects/o/outputs/Mask"], expected) == {"identical": True}

    monkeypatch.setattr(interactive, "LocalRunner", lambda name, gpu, options, output: _Boxes(tmp_path))
    for folder in ("out", "dense"):
        report = replay(tmp_path / folder / JOURNAL, tmp_path / f"replay-{folder}", [])
        outcomes = [row["outcome"] for row in report["predictions"]]
        assert outcomes.count("identical") == 9 and outcomes.count("error") == (folder == "out"), report


def test_an_incremental_session_on_a_server_says_what_one_run_here_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The clicks of an incremental session, to an app run here and to one on a server (a RemoteRunner, the server's
    route asking its worker with ``every``): the same events after each, the same hashes, the client's copy the same
    bit for bit, built from the files fetched; a prediction's records fetched too. A file not fetched fails the
    prediction here; an answer lost is set right by a Resync."""
    import contextlib
    import io
    from types import SimpleNamespace
    from urllib.parse import unquote

    from konfai import RemoteServer
    from konfai_apps.interactive import RemoteRunner, _differ, ask, rebuild

    monkeypatch.chdir(tmp_path)
    sitk.WriteImage(sitk.Image([12, 10, 6], sitk.sitkFloat32), str(tmp_path / "image.mha"))
    worker = Events(_Boxes(tmp_path), tmp_path / "server")  # the server's session: its worker, its answers kept

    class Pipe:  # the worker's standard input and output
        def __init__(self) -> None:
            self.lines: list[str] = []

        def write(self, line: str) -> None:
            with contextlib.redirect_stdout(io.StringIO()) as said:
                worker.handle(line)
            self.lines += said.getvalue().splitlines(keepends=True)

        def flush(self) -> None:
            pass

        def __iter__(self):
            while self.lines:
                yield self.lines.pop(0)

    uploads, pipe, failing, lost = tmp_path / "uploads", Pipe(), [], []

    def call(method: str, path: str, timeout: float, **kwargs) -> SimpleNamespace:
        if path.endswith("/sessions"):
            with contextlib.redirect_stdout(io.StringIO()):
                body: object = {"session_id": "s", "session": worker.start()}
        elif "/files/" in path:
            if failing:
                raise RuntimeError(f"GET {path}: {failing.pop()}")
            return SimpleNamespace(content=(tmp_path / "server" / unquote(path.split("/files/", 1)[1])).read_bytes())
        elif path.endswith("/events"):
            fields = kwargs["data"].fields  # the body, streamed from the files
            sent = json.loads(next(value for key, value in fields if key == "event"))
            every = ("every", "true") in fields
            for _, (name, handle) in (field for field in fields if field[0] == "files"):
                uploads.mkdir(exist_ok=True)
                (uploads / name).write_bytes(handle.read())
            if "uri" in sent["data"]:
                sent["data"]["uri"] = str(uploads / sent["data"]["uri"])
            body = ask(pipe, pipe, sent, [], every)
            if lost:  # taken there, its answer lost on the way
                raise RuntimeError(lost.pop())
        else:  # DELETE
            body = {}
        return SimpleNamespace(json=lambda: body)

    clicks = _clicks()
    journals = {}
    for folder in ("here", "remote"):
        runner = (
            _Boxes(tmp_path)
            if folder == "here"
            else RemoteRunner(RemoteServer("127.0.0.1", 1, None), "a", [], tmp_path / folder)
        )
        if folder == "remote":
            monkeypatch.setattr(runner, "_call", call)
        session = Events(runner, Path(folder))
        session.start(event("Session", "add", "/session", {"incremental": True}))
        answers: dict[str, list[dict]] = {}
        for sent in clicks:
            if sent["type"] == "Revert" and sent["data"]["to"] is None:
                sent["data"]["to"] = answers[clicks[9]["id"]][-1]["data"]["base"]
            if sent["type"] == "Resync" and sent["data"]["since"] is None:
                sent["data"]["since"] = answers[clicks[11]["id"]][-1]["data"]["base"]
            capsys.readouterr()
            session.handle(json.dumps(sent))
            answers[sent["id"]] = _said(capsys)
        session.close()
        journals[folder] = (read_journal(tmp_path / folder / JOURNAL), answers)

    def shown(message: dict) -> dict:  # what a client reads of an event: no id, time or file name
        data = {key: value for key, value in message.get("data", {}).items() if key not in ("path", "seconds", "uri")}
        return {"type": message.get("type"), "path": message.get("path", "").split("/predictions/")[0], **data}

    here, remote = (journals[folder][1] for folder in ("here", "remote"))
    assert [[shown(m) for m in here[sent["id"]]] for sent in clicks] == [
        [shown(m) for m in remote[sent["id"]]] for sent in clicks
    ]
    predictions = [e for e in journals["remote"][0] if e["type"] == "Prediction" and e["data"]["status"] == "completed"]
    causes = {prediction["data"]["cause"] for prediction in predictions}
    built = {folder: rebuild(journals[folder][0], tmp_path / folder, causes) for folder in ("here", "remote")}
    assert len(causes) == 9 and all(
        _differ(built["here"][cause]["Mask"], built["remote"][cause]["Mask"]) == {"identical": True} for cause in causes
    )
    assert all(
        (tmp_path / "remote" / "records" / f"{d}.yml").is_file() for d in predictions[0]["data"]["records"].values()
    )

    # A file not fetched: the prediction failed here, said so. An object's removal taken there, its answer lost: still
    # here, until a Resync past the history names every output there is.
    worker = Events(_Boxes(tmp_path, history_bytes=0), tmp_path / "server")
    runner = RemoteRunner(RemoteServer("127.0.0.1", 1, None), "a", [], tmp_path / "lossy")
    monkeypatch.setattr(runner, "_call", call)
    session, clicks = Events(runner, Path("lossy")), _clicks()
    session.start(event("Session", "add", "/session", {"incremental": True}))
    for sent in (clicks[0], clicks[1], clicks[5]):
        session.handle(json.dumps(sent))
    failing.append("500")
    session.handle(json.dumps(clicks[2]))
    journal = read_journal(tmp_path / "lossy" / JOURNAL)
    assert not [e for e in journal if e["type"] == "OutputUpdate" and e["data"]["cause"] == clicks[2]["id"]]
    with pytest.raises(RuntimeError, match="outside the session's folders"):  # a path the server names
        runner._fetch("../elsewhere.mha", runner.output / "../elsewhere.mha")
    lost.append("connection reset")
    session.handle(json.dumps(clicks[9]))
    capsys.readouterr()
    assert ("i", "o") in session.objects
    session.handle(json.dumps(event("Resync", "add", "/session", {"since": 0})))
    (resynced,) = _said(capsys)[-1:]
    said = [entry for entry in read_journal(tmp_path / "lossy" / JOURNAL) if entry["type"] == "Prediction"]
    assert said[-1]["data"]["status"] == "failed" and "500" in said[-1]["data"]["error"]
    assert list(resynced["data"]["outputs"]) == ["/images/i/objects/p/outputs/Mask"]
    assert session.objects == {("i", "p")}
    session.close()


def test_an_incremental_session_resyncs_whole_past_its_history_and_refuses_what_it_cannot_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Resync from before the history: every output whole. A Revert past it, a Resync or Revert to a dense session,
    an incremental Session that is not true or false: refused, nothing changed."""
    from konfai_apps.interactive import apply, tiled_hash

    monkeypatch.chdir(tmp_path)
    sitk.WriteImage(sitk.Image([12, 10, 6], sitk.sitkFloat32), str(tmp_path / "image.mha"))
    runner = _Boxes(tmp_path, history_bytes=0)  # the last revision alone
    session = Events(runner, Path("out"))
    session.start(event("Session", "add", "/session", {"incremental": True}))
    clicks = _clicks()
    for sent in clicks[:4]:
        session.handle(json.dumps(sent))
    resync = event("Resync", "add", "/session", {"since": 1})
    session.handle(json.dumps(resync))
    session.handle(json.dumps(event("Revert", "add", "/session", {"to": 1})))
    session.handle(json.dumps(event("Resync", "add", "/session", {"since": -1})))
    said = _said(capsys)
    answer = said[-5:-2]
    assert [message["type"] for message in answer] == ["OutputDescription", "OutputUpdate", "Resync"]
    assert answer[1]["data"]["box"] == [[0, 12], [0, 10], [0, 6]] and answer[-1]["data"]["revision"] == 3
    copy = image_to_data(sitk.ReadImage(str(tmp_path / "out" / answer[1]["data"]["path"])))
    assert tiled_hash(copy[0], Attribute(GEOMETRY)) == answer[-1]["data"]["outputs"]["/images/i/objects/o/outputs/Mask"]
    assert "goes back to revision 2" in said[-2]["reason"] and "since" in said[-1]["reason"]
    assert runner.store.revision == 3
    copies: dict = {}  # a client that holds p, then misses its removal, past the history by the time it resyncs
    o = "/images/i/objects/o"
    for message in said:
        apply(copies, message, tmp_path / "out")
    moved = {"inputs": [{"image": "i"}, {"points": [[6, 2, 1]], "kinds": ["positive"]}]}
    for sent in (clicks[5], event("Object", "remove", "/images/i/objects/p", {}), event("Object", "update", o, moved)):
        session.handle(json.dumps(sent))
    said = _said(capsys)
    for message in said[: said.index(next(m for m in said if m.get("type") == "OutputRemoved"))]:
        apply(copies, message, tmp_path / "out")
    assert "/images/i/objects/p/outputs/Mask" in copies
    assert runner.store.since(4) is None  # the removal (revision 5) is past the history
    session.handle(json.dumps(event("Resync", "add", "/session", {"since": 4})))
    said = _said(capsys)
    for message in said:
        apply(copies, message, tmp_path / "out")
    assert "OutputRemoved" not in [message["type"] for message in said]  # its inventory says it
    assert list(copies) == ["/images/i/objects/o/outputs/Mask"]
    session.handle(json.dumps(event("Session", "add", "/session", {"incremental": True})))
    session.handle(json.dumps(clicks[1]))  # an earlier session's event: taken afresh, not its old answer
    assert "no image" in _said(capsys)[-1]["reason"]
    session.close()

    dense = Events(_Boxes(tmp_path), Path("dense"))
    dense.start()
    dense.handle(json.dumps(event("Resync", "add", "/session", {"since": 0})))
    server = Events(_Runner(tmp_path), Path("server"))
    server.start()
    server.handle(json.dumps(clicks[0]))
    server.handle(json.dumps(event("Session", "add", "/session", {"incremental": "yes"})))
    said = _said(capsys)
    assert "incremental: true" in said[1]["reason"] and "true or false" in said[-1]["reason"]
    assert server.images and not server.incremental  # nothing reset
    dense.close()
    server.close()


def test_a_session_reads_an_input_from_the_output_it_holds_and_shares_one_default_by_shape(tmp_path: Path) -> None:
    """``from_output``: an optional input the case's output in the store stands for, once it holds one; until then
    its default, made once for the image's shape and shared read-only."""
    import types

    from konfai.utils.dataset.memory_file import RevisedStore
    from konfai_apps import app as app_module

    store = RevisedStore(f":memory:groups-{uuid7()}")
    session = app_module.AppSession.__new__(app_module.AppSession)
    session._core = types.SimpleNamespace(from_output={"Volume_1": "Mask"}, store=store)
    session._declared = {
        "Image": types.SimpleNamespace(required=True, default=None),
        "Previous": types.SimpleNamespace(required=False, default="zeros"),
    }
    session._name = "demo"
    session._needs, session._defaults, session._caller_dir = {}, {}, str(tmp_path)
    image = (np.ones((1, 3, 4, 5), np.float32), Attribute({"ImageToken": "t"}))
    session._held = lambda item: item  # type: ignore[method-assign]
    first, again = session._groups([image], "c"), session._groups([image], "d")
    assert first["Volume_1"][0] is again["Volume_1"][0] and not first["Volume_1"][0].flags.writeable
    assert first["Volume_1"][0].shape == (1, 3, 4, 5) and "ImageToken" not in first["Volume_1"][1]
    store.commit(0, [("Mask", "c", None, np.ones((1, 3, 4, 5), np.uint8), Attribute())])
    assert "Volume_1" not in session._groups([image], "c") and "Volume_1" in session._groups([image], "d")


def test_a_session_reads_a_transform_file_as_infer_stages_it(tmp_path: Path) -> None:
    """A transform input (a ``.tfm``, a ``.h5`` no image reader takes) is read through the transform backend, as
    infer's staging reads it, not refused by the image reader."""
    from konfai.utils.dataset import Dataset
    from konfai_apps import app as app_module

    transform = sitk.Euler3DTransform((1.0, 2.0, 3.0), 0.1, 0.2, 0.3, (4.0, 5.0, 6.0))
    session = app_module.AppSession.__new__(app_module.AppSession)
    session._caller_dir, session._level = str(tmp_path), 0
    for case, suffix in (("P000", "tfm"), ("P001", "h5")):  # a case each: the read pool may hold the .h5 open
        (tmp_path / case).mkdir()
        sitk.WriteTransform(transform, str(tmp_path / case / f"Rigid.{suffix}"))
        staged = Dataset(str(tmp_path), "itktransform").read_data("Rigid", case)
        held = session.image(tmp_path / case / f"Rigid.{suffix}")
        assert np.array_equal(held.data, staged[0]), suffix


def _writing_session(folder: Path, file_format: str) -> tuple:
    """A session whose every prediction is the same ``seg``, written in ``folder/Out`` as ``file_format``; with the
    values and the header it writes."""
    import threading
    import types

    from konfai_apps.app import AppSession

    values, image = np.ones((1, 2, 3, 4), np.uint8), {"Origin": np.zeros(3), "Spacing": np.ones(3)}
    image["Direction"] = np.eye(3).ravel()
    session = AppSession.__new__(AppSession)
    session._core = types.SimpleNamespace(run=lambda held: {case: {"seg": (values, Attribute(image))} for case in held})
    session._written, session._caller_dir, session.incremental = {"seg": ("Out", file_format)}, str(folder), False
    session._predicting, session._closed = threading.Lock(), False
    session._groups = lambda inputs, case: {}  # type: ignore[method-assign]
    return session, values, image


def test_a_session_s_write_names_its_own_file_and_publishes_before_another_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``write``: the file of its group in its format, never ``seg.v1.mha`` or ``seg.nii.gz`` beside it, whatever
    order the folder lists them in; and the case written and hashed before the session takes another prediction."""
    import threading

    from konfai.utils.dataset import Dataset
    from konfai_apps.errors import AppRepositoryError

    session, values, image = _writing_session(tmp_path, "mha")
    glob = Path.glob
    monkeypatch.setattr(Path, "glob", lambda self, pattern, **kw: sorted(glob(self, pattern, **kw), reverse=True))
    (tmp_path / "Out" / "c").mkdir(parents=True)
    (tmp_path / "Out" / "c" / "seg.v1.mha").write_bytes(b"an older one")
    sitk.WriteImage(sitk.Image([4, 3, 2], sitk.sitkUInt8), str(tmp_path / "Out" / "c" / "seg.nii.gz"))  # another run's
    Dataset(str(tmp_path / "Out"), "omezarr").write("prob", "c", values, Attribute(image))
    assert session.write({"c": []}, Path("."))["c"]["seg"][0] == tmp_path / "Out" / "c" / "seg.mha"

    inside, go, write = threading.Event(), threading.Event(), Dataset.write

    def held(*args: object, **kwargs: object) -> None:
        if not inside.is_set():
            inside.set()
            assert go.wait(10)
        write(*args, **kwargs)

    monkeypatch.setattr(Dataset, "write", held)
    first = threading.Thread(target=session.write, args=({"d": []}, Path(".")))
    first.start()
    try:
        assert inside.wait(10)
        with pytest.raises(AppRepositoryError, match="already predicting"):
            session.write({"d": []}, Path("."))
    finally:
        go.set()
        first.join(10)


@pytest.mark.parametrize(
    ("asked", "file"),
    [("mha.gz", "seg.mha"), ("nrrd.gz", "seg.nrrd"), ("nii.gz", "seg.nii.gz"), ("zarr", "seg.ome.zarr")],
)
def test_a_session_s_write_names_the_file_of_a_format_spelled_otherwise(tmp_path: Path, asked: str, file: str) -> None:
    session, _, _ = _writing_session(tmp_path, asked)
    assert session.write({"c": []}, Path("."))["c"]["seg"][0] == tmp_path / "Out" / "c" / file


def test_a_dense_session_keeps_each_objects_state_under_its_own_case_until_it_goes(tmp_path: Path) -> None:
    """A dense session of an app that keeps a state (``from_output``): each object predicts under a case of its own,
    the same from one prediction to the next; its state goes with it, and every one with its image."""
    import types

    from konfai.utils.dataset import memory_file
    from konfai_apps.interactive import LocalRunner

    store = memory_file.RevisedStore(f":memory:dense-{uuid7()}")
    written: list[str] = []

    def write(cases: dict, folder: Path) -> dict:
        (case,) = cases
        written.append(case)
        store.commit(store.revision, [("State", case, None, np.ones((1, 2, 2, 2), np.uint8), Attribute())])
        return {case: {}}

    runner = LocalRunner.__new__(LocalRunner)
    runner.output, runner.held, runner.cases, runner.incremental = tmp_path / "out", {}, {}, False
    runner.open = lambda: {"app": {"app": "fake"}}  # type: ignore[method-assign]
    runner.session = types.SimpleNamespace(
        store=store, records=[], write=write, image=lambda path: types.SimpleNamespace(data=np.zeros(1), attributes={})
    )
    sitk.WriteImage(sitk.Image([4, 4, 4], sitk.sitkFloat32), str(tmp_path / "image.mha"))
    session = Events(runner, tmp_path / "out")
    session.start()

    def held() -> list[str]:
        return sorted(memory_file.held(store.store))

    session.handle(json.dumps(event("Image", "add", "/images/i", {"uri": str(tmp_path / "image.mha")})))
    for path in ("/images/i/objects/o", "/images/i/objects/p", "/images/i/objects/o"):
        kind = "update" if path in runner.cases else "add"
        session.handle(json.dumps(event("Object", kind, path, {"inputs": [{"image": "i"}]})))
    assert written == ["O0000", "O0001", "O0000"] and held() == ["State/O0000", "State/O0001"]
    session.handle(json.dumps(event("Object", "remove", "/images/i/objects/o", {})))
    assert held() == ["State/O0001"]
    session.handle(json.dumps(event("Image", "remove", "/images/i", {})))
    assert held() == []


def test_a_revision_the_session_could_not_say_is_told_with_its_revision_and_a_resync_brings_the_client_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file not written once the store holds a prediction or a Revert: the Prediction fails, the Revert is told its
    error, both with the store's revision, not refused; the outputs' tiles are computed again, and a Resync gives the
    client the store's outputs and their hashes."""
    from konfai.utils.dataset.memory_file import take
    from konfai_apps.interactive import apply, tiled_hash

    monkeypatch.chdir(tmp_path)
    sitk.WriteImage(sitk.Image([12, 10, 6], sitk.sitkFloat32), str(tmp_path / "image.mha"))
    runner = _Boxes(tmp_path)
    session = Events(runner, Path("out"))
    session.start(event("Session", "add", "/session", {"incremental": True}))
    clicks = _clicks()
    for sent in clicks[:2]:
        session.handle(json.dumps(sent))
    copies: dict = {}
    for message in _said(capsys):
        apply(copies, message, tmp_path / "out")
    written = sitk.WriteImage

    def unwritten(*args: object) -> None:
        raise OSError("No space left on device")

    def level(since: int) -> None:
        session.handle(json.dumps(event("Resync", "add", "/session", {"since": since})))
        said = _said(capsys)
        for message in said:
            apply(copies, message, tmp_path / "out")
        values, _ = take(runner.store.store, "Mask", "O0000")
        assert np.array_equal(copies["/images/i/objects/o/outputs/Mask"][0], values)
        digest = tiled_hash(*copies["/images/i/objects/o/outputs/Mask"])
        assert said[-1]["data"]["outputs"] == {"/images/i/objects/o/outputs/Mask": digest}

    monkeypatch.setattr(sitk, "WriteImage", unwritten)
    session.handle(json.dumps(clicks[2]))
    failed = _said(capsys)[-1]["data"]
    assert failed["status"] == "failed" and "No space" in failed["error"] and failed["revision"] == 2
    monkeypatch.setattr(sitk, "WriteImage", written)
    level(1)
    monkeypatch.setattr(sitk, "WriteImage", unwritten)
    session.handle(json.dumps(event("Revert", "add", "/session", {"to": 1})))
    (told,) = _said(capsys)
    assert told["type"] == "Revert" and told["data"]["revision"] == 3 and "No space" in told["data"]["error"]
    monkeypatch.setattr(sitk, "WriteImage", written)
    level(2)
    session.close()


def test_a_relayed_event_whose_file_did_not_come_says_none_of_its_output_events(tmp_path: Path) -> None:
    """An incremental session's update whose file the client could not fetch: neither it nor the output's new
    description is said (applied, a description makes the output anew, of zeros); the answer says why."""
    from konfai_apps.interactive import RemoteRunner

    def gone(path: str, target: Path) -> Path:
        raise RuntimeError("gone")

    output = "/images/i/objects/o/outputs/Mask"
    said = [
        event("OutputDescription", "add", output, {}),
        event("OutputUpdate", "update", output, {"path": "Mask.mha"}),
        event("Prediction", "add", "/images/i/objects/o/predictions/p", {"outputs": {}}),
    ]
    runner = RemoteRunner.__new__(RemoteRunner)
    runner.output, runner._send, runner._fetch = tmp_path, lambda *args, **kwargs: said, gone  # type: ignore[method-assign]

    relayed = runner.relay(event("Object", "add", "/images/i/objects/o", {"inputs": [{"image": "i"}]}))

    assert [entry["type"] for entry in relayed] == ["Prediction"] and relayed[-1]["data"]["error"] == "gone"
