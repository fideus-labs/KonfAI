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

"""An incremental prediction session writes each run's output as the boxes where it moved from the run before.

One prompt after another (the object moved, shrunk, grown, gone, back), the store an incremental session keeps must
hold, run after run, exactly what a session finalizing every case whole holds: the region route, which computes only
the tiles of the output that read the window of a ``Crop`` with ``fill`` (this run's and the base's), and the dense
route, which compares the whole output with its base, are both held to it bit for bit. A chain the region route cannot
take is finalized whole, and says so once.
"""

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

sitk = pytest.importorskip("SimpleITK")

from konfai import api  # noqa: E402
from konfai.data.transform import Argmax, Crop, KeepLargestComponent, Mask, Resample  # noqa: E402
from konfai.predictor import OutputDataset  # noqa: E402
from konfai.utils.dataset.attribute import image_to_data  # noqa: E402
from konfai.utils.dataset.memory_file import points_entry  # noqa: E402
from test_api import _session_tree  # noqa: E402

GRID = (8, 32, 32)  # array order


ORIGIN = (5.0, -3.0, 1.5)
SPACING = (0.8, 1.0, 2.0)


def _image(values: np.ndarray, origin: tuple[float, ...] = ORIGIN) -> tuple[np.ndarray, object]:
    image = sitk.GetImageFromArray(values)
    image.SetSpacing(SPACING)
    image.SetOrigin(origin)
    return image_to_data(image)


def _seed(box: tuple[tuple[int, int], ...] | None) -> np.ndarray:
    seed = np.zeros(GRID, np.uint8)
    if box is not None:
        seed[tuple(slice(*side) for side in box)] = 1
    return seed


# The object, run after run: placed, moved, shrunk, grown, gone, back.
OBJECTS = [
    ((2, 4), (4, 10), (4, 10)),
    ((2, 4), (14, 20), (16, 22)),
    ((3, 4), (15, 18), (17, 20)),
    ((1, 6), (10, 24), (12, 28)),
    None,
    ((4, 7), (2, 6), (25, 30)),
]

# A click, run after run (array order, voxels of the grid): moved, then moved again, then back.
CLICKS = [(3, 6, 7), (4, 20, 22), (3, 12, 26), (3, 6, 7)]


def _window(source: str = "SEED") -> Crop:
    return Crop(source=source, fill=0.0, empty="fill")


def _click(shape: list[int]) -> Crop:
    return Crop(shape=shape, points="PROMPTS", fill=0.0)


# name: (CT chain, output overrides, test-time copies, prompts, the dense fallback it reports, if any)
CHAINS = {
    "crop": ([_window()], {}, False, "seed", None),
    "crop, labels": ([_window()], {"after_reduction_transforms": [Argmax(0)]}, False, "seed", None),
    "crop, test-time flips": ([_window()], {}, True, "seed", None),
    "click": ([_click([4, 8, 8])], {}, False, "click", None),
    "resample, click": ([Resample([1.6, 1.5, 2.0]), _click([4, 8, 8])], {}, False, "click", None),
    "click, resample": ([_click([4, 16, 16]), Resample([1.6, 2.0, 2.0])], {}, False, "click", None),
    "no window": ([], {}, False, "seed", "no stage of its way back declares a window"),
    "click, edge": ([Crop(shape=[4, 8, 8], points="PROMPTS")], {}, False, "click", "no stage of its way back"),
    "window, then a stage reading the whole volume": (
        [_window()],
        {"after_reduction_transforms": [Argmax(0)], "final_transforms": [KeepLargestComponent()]},
        False,
        "seed",
        "its region pipe could not be planned",
    ),
    "window, then a stage reading another group": (
        [_window()],
        {"final_transforms": [Mask("BODY")]},
        False,
        "seed",
        "Mask, after its window, reads more than its input",
    ),
}


def _cases(kind: str, run: int, ct: np.ndarray, origin: tuple[float, ...] = ORIGIN) -> dict:
    if kind == "seed":
        seed = _seed(OBJECTS[run])
        body = np.zeros(GRID, np.uint8)
        body[:, run : 20 + run, :] = 1  # moves with every run, far from the window too
        _, attributes = _image(body, origin)
        return {
            "P000": {
                "CT": _image(ct + 3 * seed, origin),  # the object in the image too: a chain with no window sees it move
                "SEED": _image(seed, origin),
                "BODY": (np.stack([body, body]), attributes),  # on each channel of the output
            }
        }
    point = np.array(origin) + np.array(SPACING) * np.array(CLICKS[run][::-1], float)  # x, y, z: identity direction
    return {"P000": {"CT": _image(ct, origin), "PROMPTS": points_entry(point[None], ["positive"])}}


def _tree(token: str, chain: list, overrides: dict, flips: bool) -> dict:
    tree = _session_tree(token, {"CT": chain})
    output = tree["Predictor"]["outputs_dataset"]["Model"]["OutputDataset"]
    for key, stages in overrides.items():
        output[key] = api._chain_tree(stages, api._STAGE_MODULES, key)
    if flips:
        tree["Predictor"]["Dataset"]["augmentations"] = {
            "DataAugmentation_0": {"nb": 2, "data_augmentations": {"Flip": {"f_prob": [0.0, 0.5, 0.5]}}}
        }
    return tree


@pytest.fixture
def region(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[bool]:
    """Whether each case took the region route; tiles of 4 voxels, so that a support is a part of these grids."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KONFAI_INLINE_SINGLE_RANK", "0")
    monkeypatch.setattr(OutputDataset, "_SUPPORT_TILE", 4)
    taken: list[bool] = []
    finalize = OutputDataset._finalize_region
    monkeypatch.setattr(
        OutputDataset, "_finalize_region", lambda self, *args: (taken.append(finalize(self, *args)), taken[-1])[1]
    )
    return taken


def _apply(copy: tuple | None, writes: list) -> tuple | None:
    """A client's copy of an output, ``(values, attributes)``, after a run's writes: what the client holds is its own."""
    for _, _, box, values, attributes in writes:
        if box is None:
            copy = None if values is None else (np.array(values), attributes)
        else:
            copy[0][(..., *box)] = values  # type: ignore[index]
    return copy


def _replay(tmp_path: Path, chain: list, overrides: dict, flips: bool, runs: list[dict]) -> list[tuple[list, object]]:
    """Run ``runs`` in a session finalizing every case whole, then in an incremental one, a client's copy built from
    nothing but what each run returns held to the first's outputs after each run, and each box it wrote within the
    box of the voxels that moved; each incremental run's writes, and the support it kept."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3, padding=1))
    found = []
    with api._registered_live_model(model) as token:
        checkpoint = api._live_checkpoint(model, tmp_path)
        tree = _tree(token, chain, overrides, flips)
        with api.PredictionSession([checkpoint], copy.deepcopy(tree), predictions_dir=tmp_path / "Dense") as session:
            dense = [session.run(cases)["P000"]["PRED"] for cases in runs]
        with api.PredictionSession(
            [checkpoint], tree, predictions_dir=tmp_path / "Incremental", incremental=True, quiet=False
        ) as session:
            client = None
            for run, cases in enumerate(runs):
                writes = session.run(cases)
                client = _apply(client, writes)
                assert client is not None, run
                values, attributes = client
                assert values.dtype == dense[run][0].dtype, run
                np.testing.assert_array_equal(values, dense[run][0], err_msg=f"run {run}")
                assert dict(attributes) == dict(dense[run][1]), run
                boxes = [box for _, _, box, _, _ in writes]
                assert sorted(map(repr, boxes)) == sorted(repr(box) for _, _, box in session.store.since(run)), run
                if run:
                    moved = np.argwhere((dense[run][0] != dense[run - 1][0]).any(0))
                    assert moved.size, f"nothing moved at run {run}: no test"
                    low, high = moved.min(0), moved.max(0) + 1
                    for box in boxes:
                        assert box is None or all(
                            lo <= side.start and side.stop <= hi for side, lo, hi in zip(box, low, high, strict=True)
                        ), f"run {run} wrote {box}, where nothing moved"
                kept = session._supports.get(("PRED", "P000"))
                found.append((boxes, kept and kept[1][0]))
    return found


@pytest.mark.parametrize("chain", list(CHAINS))
def test_each_revision_holds_what_a_whole_finalize_writes(
    tmp_path: Path, region: list[bool], capsys: pytest.CaptureFixture[str], chain: str
) -> None:
    transforms, overrides, flips, kind, fallback = CHAINS[chain]
    ct = np.random.default_rng(7).normal(0.0, 1.0, GRID).astype(np.float32)
    runs = [_cases(kind, run, ct) for run in range(len(OBJECTS) if kind == "seed" else len(CLICKS))]
    found = _replay(tmp_path, transforms, overrides, flips, runs)
    assert found[0][0] == [None]  # no base: written whole
    for run, (boxes, support) in enumerate(found[1:], 1):
        assert boxes and None not in boxes, f"run {run} wrote its output whole"
        if fallback is None:  # the tiles the window reaches: a part of the grid
            assert support is not None and np.prod([side.stop - side.start for side in support]) < np.prod(GRID)
    said = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[KonfAI] incremental:")]
    if fallback is None:
        assert region == [False] + [True] * (len(runs) - 1), "a run after the first left the region route"
        assert len(said) == 1 and "no revision written from this window" in said[0], said
    else:
        assert not any(region)
        assert len(said) == 1 and fallback in said[0], said


def test_a_network_s_answer_as_a_box_of_its_case_is_the_window(tmp_path: Path, region: list[bool]) -> None:
    # No Crop in the chain: the network answers with the object's box and records it (``box_fill``), and that box is
    # the window the region route writes around, run after run, the object gone (a corner of zeros) included.
    from test_prompted import BOXED, boxed_tree

    (tmp_path / "boxed_net.py").write_text(BOXED)
    tree = boxed_tree([0, 0, 0])
    with api.PredictionSession([], tree, predictions_dir=tmp_path / "S", incremental=True) as session:
        client = None
        for run, placed in enumerate(OBJECTS):
            writes = session.run({"P000": {"IMAGE": _image(5.0 * _seed(placed).astype(np.float32))}})
            assert run == 0 or all(box is not None for _, _, box, _, _ in writes), f"run {run} wrote its output whole"
            client = _apply(client, writes)
            assert client is not None and client[0].dtype == np.uint8, run
            np.testing.assert_array_equal(client[0][0], _seed(placed), err_msg=f"run {run}")
            np.testing.assert_array_equal(session.store.read("PRED", "P000")[0], client[0], err_msg=f"run {run}")
    assert region == [False] + [True] * (len(OBJECTS) - 1)


def test_a_case_whose_grid_moved_is_written_whole(tmp_path: Path, region: list[bool]) -> None:
    # The same prompts on an image moved in space: the output's header is not its base's, and neither is what the
    # image outside the window rests on. The run is written whole, and the next one starts from it.
    ct = np.random.default_rng(7).normal(0.0, 1.0, GRID).astype(np.float32)
    moved = (9.0, -1.0, 0.5)
    runs = [_cases("seed", 0, ct), _cases("seed", 1, ct, moved), _cases("seed", 2, ct, moved)]
    found = _replay(tmp_path, [_window()], {}, False, runs)
    assert [boxes == [None] for boxes, _ in found] == [True, True, False]
    assert region == [False, False, True]


def test_a_support_written_over_since_its_run_is_not_one(tmp_path: Path, region: list[bool]) -> None:
    # A revert writes the entry back: its support is the reverted revision's no more, and the next run starts from the
    # entry as it stands, finalized whole and compared, then from the support that run wrote.
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3, padding=1))
    ct = np.random.default_rng(7).normal(0.0, 1.0, GRID).astype(np.float32)
    with api._registered_live_model(model) as token:
        checkpoint = api._live_checkpoint(model, tmp_path)
        tree = _tree(token, [_window()], {}, False)
        with api.PredictionSession([checkpoint], tree, predictions_dir=tmp_path / "S", incremental=True) as session:
            first = session.run(_cases("seed", 0, ct))[0][3]
            session.run(_cases("seed", 1, ct))
            session.store.revert(1)
            np.testing.assert_array_equal(session.store.read("PRED", "P000")[0], first)
            session.run(_cases("seed", 2, ct))
            third = session.store.read("PRED", "P000")[0]
            session.run(_cases("seed", 1, ct))
            session.run(_cases("seed", 2, ct))
            np.testing.assert_array_equal(session.store.read("PRED", "P000")[0], third)
    assert region == [False, True, False, True, True]


def test_a_box_goes_into_the_store_in_place_unless_its_entry_was_read(tmp_path: Path, region: list[bool]) -> None:
    # A run hands its writes, not the store's array: the boxes of the next run go into that array, no copy of the
    # entry. The array a run writes whole is the caller's too, read-only, and the array a reader read stays the
    # revision it read: a box over either goes into a copy, once.
    from konfai.utils.dataset.memory_file import take

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3, padding=1))
    ct = np.random.default_rng(7).normal(0.0, 1.0, GRID).astype(np.float32)
    with api._registered_live_model(model) as token:
        checkpoint = api._live_checkpoint(model, tmp_path)
        tree = _tree(token, [_window()], {}, False)
        with api.PredictionSession([checkpoint], tree, predictions_dir=tmp_path / "S", incremental=True) as session:
            whole = session.run(_cases("seed", 0, ct))[0][3]
            kept = whole.copy()
            session.run(_cases("seed", 1, ct))
            entry = take(session.store.store, "PRED", "P000")[0]
            assert entry is not whole and entry.flags.writeable
            for run in (2, 3):
                writes = session.run(_cases("seed", run, ct))
                assert writes and all(box is not None for _, _, box, _, _ in writes), run
                assert take(session.store.store, "PRED", "P000")[0] is entry, f"run {run} copied the entry"
            read = session.store.read("PRED", "P000")[0]
            held = read.copy()
            session.run(_cases("seed", 5, ct))
            assert take(session.store.store, "PRED", "P000")[0] is not read
            np.testing.assert_array_equal(read, held)
            np.testing.assert_array_equal(whole, kept)
    assert region == [False, True, True, True, True]


def test_a_box_is_where_the_bits_moved() -> None:
    # Compared bit for bit, whatever the width of an element: -0 is not 0, and a NaN is the NaN it was.
    from konfai.predictor.output import _changed

    for dtype in (np.float32, np.complex128):
        old = np.zeros((2, 3, 4, 5), dtype)
        old[1, 2, 3, 4] = np.nan
        new = old.copy()
        assert _changed(old, new) is None, dtype
        new[0, 1, 2, 3] = -0.0
        assert _changed(old[:, :, 1:], new[:, :, 1:]) == (slice(1, 2), slice(1, 2), slice(3, 4)), dtype


def test_a_box_spans_the_rows_compared_apart() -> None:
    from konfai.predictor.output import _COMPARED_ROWS, _changed

    old = np.zeros((1, 3 * _COMPARED_ROWS + 1, 4, 5), np.uint8)
    new = old.copy()
    new[0, 1, 2, 3] = new[0, -1, 0, 1] = 1
    assert _changed(old, new) == (slice(1, 3 * _COMPARED_ROWS + 1), slice(0, 3), slice(1, 4))


def test_an_input_from_an_output_reads_the_store_without_a_copy_and_a_state_is_kept_not_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The window is cut around PREV, with a margin, an input whose ``from_output`` is PRED: the mask grows run after
    # run. A case handed no PREV reads its PRED as the store holds it, the store's array itself, and gives what handing
    # that mask gives. PRED a state, the runs return nothing of it, and the store keeps it all the same.
    from konfai.utils.dataset import memory_file

    monkeypatch.chdir(tmp_path)
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 1))
    with torch.no_grad():  # channel 1 wins where the image is bright
        model[0].weight.copy_(torch.tensor([0.0, 1.0]).view(2, 1, 1, 1))
        model[0].bias.zero_()
    ct = np.full(GRID, -1.0, np.float32)
    ct[:, 4:28, 4:28] = 1.0
    seed = _image(_seed(OBJECTS[0]))
    shared: list[tuple[str, np.ndarray]] = []
    put = memory_file.put

    def recording(*args: object, **kwargs: object) -> None:
        if kwargs.get("shared"):
            shared.append((str(args[1]), args[3]))  # type: ignore[arg-type]
        put(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(memory_file, "put", recording)
    window = [Crop(source="PREV", fill=0.0, empty="fill", margin_mm=2.0)]
    with api._registered_live_model(model) as token:
        checkpoint = api._live_checkpoint(model, tmp_path)
        tree = _tree(token, window, {"after_reduction_transforms": [Argmax(0)]}, False)
        chain = api._chain_tree(window, api._STAGE_MODULES, "transforms.PREV")  # read on the CT's patch grid
        tree["Predictor"]["Dataset"]["groups_src"]["PREV"] = {
            "groups_dest": {"PREV": {"transforms": chain, "patch_transforms": None, "is_input": False}},
            "from_output": "PRED",
        }
        with api.PredictionSession([checkpoint], copy.deepcopy(tree), predictions_dir=tmp_path / "Handed") as session:
            first = session.run({"P000": {"CT": _image(ct), "PREV": seed}})["P000"]["PRED"]
            second = session.run({"P000": {"CT": _image(ct), "PREV": first}})["P000"]["PRED"]
        assert first[0].sum() < second[0].sum(), "PREV changes nothing: no test"
        tree["Predictor"]["outputs_dataset"]["Model"]["OutputDataset"]["state"] = True
        with api.PredictionSession([checkpoint], tree, predictions_dir=tmp_path / "Read", incremental=True) as session:
            assert session.run({"P000": {"CT": _image(ct), "PREV": seed}}) == []
            assert session.states == frozenset({"PRED"}) and session.from_output == {"PREV": "PRED"}
            kept = memory_file.take(session.store.store, "PRED", "P000")[0]
            assert session.run({"P000": {"CT": _image(ct)}}) == []
            assert [(group, array is kept) for group, array in shared] == [("PREV", True)]
            np.testing.assert_array_equal(memory_file.take(session.store.store, "PRED", "P000")[0], second[0])


def test_an_input_from_an_output_the_session_holds_no_case_of_yet_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # LAST reads PRED, which no stage takes: a first run, the store holding no PRED yet, goes without it, as a case
    # that names no such input; the next reads it from the store.
    from konfai.predictor.output import OutputLayerDataset
    from konfai.utils.dataset import memory_file

    monkeypatch.chdir(tmp_path)
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 1))
    ct = np.full(GRID, -1.0, np.float32)
    ct[:, 4:28, 4:28] = 1.0
    with api._registered_live_model(model) as token:
        checkpoint = api._live_checkpoint(model, tmp_path)
        tree = _tree(token, [], {"after_reduction_transforms": [Argmax(0)]}, False)
        tree["Predictor"]["Dataset"]["groups_src"]["LAST"] = {"groups_dest": {}, "from_output": "PRED"}
        with api.PredictionSession([checkpoint], tree, predictions_dir=tmp_path / "Out", incremental=True) as session:
            runs = []
            for _ in range(2):
                session.run({"P000": {"CT": _image(ct)}})
                runs.append(np.array(memory_file.take(session.store.store, "PRED", "P000")[0]))
            assert session.from_output == {"LAST": "PRED"}
        tree["Predictor"]["Dataset"]["groups_src"]["LAST"]["groups_dest"] = {
            "LAST": {"transforms": None, "patch_transforms": None, "is_input": False}
        }
        with api.PredictionSession([checkpoint], tree, predictions_dir=tmp_path / "Dest", incremental=True) as session:
            with pytest.raises(Exception, match="Hand it on a case's first run"):  # loaded, not left out: said so
                session.run({"P000": {"CT": _image(ct)}})
    np.testing.assert_array_equal(runs[0], runs[1])
    assert OutputLayerDataset(state=True).state and not OutputLayerDataset().state  # a layer can be a state too
