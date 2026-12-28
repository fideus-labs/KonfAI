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

"""``Crop(source=...)``: the box of another group of the case, grown by a margin in mm."""

import gc
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

sitk = pytest.importorskip("SimpleITK")

from konfai import api  # noqa: E402
from konfai.data.patching import DatasetManager  # noqa: E402
from konfai.data.transform import (  # noqa: E402
    Canonical,
    Clip,
    Crop,
    Flip,
    KeepLargestComponent,
    Resample,
    Save,
    TensorCast,
    Transform,
    UnNormalize,
    Write,
)
from konfai.data.transform.ensemble import MEMBERS_ATTRIBUTE  # noqa: E402
from konfai.utils.dataset import DISPLACEMENT_FIELD_ATTRIBUTE, Attribute, Dataset  # noqa: E402
from konfai.utils.errors import PredictorError, TransformError  # noqa: E402

# The synthetic case of the fixture, in nibabel's (i, j, k) order: a label map and its CT on one grid.
SHAPE_IJK = (30, 36, 40)
BUDGET = "256MiB"  # the auto budget of a starved runner can fall to 0 B, which refuses the whole-volume route
ZOOMS = (0.8, 0.7, 1.25)  # 20 / float32(0.8) truncates to 24 voxels where float64 gives 25

# The boxes of the mask ``np.isin(labels, ...)`` (all non-zero for None) on that case, grown by
# ``int(m / float32(zoom))`` voxels per axis and clipped (half-open, (i, j, k)), computed outside KonfAI.
# Pasting ones back into zeros fills exactly the box's voxels.
MASK_BOXES = [
    ([3, 7], 20.0, [[0, 30], [0, 36], [0, 40]]),
    ([3, 7], 10.0, [[0, 30], [0, 34], [0, 33]]),
    ([9], 20.0, [[0, 27], [2, 36], [14, 40]]),
    ([3], 3.0, [[1, 12], [4, 24], [3, 14]]),
    (None, 0.0, [[1, 28], [2, 34], [5, 33]]),
]


def _labels_ijk() -> np.ndarray:
    labels = np.zeros(SHAPE_IJK, np.uint8)
    labels[4:9, 8:20, 5:12] = 3
    labels[10:28, 2:6, 20:25] = 7
    labels[1:3, 30:34, 30:33] = 9
    return labels


def _image(array_ijk: np.ndarray) -> "sitk.Image":
    image = sitk.GetImageFromArray(np.ascontiguousarray(array_ijk.transpose(2, 1, 0)))  # sitk reads (k, j, i)
    image.SetSpacing(ZOOMS)
    image.SetOrigin((12.5, -30.25, 7.0))
    image.SetDirection((-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0))  # RAS identity affine, in LPS
    return image


def _write_case(root: Path, stored: str) -> "sitk.Image":
    ct_ijk = (np.arange(np.prod(SHAPE_IJK)).reshape(SHAPE_IJK) % 1000 - 500).astype(np.int16)
    (root / "P000").mkdir(parents=True)
    ct = _image(ct_ijk)
    sitk.WriteImage(ct, str(root / "P000" / f"CT.{stored}"))
    sitk.WriteImage(_image(_labels_ijk()), str(root / "P000" / f"total.{stored}"))
    return ct


@pytest.mark.parametrize(("labels", "margin_mm", "box_ijk"), MASK_BOXES)
@pytest.mark.parametrize(("stored", "verdict"), [("mha", "STREAM"), ("mhd", "WHOLE-VOLUME")])
def test_crop_to_another_groups_box_grown_by_a_margin_in_mm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, labels, margin_mm, box_ijk, stored, verdict
) -> None:
    """Streamed or whole, the CT is cut to the box of the other group's labels grown by the margin,
    with ITK's ``RegionOfInterest`` header."""
    monkeypatch.chdir(tmp_path)
    ct = _write_case(tmp_path / "Raw", stored)
    crop = Crop(source="total", labels=labels, margin_mm=margin_mm, inverse=False)
    chains = {"CT": {"CT": [crop, Write(dataset=f"./Out:{stored}")]}}

    options: dict[str, Any] = {"transforms_dir": tmp_path / "T", "memory_budget": BUDGET, "quiet": True}
    plan = api.plan_transform("PLAN", f"./Raw:{stored}", chains, **options)
    assert [entry.verdict for entry in plan.entries] == [verdict]
    api.transform("CROP", f"./Raw:{stored}", chains, **options)

    expected = sitk.RegionOfInterest(ct, [b - a for a, b in box_ijk], [a for a, _ in box_ijk])
    written = sitk.ReadImage(str(tmp_path / "Out" / "P000" / f"CT.{stored}"))
    assert written.GetSize() == expected.GetSize()
    assert written.GetOrigin() == pytest.approx(expected.GetOrigin(), abs=1e-5)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(written), sitk.GetArrayFromImage(expected))


def test_a_source_on_another_grid_is_carried_through_physical_space(tmp_path: Path) -> None:
    """A mask at 2 mm whose origin is half a voxel off the CT's 1 mm grid: its box's outer faces, carried
    into the CT's index space, take the CT voxels whose centres they hold."""
    ct = sitk.GetImageFromArray(np.zeros((20, 22, 24), np.float32))
    mask = np.zeros((10, 11, 12), np.uint8)
    mask[1:3, 2:5, 3:6] = 1  # (z, y, x) indices 1..2, 2..4, 3..5
    total = sitk.GetImageFromArray(mask)
    total.SetSpacing((2.0, 2.0, 2.0))
    total.SetOrigin((0.5, 0.5, 0.5))  # centre n at 0.5 + 2n, faces 2n - 0.5 .. 2n + 1.5
    (tmp_path / "P000").mkdir()
    sitk.WriteImage(ct, str(tmp_path / "P000" / "CT.mha"))
    sitk.WriteImage(total, str(tmp_path / "P000" / "total.mha"))
    dataset = Dataset(tmp_path, "mha")
    _, attribute = dataset.read_data("CT", "P000")

    crop = Crop(source="total", margin_mm=2.0)
    crop.set_datasets([dataset])
    shape = crop.transform_shape("CT", "P000", [20, 22, 24], attribute)

    # Faces 1.5..5.5, 3.5..9.5, 5.5..11.5 hold the CT centres 2..5, 4..9, 6..11; 2 mm more each side.
    near = Crop._parse_box(attribute["box"])[:, 0]
    assert near.tolist() == [0, 2, 4]
    assert shape == [8, 10, 10]


def test_a_tilted_source_on_the_same_grid_keeps_its_box_index_for_index(tmp_path: Path) -> None:
    """A CT tilted 12.5 degrees, as MandibleCT Pat_2: a hull in the world between the two grids would grow the box."""
    angle = np.deg2rad(12.5)
    direction = (1.0, 0.0, 0.0, 0.0, np.cos(angle), -np.sin(angle), 0.0, np.sin(angle), np.cos(angle))
    mask = np.zeros((20, 40, 30), np.uint8)
    mask[5:9, 10:25, 8:12] = 1
    (tmp_path / "P000").mkdir()
    for name, array in (("CT", np.zeros(mask.shape, np.float32)), ("total", mask)):
        image = sitk.GetImageFromArray(array)
        image.SetDirection(direction)
        image.SetSpacing((0.5, 0.5, 2.0))
        sitk.WriteImage(image, str(tmp_path / "P000" / f"{name}.mha"))
    dataset = Dataset(tmp_path, "mha")
    _, attribute = dataset.read_data("CT", "P000")

    crop = Crop(source="total")
    crop.set_datasets([dataset])
    assert crop.transform_shape("CT", "P000", list(mask.shape), attribute) == [4, 15, 4]
    assert Crop._parse_box(attribute["box"])[:, 0].tolist() == [5, 10, 8]


def test_the_inverse_pastes_back_into_the_fill_and_the_stored_header(tmp_path: Path) -> None:
    """Forward then inverse: the case's own extent and header, the cropped values in place and the
    ``fill`` around them."""
    _write_case(tmp_path, "mha")
    dataset = Dataset(tmp_path, "mha")
    data, attribute = dataset.read_data("CT", "P000")
    stored = Attribute(attribute)
    crop = Crop(source="total", labels=[3], margin_mm=3.0, fill=0)
    crop.set_datasets([dataset])

    crop.transform_shape("CT", "P000", list(data.shape[1:]), attribute)
    out = crop("P000", torch.ones((1, *data.shape[1:]), dtype=torch.uint8), attribute)
    back = crop.inverse("P000", out, attribute)

    expected = np.zeros(data.shape, np.uint8)
    box_ijk = MASK_BOXES[3][2]
    expected[(slice(None), *(slice(a, b) for a, b in reversed(box_ijk)))] = 1
    np.testing.assert_array_equal(back.numpy(), expected)
    assert attribute == stored


def test_crop_source_refusals(tmp_path: Path) -> None:
    _write_case(tmp_path, "mha")
    dataset = Dataset(tmp_path, "mha")
    _, attribute = dataset.read_data("CT", "P000")
    with pytest.raises(TransformError, match="margin"):
        Crop(margin_mm=-1.0)
    missing = Crop(source="lungs")
    missing.set_datasets([dataset])
    with pytest.raises(TransformError, match="no dataset of the run holds it"):
        missing.transform_shape("CT", "P000", [40, 36, 30], Attribute(attribute))
    empty = Crop(source="total", labels=[42])
    empty.set_datasets([dataset])
    with pytest.raises(TransformError, match=r"no pixel holding one of the labels \[42\]\.\n.*empty: fill"):
        empty.transform_shape("CT", "P000", [40, 36, 30], Attribute(attribute))


@pytest.mark.parametrize("stored", ["mha", "mhd"])
def test_an_empty_crop_under_empty_fill_hands_on_the_near_corner_voxel_streamed_or_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: str
) -> None:
    """No voxel of the source holds a label: under ``empty: fill`` the stages after it get the box of the near
    corner voxel grown by the margin (16, 28 and 24 voxels along k, j, i), with the case's own header, on either
    route."""
    monkeypatch.chdir(tmp_path)
    ct = _write_case(tmp_path / "Raw", stored)
    crop = Crop(source="total", labels=[42], margin_mm=20.0, fill=0, empty="fill", inverse=False)
    chains = {"CT": {"CT": [crop, Write(dataset=f"./Out:{stored}")]}}
    api.transform("CROP", f"./Raw:{stored}", chains, transforms_dir=tmp_path / "T", memory_budget=BUDGET, quiet=True)

    written = sitk.ReadImage(str(tmp_path / "Out" / "P000" / f"CT.{stored}"))
    assert written.GetSize() == (25, 29, 17)
    assert written.GetOrigin() == pytest.approx(ct.GetOrigin(), abs=1e-5)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(written), sitk.GetArrayFromImage(ct)[:17, :29, :25])


def test_the_inverse_of_an_empty_crop_under_empty_fill_is_the_fill_on_the_whole_grid(tmp_path: Path) -> None:
    """An empty crop mask under ``empty: fill`` comes back as the fill on the CT's grid: the inverse drops what
    the stages after the Crop computed on its voxel."""
    _write_case(tmp_path, "mha")
    dataset = Dataset(tmp_path, "mha")
    data, attribute = dataset.read_data("CT", "P000")
    stored = Attribute(attribute)
    crop = Crop(source="total", labels=[42], margin_mm=20.0, fill=0, empty="fill")
    crop.set_datasets([dataset])

    assert crop.transform_shape("CT", "P000", list(data.shape[1:]), attribute) == [17, 29, 25]
    out = crop("P000", torch.from_numpy(data), attribute)
    np.testing.assert_array_equal(out.numpy(), data[:, :17, :29, :25])
    back = crop.inverse("P000", torch.full((2, 17, 29, 25), 7, dtype=torch.uint8), attribute)
    np.testing.assert_array_equal(back.numpy(), np.zeros((2, *data.shape[1:]), np.uint8))
    assert attribute == stored
    with pytest.raises(TransformError, match="needs fill to be a value"):
        Crop(source="total", empty="fill")
    with pytest.raises(TransformError, match="empty is refuse"):
        Crop(source="total", fill=0, empty="zeros")


@pytest.mark.parametrize("stored", ["mha", "mhd"])
def test_an_empty_crop_under_empty_keep_is_the_whole_volume_streamed_or_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: str
) -> None:
    """No pixel of the source holds a label: under ``empty: keep`` nothing is cropped, on either route, and the
    inverse gives back what it is handed."""
    monkeypatch.chdir(tmp_path)
    ct = _write_case(tmp_path / "Raw", stored)
    crop = Crop(source="total", labels=[42], margin_mm=20.0, fill=0, empty="keep")
    chains = {"CT": {"CT": [crop, Write(dataset=f"./Out:{stored}")]}}
    api.transform("CROP", f"./Raw:{stored}", chains, transforms_dir=tmp_path / "T", memory_budget=BUDGET, quiet=True)
    written = sitk.ReadImage(str(tmp_path / "Out" / "P000" / f"CT.{stored}"))
    assert written.GetOrigin() == pytest.approx(ct.GetOrigin(), abs=1e-5)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(written), sitk.GetArrayFromImage(ct))

    dataset = Dataset(tmp_path / "Raw", stored)
    data, attribute = dataset.read_data("CT", "P000")
    header = Attribute(attribute)
    crop.set_datasets([dataset])
    assert crop.transform_shape("CT", "P000", list(data.shape[1:]), attribute) == list(data.shape[1:])
    region = (slice(3, 9), slice(0, 5), slice(20, 30))
    assert crop.stream_region_source("P000", region, list(data.shape[1:]), attribute) == list(region)
    out = crop("P000", torch.from_numpy(data), attribute)
    np.testing.assert_array_equal(crop.inverse("P000", out, attribute).numpy(), data)
    assert attribute == header


def test_nonzero_with_a_source_crops_the_zeros_its_box_holds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``source`` and ``nonzero``: the box of the labels, then the pixels other than 0 inside it, not those of the whole
    volume, read block by block. A box that holds zeros alone is kept."""
    monkeypatch.setattr("konfai.utils.dataset.statistics._STATISTICS_CHUNK_ELEMENTS", 3 * 20 * 20)
    ct, total = np.zeros((20, 20, 20), np.int16), np.zeros((20, 20, 20), np.uint8)
    ct[4:15, 6:9, 3:10] = 5
    ct[0, 0, 0] = ct[17, 18, 19] = -1
    total[2:18, 4:12, 5:16], total[10, 14:17, 2] = 1, 2
    (tmp_path / "P000").mkdir()
    for name, array in (("CT", ct), ("total", total)):
        sitk.WriteImage(sitk.GetImageFromArray(array), str(tmp_path / "P000" / f"{name}.mha"))
    dataset = Dataset(tmp_path, "mha")
    data, header = dataset.read_data("CT", "P000")
    for label, box in (
        (1, (slice(4, 15), slice(6, 9), slice(5, 10))),
        (2, (slice(10, 11), slice(14, 17), slice(2, 3))),
    ):
        crop, attribute = Crop(source="total", labels=[label], nonzero=True, fill=0), Attribute(header)
        crop.set_datasets([dataset])
        assert crop.transform_shape("CT", "P000", [20, 20, 20], attribute) == [side.stop - side.start for side in box]
        out = crop("P000", torch.from_numpy(data), attribute)
        np.testing.assert_array_equal(out.numpy(), data[(slice(None), *box)])
        expected = np.zeros_like(data)
        expected[(slice(None), *box)] = 1
        np.testing.assert_array_equal(crop.inverse("P000", torch.ones_like(out), attribute).numpy(), expected)


def test_a_handed_box_is_its_own_chains_when_two_chains_share_their_stage_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # CT -> CT_1mm and CT -> CT_2mm: the same class names before the Crop, configured otherwise. The box is
    # remembered per chain, not per sequence of class names, so each chain crops its own volume's foreground.
    import konfai.utils.budget as budget

    monkeypatch.setattr(budget, "per_rank_budget_bytes", lambda: 256.0 * 2**20)  # the replay is priced (BUDGET)

    class KeepHalf(Transform):  # declares no locality: the volume is replayed whole
        def __init__(self, first: bool) -> None:
            super().__init__()
            self.first = first

        def __eq__(self, other: object) -> bool:  # both chains' stages equal, and unhashable: the memo goes by identity
            return isinstance(other, KeepHalf)

        def transform_shape(self, group: str, name: str, shape: list[int], attribute: object) -> list[int]:
            return shape

        def __call__(self, name: str, tensor: torch.Tensor, attribute: object) -> torch.Tensor:
            kept = torch.zeros_like(tensor)
            half = tensor.shape[1] // 2
            span = slice(0, half) if self.first else slice(half, None)
            kept[:, span] = tensor[:, span]
            return kept

    volume = np.ones((1, 8, 4, 4), dtype=np.float32)
    holder = SimpleNamespace(
        case_facts={},
        read_data=lambda group, name: (volume, Attribute()),
        get_infos=lambda group, name: ([1, 8, 4, 4], Attribute()),
        bounded_region_reads=lambda group, name: False,
    )
    # A freed chain's stage often lends its address to the next one's: remembered by id, one pair in four got the
    # first chain's box.
    for _ in range(30):
        holder.case_facts.clear()
        boxes = []
        for first in (True, False):
            crop = Crop(nonzero=True, handed=True)
            crop.preceding = [KeepHalf(first)]
            boxes.append(crop._handed_box(cast(Any, holder), "CT", "P000", [8, 4, 4]))
            del crop
            gc.collect()
        assert boxes[0][0].tolist() == [0, 3] and boxes[1][0].tolist() == [4, 7]


def test_a_handed_replay_over_the_memory_budget_is_refused_before_the_read(monkeypatch: pytest.MonkeyPatch) -> None:
    import konfai.utils.budget as budget

    monkeypatch.setattr(budget, "per_rank_budget_bytes", lambda: 64.0**3 * 4)  # one float32 64^3 volume

    def unread(group: str, name: str) -> None:
        raise AssertionError("read before it was priced")

    holder = SimpleNamespace(
        case_facts={},
        read_data=unread,
        get_infos=lambda group, name: ([1, 8, 8, 8], Attribute()),
        bounded_region_reads=lambda group, name: False,
    )
    crop = Crop(nonzero=True, handed=True)
    crop.preceding = [KeepLargestComponent()]  # reads the whole volume, so the replay does too
    # Stored at 8^3, handed at 64^3 (a Resample before it enlarged it): the larger extent is what the replay holds.
    with pytest.raises(TransformError, match="memory budget"):
        crop._handed_box(cast(Any, holder), "CT", "P000", [64, 64, 64])


@pytest.mark.parametrize(
    ("box", "pixels"),
    [
        (None, 60 * 50 * 40),
        ([[0, 59], [0, 49], [0, 39]], 0),
        ([[3, 56], [0, 49], [5, 30]], 32 * 50 * 40 + 28 * 50 * 32),
        ([[20, 20], [24, 24], [30, 30]], 60 * 50 * 40),
    ],
)
def test_a_handed_box_is_read_from_the_faces_inward(tmp_path: Path, box: list[list[int]] | None, pixels: int) -> None:
    """Two pixels tell a box that is the volume, and no slab is read past the one that meets the foreground."""
    dataset, volume, read = Dataset(tmp_path, "mha"), np.zeros((1, 60, 50, 40), dtype=np.int16), []
    for corner in zip(*box or [], strict=True):
        volume[(0, *corner)] = 7
    dataset.write("CT", "P000", volume, Attribute())

    class Counted(TensorCast):
        def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
            read.append(tensor.numel())
            return super().__call__(name, tensor, cache_attribute)

    crop = Crop(nonzero=True, handed=True)
    crop.preceding = [Counted(dtype="float32")]
    found = crop._handed_box(dataset, "CT", "P000", [60, 50, 40])
    assert (None if found is None else found.tolist()) == box
    assert sum(read) == 2 + pixels


@pytest.mark.parametrize("labels", [None, [7]])
@pytest.mark.parametrize(
    "box", [None, [[0, 59], [0, 49], [0, 39]], [[0, 56], [0, 49], [0, 39]], [[20, 31], [24, 24], [3, 30]]]
)
def test_a_stored_box_is_told_by_two_corners_or_by_a_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, box: list[list[int]] | None, labels: list[int] | None
) -> None:
    """Two pixels tell a box that is the volume, without a pass over it; any other box is the pass's."""
    dataset, volume, passes = Dataset(tmp_path, "mha"), np.zeros((1, 60, 50, 40), dtype=np.int16), []
    for corner in zip(*box or [], strict=True):
        volume[(0, *corner)] = 7
    dataset.write("CT", "P000", volume, Attribute())
    blocks = dataset.iter_data_blocks
    monkeypatch.setattr(dataset, "iter_data_blocks", lambda *args: passes.append(args) or blocks(*args))
    found = Crop._foreground_box(dataset, "CT", "P000", labels, nonzero=True)
    assert (None if found is None else found.tolist()) == box
    assert len(passes) == (box != [[0, 59], [0, 49], [0, 39]])


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("rule", [{}, {"nonzero": True}, {"labels": [3]}])
def test_a_handed_box_over_the_memory_budget_is_found_region_by_region(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rule: dict[str, Any], empty: bool
) -> None:
    """The whole replay's box, for a third of the volume's memory."""
    import konfai.utils.budget as budget

    volume = np.zeros((120, 96, 88), dtype=np.int16)
    if not empty:
        volume[9:101, 15:74, 12:67] = np.random.default_rng(0).integers(0, 5, (92, 59, 55))
    image = sitk.GetImageFromArray(volume)
    image.SetSpacing((0.8, 0.9, 2.5))
    image.SetDirection((-1, 0, 0, 0, -1, 0, 0, 0, 1))
    (tmp_path / "P000").mkdir()
    sitk.WriteImage(image, str(tmp_path / "P000" / "CT.mha"))
    labels = "labels" in rule
    chain: list[Transform] = [
        TensorCast(dtype="float32", inverse=False),
        Canonical(resample=False),
        Resample(spacing=[1.5] * 3, grid="centers", fill="edge", interpolation="nearest" if labels else "linear"),
        Flip(dims="1|2"),
        *([] if labels else [Clip(min_value=0, max_value=4), UnNormalize(min_value=-2, max_value=2)]),
    ]
    shape, header = Dataset(tmp_path, "mha").get_infos("CT", "P000")
    handed = list(shape[1:])
    for stage in chain:
        handed = stage.transform_shape("CT", "P000", handed, header)
        stage.write_stream_cache_attribute(header, handed, "P000")

    def box() -> tuple[list[list[int]] | None, int]:
        crop = Crop(handed=True, **rule)
        crop.preceding = chain
        tracemalloc.start()
        found = crop._handed_box(Dataset(tmp_path, "mha"), "CT", "P000", handed)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return None if found is None else found.tolist(), peak

    with monkeypatch.context() as whole:
        whole.setattr(Dataset, "bounded_region_reads", lambda *_: False)
        expected, held = box()
    assert (expected is None) == empty
    assert held > volume.nbytes

    def unread(*_: object) -> None:
        raise AssertionError("the volume was read whole")

    monkeypatch.setattr(budget, "_per_rank_bytes", 2e6)
    monkeypatch.setattr(Dataset, "read_data", unread)
    found, held = box()
    assert found == expected
    # The percentile counts a piece of 2^18 values at a time, as 64-bit integers.
    assert held < volume.nbytes / 3 + (0 if rule else 1 << 21)


def test_a_box_read_by_regions_leaves_its_twin_within_the_budget_and_the_cases_after_it_are_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A box is read while its case is planned: the uncompressed twin of the case waits for the read under the memory
    budget, and goes past it. The next case, moved by a stack of two fields, serves no region, so the price of its whole
    replay refuses it."""
    import konfai.utils.budget as budget

    monkeypatch.setenv("KONFAI_DECOMPRESSED_DIRECTORY", str(tmp_path / "twins"))
    volume = np.zeros((60, 42, 44), dtype=np.float32)
    volume[15:44, 16:25, 17:26] = 100
    for name, members in (("A", 1), ("B", 2)):
        (tmp_path / name).mkdir()
        sitk.WriteImage(sitk.GetImageFromArray(volume), str(tmp_path / name / "CT.mha"), True)
        field = sitk.GetImageFromArray(np.full((*volume.shape, 3 * members), 0.5, dtype=np.float32), isVector=True)
        field.SetMetaData(DISPLACEMENT_FIELD_ATTRIBUTE, "true")
        if members > 1:
            field.SetMetaData(MEMBERS_ATTRIBUTE, str(members))
        sitk.WriteImage(field, str(tmp_path / name / "T.mha"))
    crop = Crop(nonzero=True, handed=True)
    crop.preceding = [Resample(transforms={"T": False})]
    dataset = Dataset(tmp_path, "mha")
    for stage in (chain := [*crop.preceding, crop]):
        stage.set_datasets([dataset])
    whole = DatasetManager(0, "CT", "CT", "A", dataset, None, chain, [])
    monkeypatch.setattr(budget, "_per_rank_bytes", 2e6)
    dataset.case_facts.clear()
    assert DatasetManager(0, "CT", "CT", "A", dataset, None, chain, []).spatial_shape == whole.spatial_shape
    assert len(list(tmp_path.glob("twins/**/*.mha"))) == 1
    with pytest.raises(TransformError, match="memory budget"):
        DatasetManager(1, "CT", "CT", "B", dataset, None, chain, [])


@pytest.mark.parametrize("by_regions", [False, True])
def test_a_chain_crops_twice_each_with_its_own_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by_regions: bool
) -> None:
    """A crop, a resample, then a crop to what the grid they hand it holds: written as two runs of one crop each write
    it, and undone to the case's own grid."""
    monkeypatch.chdir(tmp_path)
    _write_case(tmp_path / "Raw", "mha")
    if by_regions:
        monkeypatch.setattr("konfai.data.transform.base.rank_budget_bytes", lambda: 0.0)  # no whole replay fits
    options: dict[str, Any] = {"transforms_dir": tmp_path / "T", "memory_budget": BUDGET, "quiet": True}

    def chain() -> list[Any]:
        finer = Resample(spacing=[zoom / 2 for zoom in ZOOMS])
        return [Crop(labels=[3, 7], margin_mm=2.0, fill=0), finer, Crop(labels=[7], handed=True, fill=0)]

    def run(name: str, source: str, stages: list[Any]) -> "sitk.Image":
        chains = {"total": {"total": [*stages, Write(dataset=f"./{name}:nii")]}}
        assert [entry.verdict for entry in api.plan_transform(name, source, chains, **options).entries] == ["STREAM"]
        api.transform(name, source, chains, **options)
        return sitk.ReadImage(str(tmp_path / name / "P000" / "total.nii"))

    once, *rest = chain()
    run("First", "./Raw:mha", [once])
    expected, written = run("Second", "./First:nii", rest), run("Both", "./Raw:mha", chain())
    np.testing.assert_array_equal(sitk.GetArrayFromImage(written), sitk.GetArrayFromImage(expected))
    assert written.GetOrigin() == pytest.approx(expected.GetOrigin(), abs=1e-5)
    assert written.GetSize() == (36, 8, 10)

    dataset = Dataset(tmp_path / "Raw", "mha")
    data, attribute = dataset.read_data("total", "P000")
    stored, tensor, stages = Attribute(attribute), torch.from_numpy(data), chain()
    for rank, stage in enumerate(stages):
        stage.preceding = stages[:rank]
        stage.set_datasets([dataset])
        stage.transform_shape("total", "P000", list(tensor.shape[1:]), attribute)
        tensor = stage("P000", tensor, attribute)
    for stage in reversed(stages):
        tensor = stage.inverse("P000", tensor, attribute)
    np.testing.assert_array_equal(tensor.numpy(), np.where(data == 7, data, 0))
    assert attribute == stored


@pytest.mark.parametrize("stored", ["mha", "mhd"])
def test_a_volume_written_cropped_is_cropped_to_its_own_box_by_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: str
) -> None:
    """The file keeps the box of the run that wrote it in its header: the next run, streamed or whole, finds its own."""
    monkeypatch.chdir(tmp_path)
    _write_case(tmp_path / "Raw", stored)
    for name, source, labels in (("First", "Raw", [3, 7]), ("Second", "First", [7])):
        chains = {"total": {"total": [Crop(labels=labels), Write(dataset=f"./{name}:{stored}")]}}
        api.transform(
            name, f"./{source}:{stored}", chains, transforms_dir=tmp_path / "T", memory_budget=BUDGET, quiet=True
        )
    first, second = (sitk.ReadImage(str(tmp_path / name / "P000" / f"total.{stored}")) for name in ("First", "Second"))
    assert first.HasMetaDataKey("box_0")
    assert second.GetSize() == (18, 4, 5)
    assert (sitk.GetArrayFromImage(second) == 7).all()


@pytest.mark.parametrize("stored", ["mha", "mhd"])
def test_a_volume_written_to_a_shape_is_brought_to_a_larger_one_by_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: str
) -> None:
    """The box the file carries, larger than what it holds, places none of the regions the next run reads."""
    monkeypatch.chdir(tmp_path)
    _write_case(tmp_path / "Raw", stored)
    for name, source, shape in (("First", "Raw", [20, 16, 16]), ("Second", "First", [26, 24, 20])):
        chains = {"CT": {"CT": [Crop(shape=shape, fill=0), Write(dataset=f"./{name}:{stored}")]}}
        api.transform(
            name, f"./{source}:{stored}", chains, transforms_dir=tmp_path / "T", memory_budget=BUDGET, quiet=True
        )
    first, second = (
        sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / name / "P000" / f"CT.{stored}")))
        for name in ("First", "Second")
    )
    assert first.shape == (20, 16, 16)
    np.testing.assert_array_equal(second, np.pad(first, ((3, 3), (4, 4), (2, 2))))


@pytest.mark.parametrize("streamed", ["1", "0"])
@pytest.mark.parametrize("before", [Clip(min_value=-400, max_value=400), Crop(source="total", labels=[3, 7, 9])])
def test_a_cache_does_not_hand_back_the_box_of_a_crop_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before: Transform, streamed: str
) -> None:
    """The click moves between two runs and the cache stays: the second run cuts its window around the new click."""
    from konfai.utils.dataset.memory_file import points_entry

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KONFAI_STREAMED_WRITES", streamed)
    ct = _write_case(tmp_path / "Raw", "mha")
    clipped = sitk.Clamp(ct, ct.GetPixelID(), -400, 400) if isinstance(before, Clip) else ct
    for run, (i, j, k) in enumerate(((8, 9, 12), (20, 25, 28))):
        click = np.array([ct.TransformIndexToPhysicalPoint((i, j, k))])
        Dataset(tmp_path / "Raw", "fcsv").write("PROMPTS", "P000", *points_entry(click, ["positive"]))
        window = Crop(shape=[4, 6, 8], points="PROMPTS", fill=0)
        chains = {"CT": {"CT": [before, Save(dataset="./Cache:mha"), window, Write(dataset=f"./Out{run}:mha")]}}
        api.transform(f"R{run}", "./Raw:mha", chains, transforms_dir=tmp_path / "T", memory_budget=BUDGET, quiet=True)
        written = sitk.ReadImage(str(tmp_path / f"Out{run}" / "P000" / "CT.mha"))
        expected = sitk.RegionOfInterest(clipped, (8, 6, 4), (i - 4, j - 3, k - 2))
        assert written.GetOrigin() == pytest.approx(expected.GetOrigin(), abs=1e-5)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(written), sitk.GetArrayFromImage(expected))


@pytest.mark.parametrize("workflow", ["transform", "evaluate"])
def test_a_handed_box_is_read_under_the_declared_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workflow: str
) -> None:
    """The box is found while the cases are planned: the run's ``memory_budget`` is known by then."""
    import konfai.utils.budget as budget
    from konfai.metric.measure import MAE

    _write_case(tmp_path / "Raw", "mha")
    measured, known = Crop.measure_handed, []

    def spied(self: Crop, *args: Any, **kwargs: Any) -> np.ndarray | None:
        known.append(budget.per_rank_budget_bytes())
        return measured(self, *args, **kwargs)

    monkeypatch.setattr(Crop, "measure_handed", spied)
    monkeypatch.chdir(tmp_path)
    chain = [TensorCast(dtype="float32"), Crop(nonzero=True, handed=True)]
    if workflow == "transform":
        chains = {"CT": {"CT": [*chain, Write(dataset="./Out:mha")]}}
        api.transform("T", "./Raw:mha", chains, transforms_dir=tmp_path / "T", memory_budget=BUDGET, quiet=True)
    else:
        options: dict[str, Any] = {"transforms": {"CT": chain}, "dataset_options": {"memory_budget": BUDGET}}
        api.evaluate("E", "./Raw:mha", {"CT": {"CT": [MAE()]}}, evaluations_dir=tmp_path / "E", quiet=True, **options)
    assert known == [256 * 2**20]


@pytest.mark.parametrize("streamed", ["1", "0"])
def test_a_crop_behind_an_expand_cuts_each_copy_to_its_own_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, streamed: str
) -> None:
    """A draw that swaps axes gives each copy its own margins: each is what cropping the written copy gives. A box read
    off the stored case cannot follow a draw, and is refused behind one."""
    from konfai.data.augmentation import Permute
    from konfai.data.transform import Expand

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KONFAI_STREAMED_WRITES", streamed)
    _write_case(tmp_path / "Raw", "mha")

    def run(name: str, source: str, stages: list[Any]) -> list[np.ndarray]:
        chains = {"CT": {"CT": [*stages, Write(dataset=f"./{name}:nii")]}}
        api.transform(name, source, chains, transforms_dir=tmp_path / "T", memory_budget=BUDGET, quiet=True)
        copies = sorted((tmp_path / name).glob("P000*/CT.nii"))
        return [sitk.GetArrayFromImage(sitk.ReadImage(str(copy))) for copy in copies]

    crop, copies = Crop(shape=[6, 8, 10]), [Expand(nb=2, seed=3), Permute()]
    drawn = run("Drawn", "./Raw:mha", copies)
    assert drawn[0].shape != (40, 36, 30)
    expected, written = run("Twice", "./Drawn:nii", [crop]), run("Once", "./Raw:mha", [*copies, crop])
    assert [array.shape for array in written] == [(6, 8, 10)] * 2
    np.testing.assert_array_equal(np.stack(written), np.stack(expected))
    # The plan prices the copies too, through the stages after the crop.
    tail = [crop, Resample(spacing=[zoom / 2 for zoom in ZOOMS])]
    expected, written = run("TwiceFiner", "./Drawn:nii", tail), run("OnceFiner", "./Raw:mha", [*copies, *tail])
    assert len(written) == 2
    for copy, alone in zip(written, expected, strict=True):
        np.testing.assert_array_equal(copy, alone)
    with pytest.raises(TransformError, match="'Permute' before it draws each copy anew"):
        run("Refused", "./Raw:mha", [*copies, Crop(source="total")])


def _predict(chain: list[Transform], final: list[Transform] | None = None) -> "sitk.Image":
    """The CT of ``./Raw`` through ``chain``, a network that hands it back, and the way back."""
    model = torch.nn.Conv3d(1, 1, 1)
    torch.nn.init.ones_(model.weight)
    torch.nn.init.zeros_(model.bias)
    options: dict[str, Any] = {
        "transforms": {"CT": [TensorCast(dtype="float32"), *chain]},
        "final_transforms": final,
        "quiet": True,
        "overwrite": True,
    }
    workspace = api.predict_model(
        model, "./Raw:mha", inputs="CT", patch=[0, 0, 0], output="./Pred:mha", name="P", **options
    )
    return sitk.ReadImage(str(next(Path(workspace).glob("Pred/P000/*.mha"))))


def test_an_output_that_undoes_a_crop_and_not_the_grid_stage_after_it_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Undone alone, the crop took the header the later stage had left. The other way round, each has its own."""
    monkeypatch.chdir(tmp_path)
    _write_case(tmp_path / "Raw", "mha")
    finer = [zoom / 2 for zoom in ZOOMS]
    refused = [Crop(source="total", labels=[3], fill=0), Resample(spacing=finer, inverse=False)]
    with pytest.raises(PredictorError, match="undoes 'Crop' and not 'Resample' after it"):
        _predict(refused)
    kept = _predict([Crop(source="total", labels=[3], fill=0, inverse=False), Resample(spacing=finer)])
    assert kept.GetSize() == (5, 12, 7)
    ct = sitk.ReadImage(str(tmp_path / "Raw" / "P000" / "CT.mha"))
    assert kept.GetOrigin() == pytest.approx(ct.TransformIndexToPhysicalPoint((4, 8, 5)), abs=1e-5)

    copy_config = api._config_copy

    def as_layer(tree: dict) -> Path:
        output = tree["Predictor"]["outputs_dataset"]["Model"]["OutputDataset"]
        output["name_class"] = "OutputLayerDataset"
        del output["same_as_group"]
        return copy_config(tree)

    monkeypatch.setattr(api, "_config_copy", as_layer)
    assert _predict(refused).GetSize() == (10, 24, 14)  # a layer undoes nothing, so there is nothing to refuse


def test_a_crop_of_an_output_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An output is not planned as an input is: the crop found no box, and the volume was written whole."""
    monkeypatch.chdir(tmp_path)
    _write_case(tmp_path / "Raw", "mha")
    with pytest.raises(PredictorError, match="crops no output"):
        _predict([], final=[Crop(shape=[6, 6, 6])])
