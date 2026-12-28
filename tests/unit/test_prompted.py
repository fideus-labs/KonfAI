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

"""A tool that segments from prompts: the points a case holds, and what reaches the tool's engine."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

sitk = pytest.importorskip("SimpleITK")

from konfai import api  # noqa: E402
from konfai.data.patching import DatasetManager, DatasetPatch  # noqa: E402
from konfai.data.transform import Clip, Crop, TensorCast  # noqa: E402
from konfai.network import prompted  # noqa: E402
from konfai.network.network import ModuleArgsDict  # noqa: E402
from konfai.network.prompted import (  # noqa: E402
    BOX,
    NEGATIVE,
    POSITIVE,
    PromptedNet,
    PromptedTool,
    Prompts,
    kept,
    of_image,
)
from konfai.utils import kept as kept_module  # noqa: E402
from konfai.utils.dataset import Attribute, Dataset, memory_file, read_landmarks, write_landmarks  # noqa: E402
from konfai.utils.errors import CaseReadError, KonfAIError  # noqa: E402
from konfai.utils.on_demand import OnDemand  # noqa: E402
from oracle_support import geometry  # noqa: E402


def _geometry() -> Attribute:
    return geometry((3.0, -1.0, 7.0), (0.5, 0.5, 2.0))


def test_prompts_give_the_clicks_in_their_order_and_the_box_its_corners_span() -> None:
    voxels = np.array([[5, 10, 10], [7, 16, 6], [5, 12, 11], [4, 6, 16], [5, 30, 12]], float)
    prompts = Prompts(voxels, [POSITIVE, BOX, NEGATIVE, BOX, POSITIVE])
    assert [(tuple(v), positive) for v, positive in prompts.clicks] == [
        ((5.0, 10.0, 10.0), True),
        ((5.0, 12.0, 11.0), False),
        ((5.0, 30.0, 12.0), True),
    ]
    assert prompts.box is not None and tuple(prompts.box[0]) == (4, 6, 6) and tuple(prompts.box[1]) == (8, 17, 17)
    assert len(prompts.of("scribble")) == 0 and Prompts(voxels[:1], [POSITIVE]).box is None


def test_what_a_tool_keeps_is_made_once_for_the_process() -> None:
    made = []
    first = kept(("tool", 0), lambda: made.append(1) or object())
    assert kept(("tool", 0), lambda: made.append(1) or object()) is first and len(made) == 1
    assert kept(("tool", 1), lambda: made.append(1) or object()) is not first and len(made) == 2


def test_what_is_made_of_an_image_lasts_until_others_have_come(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kept_module, "_KEPT", {})
    first, *others = (Attribute({"ImageToken": str(token)}) for token in range(kept_module.IMAGES + 1))
    encoded = of_image(first, "encoding", object)
    for other in others[:-1]:  # the images of one case, or of the cases a session goes to and fro between
        of_image(other, "encoding", object)
        assert of_image(first, "encoding", object) is encoded and of_image(first, "statistics", object) is not encoded
    of_image(others[-1], "encoding", object)
    assert of_image(first, "encoding", object) is not encoded
    assert of_image(Attribute(), "encoding", object) is not of_image(Attribute(), "encoding", object)


def test_the_tensors_kept_of_an_image_stay_within_the_free_memory_the_oldest_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kept_module, "_KEPT", {})

    def taken() -> int:
        return sum(each.nbytes for value, _ in kept_module._KEPT["images: made"].values() for each in value)

    monkeypatch.setattr(kept_module, "available_memory_bytes", lambda: (32 - taken(), "host"))  # a room of 16 bytes

    def encoded(window: int, values: int = 8, image: str = "a") -> list[torch.Tensor]:
        header = Attribute({"ImageToken": image})
        return of_image(header, window, lambda: [torch.zeros(values, dtype=torch.uint8)])

    first, second = encoded(1), encoded(2)
    assert encoded(1) is first and encoded(2) is second
    third = encoded(3)
    assert encoded(2) is second and encoded(3) is third and encoded(1) is not first
    assert encoded(4, 17) is not encoded(4, 17)  # larger than the room: made each time
    for image in "bcdefg":  # the room is the same for the images after, whatever is kept already
        assert encoded(1, 4, image) is encoded(1, 4, image) and encoded(2, 4, image) is encoded(2, 4, image)
        assert taken() <= 16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_tensors_kept_of_an_image_go_to_the_host_before_they_are_made_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kept_module, "_KEPT", {})
    monkeypatch.setattr(kept_module, "resident_room", lambda device, taken: 16)  # two on the GPU
    monkeypatch.setattr(kept_module, "available_memory_bytes", lambda: (43, "host"))  # and two on the host
    header, made = Attribute({"ImageToken": "a"}), []

    def encoded(window: int) -> list[torch.Tensor]:
        def encode() -> list[torch.Tensor]:
            made.append(window)
            on_host = torch.tensor(window, dtype=torch.uint8)
            return [torch.full((8,), window, dtype=torch.uint8, device="cuda"), on_host]

        return of_image(header, window, encode)

    for window in (1, 2, 3, 4, 1, 2, 3, 4):  # the first two wait on the host, and come back to the GPU
        features, on_host = encoded(window)
        assert features.is_cuda and features.eq(window).all() and not on_host.is_cuda and on_host == window
    assert made == [1, 2, 3, 4]
    encoded(5), encoded(2), encoded(1)
    assert made == [1, 2, 3, 4, 5, 1]  # a fifth: the first is dropped, and made again


def test_a_stage_s_statistic_of_the_image_a_session_holds_is_read_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kept_module, "_KEPT", {})
    dataset, scans = Dataset(tmp_path / "D", "mha"), []
    volume = np.random.default_rng(0).normal(size=(1, 6, 7, 8)).astype(np.float32)
    quantiles = Dataset.read_data_quantiles
    monkeypatch.setattr(Dataset, "read_data_quantiles", lambda *args: (scans.append(args[3]), quantiles(*args))[1])

    def first_slice(case: str, token: str | None) -> torch.Tensor:
        header = _geometry()
        if token is not None:
            header["ImageToken"] = token
        dataset.write("CT", case, volume, header)
        stages = [Clip("percentile:10", "percentile:90")]
        manager = DatasetManager(0, "CT", "CT", case, dataset, DatasetPatch([0, 0, 0]), stages, [])
        return manager.read_region((slice(0, 1), slice(0, 7), slice(0, 8)))

    expected = np.clip(volume[:, :1], *np.percentile(volume, (10, 90)))
    for case, token, read in (("A", "a", 1), ("B", "a", 1), ("C", "c", 2), ("D", None, 3), ("E", None, 4)):
        np.testing.assert_allclose(first_slice(case, token).numpy(), expected, rtol=1e-6)
        assert len(scans) == read  # both percentiles from one scan


@pytest.mark.parametrize("held", [False, True], ids=["read by slabs", "held on the device"])
@pytest.mark.parametrize("kind", ["int16", "uint16", "float32"])
def test_a_fact_of_the_whole_image_is_folded_from_its_slabs_as_numpy_reads_it_whole(
    kind: str, held: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A percentile and a box of an image taken a few slices at a time are the whole image's: of every voxel, and of
    those a rule keeps. An unsigned image, which torch neither compares nor bounds, is read as the next signed type."""
    monkeypatch.setattr(prompted, "fits", lambda nbytes, device: held)
    drawn = np.random.default_rng(0).normal(40.0, 300.0, (23, 17, 19))
    volume = np.abs(drawn).astype(kind)
    volume[5:9, 3:11, 7:12] = 2000  # an object across two slabs
    passes = prompted.slabs(torch.from_numpy(volume), torch.device("cpu"), voxels=4 * 17 * 19)
    assert [start for start, _ in passes()] == [0, 4, 8, 12, 16, 20]

    q = (0.05, 0.5, 37.0, 99.5, 99.95, 100.0)
    rules = (None, lambda slab: slab > 100, lambda slab: slab > 1500)  # every voxel, some, those of one value
    for select in rules:
        values = volume.reshape(-1) if select is None else volume[select(volume)]
        for dtype in (None, np.float32):
            read = values if dtype is None else values.astype(dtype)
            got = prompted.percentiles(passes, q, select, dtype)
            np.testing.assert_allclose(got, [np.percentile(read, each) for each in q], rtol=1e-6, atol=0)
    with pytest.raises(ValueError, match="no pixel"):
        prompted.percentiles(passes, q, lambda slab: slab > 3000)

    assert prompted.box(passes, lambda slab: slab > 1500) == [slice(5, 9), slice(3, 11), slice(7, 12)]
    assert prompted.box(passes, lambda slab: slab > 3000) is None


@pytest.mark.parametrize("extension", ["mha", "h5"])
def test_a_stage_folds_a_fact_of_the_image_its_case_stores(tmp_path: Path, extension: str) -> None:
    dataset, stage = Dataset(tmp_path / "D", extension), TensorCast("float32")
    volume = np.random.default_rng(0).integers(0, 900, (1, 23, 17, 19)).astype(np.uint16)
    volume[0, 5:9, 3:11, 7:12] = 2000
    dataset.write("CT", "A", volume, _geometry())
    stage.set_datasets([dataset])
    passes = prompted.stored(stage, "CT", "A")
    np.testing.assert_allclose(prompted.percentiles(passes, (0.5, 99.5)), np.percentile(volume, (0.5, 99.5)), rtol=1e-6)
    assert prompted.box(passes, lambda slab: slab > 1500) == [slice(5, 9), slice(3, 11), slice(7, 12)]
    with pytest.raises(KonfAIError, match="No dataset holds"):
        prompted.stored(stage, "PT", "A")


@pytest.mark.parametrize("odd", [np.nan, np.inf, -np.inf, 3e38])
def test_values_the_bins_cannot_sort_are_folded_as_numpy_reads_them(
    odd: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A NaN, an infinite value or one far from every other: the percentiles are numpy's all the same (NaN for a NaN),
    and the bins the ranks fall in hold a few values, not every other one."""
    volume = np.random.default_rng(0).normal(40.0, 300.0, (23, 17, 19)).astype(np.float32)
    volume[3, 4, 5] = odd
    passes = prompted.slabs(torch.from_numpy(volume), torch.device("cpu"), voxels=4 * 17 * 19)
    q = (0.5, 50.0, 99.5)
    with np.errstate(invalid="ignore"):
        want = np.percentile(volume, q)
    taken: list[int] = []
    unique = torch.unique
    monkeypatch.setattr(torch, "unique", lambda held, **kwargs: taken.append(held.numel()) or unique(held, **kwargs))
    np.testing.assert_allclose(prompted.percentiles(passes, q), want, rtol=1e-6, atol=0)
    assert max(taken, default=0) < 50


@pytest.mark.parametrize("kind", ["float64", "int64"])
def test_values_of_64_bits_on_both_sides_of_zero_are_binned_as_numpy_reads_them(kind: str) -> None:
    """Keys of 64 bits whose span no int64 holds (a float64 from -5 to 5, an int64 near its bounds): the percentiles
    are numpy's all the same."""
    drawn = np.random.default_rng(0).uniform(-1.0, 1.0, (23, 17, 19))
    volume = (drawn * 5 if kind == "float64" else drawn * 8e18).astype(kind)
    passes = prompted.slabs(torch.from_numpy(volume), torch.device("cpu"), voxels=4 * 17 * 19)
    q = (0.5, 50.0, 99.5)
    np.testing.assert_allclose(prompted.percentiles(passes, q), np.percentile(volume, q), rtol=1e-9, atol=0)


def test_slabs_repeating_the_same_values_hold_them_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Slabs repeating the same close values, which an outlier puts in one bin: the values of that bin are held once,
    however many slabs repeat them."""
    row = 1 + np.arange(1000, dtype=np.float32) * np.finfo(np.float32).eps
    volume = np.tile(row.reshape(1, 10, 100), (64, 1, 1))
    volume[0, 0, :2] = (3e38, -3e38)
    passes = prompted.slabs(torch.from_numpy(volume), torch.device("cpu"), voxels=row.size)
    joined: list[int] = []
    cat = torch.cat
    monkeypatch.setattr(torch, "cat", lambda held, **kwargs: joined.append(sum(map(torch.numel, held))) or cat(held))
    np.testing.assert_allclose(prompted.percentiles(passes, (50.0,)), np.percentile(volume, (50.0,)), rtol=1e-6, atol=0)
    assert max(joined) <= 2 * row.size


def test_what_does_not_fit_the_device_stays_on_the_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tool holds on the device what takes a small share of the room a run leaves there, and nothing on the host."""
    cuda = torch.device("cuda")
    monkeypatch.setattr(prompted, "resident_room", lambda device: 400.0)
    assert prompted.fits(100, cuda) and not prompted.fits(101, cuda) and not prompted.fits(1, torch.device("cpu"))


def test_a_session_s_image_is_handed_as_its_store_holds_it_only_where_nothing_writes_into_it() -> None:
    memory_file.put("held", "CT", "P000", np.arange(24, dtype=np.int16).reshape(1, 2, 3, 4))
    image = memory_file.take("held", "CT", "P000")[0]
    image.flags.writeable = False
    try:
        manager = DatasetManager(
            index=0,
            group_src="CT",
            group_dest="CT",
            name="P000",
            dataset=Dataset("held", "memory"),
            patch=DatasetPatch([0, 0, 0]),
            transforms=[],
            data_augmentations_list=[],
        )
        assert not np.shares_memory(manager.get_data(0, 0, [], True).numpy(), image)
        manager.hands_held = True  # as a predictor on a device sets it
        assert np.shares_memory(manager.get_data(0, 0, [], True).numpy(), image)
        assert not np.shares_memory(manager.get_data(0, 0, [TensorCast("int16")], True).numpy(), image)
    finally:
        memory_file.drop("held")


def test_a_store_copies_a_read_only_view_of_a_buffer_that_may_go() -> None:
    """A read-only array is kept as handed only where its memory lasts as long as it does (its own, a file's map): a
    view of a buffer another object owns, as SimpleITK's of an image, is copied."""
    view = np.frombuffer(bytearray(24), np.int16).reshape(1, 2, 3, 2)
    own = np.zeros((1, 2, 3, 2), np.int16)[:, :1]
    view.flags.writeable = own.flags.writeable = False
    try:
        memory_file.put("lasting", "CT", "view", view)
        memory_file.put("lasting", "CT", "own", own)
        assert not np.shares_memory(memory_file.take("lasting", "CT", "view")[0], view)
        assert np.shares_memory(memory_file.take("lasting", "CT", "own")[0], own)
    finally:
        memory_file.drop("lasting")


def test_a_module_that_reads_on_the_host_is_handed_its_input_where_it_is() -> None:
    class Host(torch.nn.Module):
        reads_on_host = True

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            return image[..., :1].clone()

    graph = ModuleArgsDict()
    graph.add_module("Host", Host())
    graph._modulesArgs["Host"].gpu = "0"  # placed on a device: any other module's input would go there
    image = torch.zeros(1, 1, 2, 3)
    assert [out.device.type for _, out in graph.named_forward(image)] == ["cpu"]


def test_a_module_that_does_not_read_by_parts_is_handed_the_case_whole_read_once() -> None:
    reads: list[tuple[slice, ...]] = []

    def read(region: tuple[slice, ...]) -> torch.Tensor:
        reads.append(region)
        return torch.zeros(1, 4, 5, 6)[(slice(None), *region)].clone()

    class Part(torch.nn.Module):
        reads_on_host = True

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            return image[:, :, :1]

    graph, inner = ModuleArgsDict(), ModuleArgsDict()
    inner.add_module("Part", Part(), in_branch=[0], out_branch=[1])
    inner.add_module("InPlace", torch.nn.Hardtanh(1, 2, inplace=True), in_branch=[0])
    graph.add_module("Inner", inner, in_branch=[0], out_branch=[1])
    graph.add_module("Whole", torch.nn.Identity(), in_branch=[0])
    case = OnDemand(read, torch.Size([1, 4, 5, 6]), torch.float32, torch.device("cpu"), 3)[None]
    outputs = dict(graph.named_forward(case))
    assert outputs["Inner.Part"].shape == (1, 1, 1, 5, 6) and outputs["Inner.InPlace"].eq(1).all()
    assert reads[0] == (slice(0, 1), slice(0, 5), slice(0, 6))
    assert all(type(output) is torch.Tensor for output in outputs.values())


def test_a_fiducial_file_keeps_the_label_of_each_point(tmp_path: Path) -> None:
    write_landmarks(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), tmp_path / "named.fcsv", [NEGATIVE, "a, b"])
    write_landmarks(np.array([[1.0, 2.0, 3.0]]), tmp_path / "plain.fcsv")
    assert read_landmarks(tmp_path / "named.fcsv")[1] == [NEGATIVE, "a, b"]  # a label may hold a comma
    assert read_landmarks(tmp_path / "plain.fcsv")[1] == ["F-1"]
    with pytest.raises(ValueError, match="one line"):
        write_landmarks(np.array([[1.0, 2.0, 3.0]]), tmp_path / "broken.fcsv", ["first\n#second"])
    dataset = Dataset(tmp_path, "mha")  # read, written as another case, read again: the labels follow the points
    points, attribute = dataset.read_data("named", "")
    dataset.write("PROMPT", "CASE", points, attribute)
    assert read_landmarks(tmp_path / "CASE" / "PROMPT.fcsv")[1] == [NEGATIVE, "a, b"]


def test_the_engine_gets_the_images_then_the_points_as_voxels_of_the_image_it_is_handed() -> None:
    seen = []

    def engine(image, prompts, device):
        seen.append((image, prompts, device))
        mask = np.zeros(sitk.GetArrayViewFromImage(image).shape, np.uint8)
        mask[tuple(np.rint(prompts.clicks[0][0]).astype(int))] = 1
        return mask[None]

    shape = (4, 5, 6)
    points = Attribute()
    points["Labels"] = json.dumps([POSITIVE, NEGATIVE])
    # voxels (z, y, x) = (1, 2, 3) and (3, 0, 5) of a grid of spacing (0.5, 0.5, 2) from (3, -1, 7), in physical (x, y, z)
    physical = torch.tensor([[[4.5, 0.0, 9.0], [5.5, -1.0, 13.0]]], dtype=torch.float64)
    last = torch.zeros(1, 1, *shape)
    last[0, 0, 2, 2, 2] = 1
    net = PromptedNet(engine)
    assert isinstance(net["Segmentation"], PromptedTool) and net.full_precision_outputs
    out = net["Segmentation"](
        torch.rand(1, 1, *shape), physical, last, attributes=[[_geometry()], [points], [_geometry()]]
    )

    image, prompts, device = seen[0]
    assert device == -1 and image.GetSpacing() == (0.5, 0.5, 2.0)
    assert prompts.voxels.tolist() == [[1.0, 2.0, 3.0], [3.0, 0.0, 5.0]] and prompts.kinds == [POSITIVE, NEGATIVE]
    assert prompts.previous is not None and prompts.previous[2, 2, 2] and prompts.previous.sum() == 1
    assert out.shape == (1, 1, *shape) and out[0, 0, 1, 2, 3] == 1 and out.sum() == 1


def test_a_2d_image_takes_its_points_first_two_and_a_last_mask_off_its_grid_is_refused() -> None:
    seen = []
    net = PromptedNet(lambda image, prompts, device: seen.append(prompts) or np.zeros((1, 5, 6), np.uint8), dim=2)
    flat = Attribute()
    flat["Origin"], flat["Spacing"], flat["Direction"] = (
        np.array([3.0, -1.0]),
        np.array([0.5, 0.5]),
        np.eye(2).flatten(),
    )
    points = Attribute()
    points["Labels"] = json.dumps([POSITIVE])
    physical = torch.tensor([[[4.5, 0.0, 0.0]]], dtype=torch.float64)  # the voxel (y, x) = (2, 3); z of a fiducial file
    image = torch.rand(1, 1, 5, 6)
    net["Segmentation"](image, physical, torch.zeros(1, 1, 5, 6), attributes=[[flat], [points], [flat]])
    assert seen[0].voxels.tolist() == [[2.0, 3.0]]
    moved = Attribute(flat)
    moved["Origin"] = np.array([0.0, 0.0])
    with pytest.raises(KonfAIError, match="not on the image's grid"):
        net["Segmentation"](image, physical, torch.zeros(1, 1, 5, 6), attributes=[[flat], [points], [moved]])


MODEL = """
import numpy as np
import SimpleITK as sitk
from konfai.network.prompted import PromptedNet

SEEN = []


def engine(image, prompts, device):
    SEEN.append((image.GetSize(), image.GetSpacing(), prompts))
    mask = np.zeros(sitk.GetArrayViewFromImage(image).shape, np.uint8)
    for voxel, positive in prompts.clicks:
        mask[tuple(np.rint(voxel).astype(int))] = positive
    return mask[None]


class Net(PromptedNet):
    def __init__(self) -> None:
        super().__init__(engine)
"""


def _group(transforms: object) -> dict:
    return {"transforms": transforms, "patch_transforms": None, "is_input": True}


def _predict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patch: list[int] | dict | None, chain: object) -> tuple:
    """One case, a positive then a negative click on voxels of its image: the engine's calls and the mask."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model.py").write_text(MODEL)
    case = tmp_path / "Dataset" / "CASE"
    case.mkdir(parents=True)
    image = sitk.GetImageFromArray(np.random.RandomState(0).rand(20, 48, 40).astype(np.float32))
    image.SetSpacing((0.8, 0.9, 2.5))
    image.SetOrigin((-30.0, 12.0, 5.0))
    image.SetDirection((0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0))  # not the canonical orientation
    last = sitk.Image(image.GetSize(), sitk.sitkUInt8)
    last.CopyInformation(image)
    sitk.WriteImage(image, str(case / "IMAGE.mha"))
    sitk.WriteImage(last, str(case / "PREVIOUS.mha"))
    clicked = [(30, 20, 10), (12, 25, 8)]  # (i, j, k)
    write_landmarks(
        np.array([image.TransformIndexToPhysicalPoint(index) for index in clicked]),
        case / "PROMPT.fcsv",
        [POSITIVE, NEGATIVE],
    )
    workspace = api.predict(
        [],
        {
            "Predictor": {
                "train_name": "PROMPTED",
                "Model": {"classpath": "model:Net"},
                "Dataset": {
                    "dataset_filenames": ["./Dataset:a:mha"],
                    "groups_src": {
                        "IMAGE": {"groups_dest": {"IMAGE": _group(chain)}},
                        "PROMPT": {"groups_dest": {"PROMPT": _group(None)}},
                        "PREVIOUS": {"groups_dest": {"PREVIOUS": _group(chain)}},
                    },
                    "Patch": patch if isinstance(patch, dict) else {"patch_size": patch, "overlap": 0},
                    "batch_size": 1,
                    "num_workers": 0,
                    "augmentations": None,
                },
                "outputs_dataset": {
                    "Segmentation": {
                        "OutputDataset": {
                            "dataset_filename": "Dataset:mha",
                            "group": "PRED",
                            "same_as_group": "IMAGE:IMAGE",
                            "final_transforms": {"TensorCast": {"dtype": "uint8", "inverse": False}},
                        }
                    }
                },
            }
        },
        quiet=True,
        overwrite=True,
    )
    import model  # the module the run imported: what its engine saw

    seen = list(model.SEEN)
    model.SEEN.clear()
    return image, clicked, seen, sitk.ReadImage(str(workspace / "Dataset" / "CASE" / "PRED.mha"))


@pytest.mark.parametrize("patch", [[0, 0, 0], None])
def test_a_prediction_hands_the_points_on_the_grid_its_chain_leaves_and_brings_the_mask_back_on_the_image_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patch: list[int] | None
) -> None:
    image, clicked, seen, predicted = _predict(tmp_path, monkeypatch, patch, {"Canonical": {}})
    ((size, _spacing, prompts),) = seen
    assert size != image.GetSize()  # the image as Canonical leaves it, its axes in another order
    assert prompts.kinds == [POSITIVE, NEGATIVE] and prompts.previous is None
    assert np.allclose(prompts.voxels, np.rint(prompts.voxels), atol=1e-4)  # a voxel of the image stays a voxel
    assert predicted.GetSize() == image.GetSize() and np.allclose(predicted.GetOrigin(), image.GetOrigin())
    mask = sitk.GetArrayFromImage(predicted)
    assert mask.sum() == 1 and mask[clicked[0][::-1]] == 1  # the positive click, where it was given


def test_a_case_cut_in_several_patches_is_refused_a_patch_not_knowing_its_place_in_the_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(KonfAIError, match="patches"):
        _predict(tmp_path, monkeypatch, [10, 0, 0], None)


def test_a_patch_that_may_pad_before_the_image_is_refused_its_points_moving_by_the_padding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(KonfAIError, match="pad before"):
        _predict(tmp_path, monkeypatch, {"patch_size": [24, 52, 44], "overlap": 0, "placement": "end"}, None)


BOXED = """
import torch
from konfai.network import network
from konfai.network.prompted import box, boxed


class Above(torch.nn.Module):
    accepts_attributes = True

    def forward(self, image: torch.Tensor, attributes) -> torch.Tensor:
        above = image[0, 0] > 2  # the mask of the box holding them, and nothing of the rest of the case
        found = box(lambda: iter([(0, above)]), lambda held: held)
        answer = None if found is None else above[tuple(found)].to(torch.uint8)
        return boxed(answer, found, above.shape, attributes[0][0])[None, None]


class Net(network.Network):
    full_precision_outputs = True

    def __init__(self, optimizer=None, schedulers=None, outputs_criterions=None) -> None:
        super().__init__(1, optimizer, schedulers, outputs_criterions, dim=3)
        self.add_module("Above", Above(), in_branch=[0])

    def downsampling_factor(self) -> None:
        return None
"""


def boxed_tree(patch: list[int]) -> dict:
    """A prediction of ``BOXED``'s network, saved as ``boxed_net.py``: the voxels of IMAGE above 2, as PRED."""
    return {
        "Predictor": {
            "train_name": "BOXED",
            "Model": {"classpath": "boxed_net:Net"},
            "Dataset": {
                "dataset_filenames": ["./Dataset:a:mha"],
                "groups_src": {"IMAGE": {"groups_dest": {"IMAGE": _group(None)}}},
                "Patch": {"patch_size": patch, "overlap": 0},
                "batch_size": 1,
                "num_workers": 0,
                "augmentations": None,
            },
            "outputs_dataset": {
                "Above": {
                    "OutputDataset": {
                        "dataset_filename": "Dataset:mha",
                        "group": "PRED",
                        "same_as_group": "IMAGE:IMAGE",
                        "reduction": "Vote",  # a mask is picked, never averaged: it keeps its type
                        "box_fill": 0,
                    }
                }
            },
        }
    }


@pytest.mark.parametrize("streamed", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize(
    "object_",
    [
        (slice(3, 9), slice(20, 31), slice(5, 17)),
        (slice(3, 9), slice(20, 21), slice(5, 17)),
        (slice(3, 4), slice(20, 21), slice(5, 6)),
        None,
    ],
    ids=["an object", "one voxel thick", "one voxel", "none"],
)
def test_a_network_s_answer_as_a_box_of_its_case_is_put_back_in_the_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, streamed: bool, object_: tuple[slice, ...] | None
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KONFAI_STREAM_WORTH_THRESHOLD", "0" if streamed else "1e9")
    (tmp_path / "boxed_net.py").write_text(BOXED)
    values = np.random.RandomState(0).rand(20, 48, 40).astype(np.float32)
    if object_ is not None:
        values[object_] += 3
    image = sitk.GetImageFromArray(values)
    image.SetSpacing((0.8, 0.9, 2.5))
    image.SetOrigin((-30.0, 12.0, 5.0))
    (tmp_path / "Dataset" / "CASE").mkdir(parents=True)
    sitk.WriteImage(image, str(tmp_path / "Dataset" / "CASE" / "IMAGE.mha"))
    from konfai.predictor import OutputDataset

    blocks, write = [], OutputDataset._write_stream_block
    monkeypatch.setattr(OutputDataset, "_write_stream_block", lambda *args: (blocks.append(args[2]), write(*args))[1])
    workspace = api.predict([], boxed_tree([0, 0, 0]), quiet=True, overwrite=True)
    assert bool(blocks) == streamed  # the regions of the case, written as the box is put back in it
    predicted = sitk.ReadImage(str(workspace / "Dataset" / "CASE" / "PRED.mha"))
    assert predicted.GetSize() == image.GetSize() and predicted.GetPixelID() == sitk.sitkUInt8
    assert np.allclose(predicted.GetOrigin(), image.GetOrigin())
    assert not {"answer_box", "box_0"} & set(predicted.GetMetaDataKeys())  # the box is the way back's, not the file's
    np.testing.assert_array_equal(sitk.GetArrayFromImage(predicted), values > 2)
    for patch in ([10, 0, 0], [64, 0, 0]):  # a patch is not the case, nor is the case padded to one
        with pytest.raises(KonfAIError, match="box of its case"):
            api.predict([], boxed_tree(patch), quiet=True, overwrite=True)


def test_two_outputs_declared_boxes_of_one_group_are_refused_its_case_recording_one_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    twice = 'self.add_module("Above", Above(), in_branch=[0])\n        self.add_module("Again", Above(), in_branch=[0])'
    (tmp_path / "boxed_twice.py").write_text(BOXED.replace('self.add_module("Above", Above(), in_branch=[0])', twice))
    (tmp_path / "Dataset" / "CASE").mkdir(parents=True)
    image = sitk.GetImageFromArray(np.zeros((4, 5, 6), np.float32))
    sitk.WriteImage(image, str(tmp_path / "Dataset" / "CASE" / "IMAGE.mha"))
    tree = boxed_tree([0, 0, 0])
    tree["Predictor"]["Model"]["classpath"] = "boxed_twice:Net"
    outputs = tree["Predictor"]["outputs_dataset"]
    outputs["Again"] = {"OutputDataset": outputs["Above"]["OutputDataset"] | {"group": "AGAIN"}}
    with pytest.raises(KonfAIError, match="'Above' and 'Again' are both declared a box of their case"):
        api.predict([], tree, quiet=True, overwrite=True)


def test_a_box_answered_again_replaces_the_one_before_and_leaves_the_case_s_geometry() -> None:
    header = Attribute({"Origin": "[1. 2. 3.]"})
    prompted.boxed(None, None, (4, 5, 6), header)  # a run started again after its network answered answers once more
    prompted.boxed(torch.ones(1, 2, 3), [slice(1, 2), slice(0, 2), slice(3, 6)], (4, 5, 6), header)
    assert set(header) == {Crop.ANSWERED, "Origin"} and header["Origin"] == "[1. 2. 3.]"
    assert header.get_np_array(Crop.ANSWERED).tolist() == [1, 2, 0, 3, 3, 0]


def test_the_checkpoints_of_an_ensemble_answer_with_one_box_or_are_refused() -> None:
    header, at = Attribute(), [slice(1, 3), slice(0, 2), slice(3, 6)]
    prompted.boxed(torch.ones(2, 2, 3), at, (4, 5, 6), header)
    member = kept_module.MEMBER.set(1)
    try:
        prompted.boxed(torch.ones(2, 2, 3), at, (4, 5, 6), header)
        with pytest.raises(KonfAIError, match="different places"):  # of one shape: they would combine in silence
            prompted.boxed(torch.ones(2, 2, 3), [slice(0, 2), *at[1:]], (4, 5, 6), header)
    finally:
        kept_module.MEMBER.reset(member)


def test_cases_holding_different_numbers_of_points_are_never_batched_together() -> None:
    from types import SimpleNamespace

    from konfai.data.data_manager.sources import DataPrediction

    def points(count: int) -> SimpleNamespace:
        return SimpleNamespace(shapes=[[3]], base_shape=[count, 3])

    def stack(*managers: SimpleNamespace) -> bool:
        return DataPrediction.patches_stack(SimpleNamespace(patch=None, _managers={"PROMPT": list(managers)}))

    assert stack(points(2), points(2)) and not stack(points(1), points(2))


def test_a_case_on_demand_answers_an_index_as_torch_does_and_reads_what_it_takes() -> None:
    stored = torch.arange(2 * 5 * 6 * 7, dtype=torch.int16).reshape(2, 5, 6, 7)
    reads: list[tuple[slice, ...]] = []

    def read(region: tuple[slice, ...]) -> torch.Tensor:
        reads.append(region)
        return stored[(slice(None), *region)].clone()

    case, held = OnDemand(read, stored.shape, stored.dtype, stored.device, 3)[None], stored[None]
    assert case.shape == held.shape and case.dtype == held.dtype and case[0, 0].shape == held[0, 0].shape
    for lead in ((0, 1), (slice(0, 1),), (..., slice(None), slice(None), slice(None)), (None, 0, slice(None))):
        assert isinstance(case[lead], OnDemand) and case[lead].shape == held[lead].shape
    assert not reads  # its batch and its channels are taken without a read
    parts = [
        (0, 1, slice(2, 4)),
        (..., -1),
        (0, 0, 3),
        (0, slice(None), slice(1, 5, 2), 2, slice(-3, None)),
        (0, 0, np.int64(2), None, slice(None), slice(0, 1)),
        (0, 1, slice(4, 2)),
    ]
    for index in parts:
        reads.clear()
        assert torch.equal(case[index], held[index]) and not isinstance(case[index], OnDemand)
        assert all(any(side != slice(0, n) for side, n in zip(read, (5, 6, 7), strict=True)) for read in reads)
    assert torch.equal(case[0, 1][2:4], held[0, 1][2:4]) and reads[-1] == (slice(2, 4), slice(0, 6), slice(0, 7))
    with pytest.raises(IndexError):
        case[0, 2]
    writes = (
        lambda: case.add_(1),
        lambda: case[0].clamp_(0, 1),
        lambda: torch.neg(held, out=case),
        lambda: torch._foreach_add_([case], 1),
    )
    for write in writes:
        with pytest.raises(TypeError, match="clone"):
            write()
    with pytest.raises(TypeError, match="clone"):
        case[0, 0, 0] = 0
    # Anything else takes the case whole.
    assert torch.equal(case + 1, held + 1) and torch.equal(case[held > 100], held[held > 100])
    assert torch.equal(case.float(), held.float()) and np.array_equal(case[0, 0].numpy(), held[0, 0].numpy())
    assert torch.equal(torch.cat([case, held]), torch.cat([held, held])) and type(case.clone()) is torch.Tensor
    assert torch.equal(torch.from_dlpack(case), held)


BY_PARTS = """
import torch
from konfai.network import network
from konfai.network.prompted import boxed


class Around(torch.nn.Module):
    accepts_attributes = True
    reads_on_host = True

    def forward(self, image: torch.Tensor, attributes) -> torch.Tensor:
        volume = image[0, 0]
        middle = volume[volume.shape[0] // 2]  # one slice says where, then the region around it is read
        y, x = divmod(int(middle.argmax()), middle.shape[1])
        at = [slice(max(c - 4, 0), min(c + 4, n)) for c, n in zip((len(volume) // 2, y, x), volume.shape)]
        return boxed((volume[tuple(at)] > 0.5).to(torch.uint8), at, volume.shape, attributes[0][0])[None, None]


class Net(network.Network):
    full_precision_outputs = True

    def __init__(self, optimizer=None, schedulers=None, outputs_criterions=None) -> None:
        super().__init__(1, optimizer, schedulers, outputs_criterions, dim=3)
        self.add_module("Above", Around(), in_branch=[0])

    def downsampling_factor(self) -> None:
        return None
"""


def test_a_network_that_reads_by_parts_is_handed_its_case_prepared_where_it_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chain of the app's configuration runs on the parts the network indexes alone, and the answer goes back
    through its inverses: the mask of the same network handed the case prepared whole."""
    monkeypatch.chdir(tmp_path)
    values = (np.random.RandomState(0).rand(40, 48, 40) * 900 - 1000).astype(np.int16)
    values[14:27, 20:29, 12:23] = 400
    values[20, 24, 17] = 900
    image = sitk.GetImageFromArray(values)
    image.SetSpacing((0.8, 0.9, 1.5))
    image.SetOrigin((-30.0, 12.0, 5.0))
    (tmp_path / "Dataset" / "CASE").mkdir(parents=True)
    sitk.WriteImage(image, str(tmp_path / "Dataset" / "CASE" / "IMAGE.mha"))
    chain = {
        "TensorCast": {"dtype": "float32", "inverse": False},
        "Clip": {"min_value": "percentile:0.5", "max_value": 900, "save_clip_min": True, "save_clip_max": True},
        "Normalize": {"min_value": 0, "max_value": 1, "inverse": False},
        "Resample": {"spacing": [1.0, 1.0, 1.0], "inverse_interpolation": "nearest", "inverse": True},
        "Crop": {"shape": [50, 40, 30], "fill": 0.0, "inverse": True},
    }
    read: list[int] = []
    region = DatasetManager._landed_region
    monkeypatch.setattr(
        DatasetManager,
        "_landed_region",
        lambda self, source, at, a: (
            read.append(int(np.prod([s.stop - s.start for s in at]))),
            region(self, source, at, a),
        )[1],
    )
    masks = []
    for by_parts in (False, True):
        read.clear()
        name = f"by_parts_{by_parts}"
        (tmp_path / f"{name}.py").write_text(BY_PARTS.replace("reads_on_host = True", f"reads_on_host = {by_parts}"))
        tree = boxed_tree([0, 0, 0])
        tree["Predictor"]["Model"]["classpath"] = f"{name}:Net"
        tree["Predictor"]["Dataset"]["groups_src"]["IMAGE"]["groups_dest"]["IMAGE"] = _group(chain)
        workspace = api.predict([], tree, quiet=True, overwrite=True)
        masks.append(sitk.ReadImage(str(workspace / "Dataset" / "CASE" / "PRED.mha")))
        assert (max(read, default=0) < 50 * 40 * 30) == by_parts
    assert read == [1, 40 * 30, 8 * 8 * 8]  # a voxel for the type, the slice, the region
    whole, parts = (sitk.GetArrayFromImage(mask) for mask in masks)
    assert parts.shape == values.shape and parts.sum() > 100 and np.array_equal(whole, parts)
    assert np.allclose(masks[1].GetOrigin(), image.GetOrigin()) and np.allclose(
        masks[1].GetSpacing(), image.GetSpacing()
    )


KEEPS = """
import torch
from konfai.network import network
from konfai.network.prompted import of_image


class Scaled(torch.nn.Module):
    accepts_attributes = True
    reads_on_host = True

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))

    def forward(self, image: torch.Tensor, attributes) -> torch.Tensor:
        return of_image(attributes[0][0], "encoding", lambda: image * self.scale) + 0


class Same(torch.nn.Module):
    reads_on_host = True

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return image


class Net(network.Network):
    full_precision_outputs = True

    def __init__(self, optimizer=None, schedulers=None, outputs_criterions=None) -> None:
        super().__init__(1, optimizer, schedulers, outputs_criterions, dim=3)
        self.add_module("Scaled", Scaled(), in_branch=[0], out_branch=[1])
        self.add_module("Same", Same(), in_branch=[0], out_branch=[2])

    def downsampling_factor(self) -> None:
        return None
"""


def test_what_is_kept_of_a_session_s_image_is_neither_another_member_s_nor_a_copy_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two members that scale the image by 1 and 3, on the image, its mirrored copy and its patches: twice the image,
    at every run, and an output that hands the unread image on is the image."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(tmp_path)
    (tmp_path / "keeps_net.py").write_text(KEEPS)
    from keeps_net import Net

    for scale in (1.0, 3.0):
        net = Net()
        torch.nn.init.constant_(net["Scaled"].scale, scale)
        torch.save({"Model": {net.get_name(): net.state_dict()}}, tmp_path / f"{scale}.pt")
    flip = {"data_augmentations": {"Flip": {"f_prob": [0, 0, 1], "prob": 1}}, "nb": 1}
    values, header = np.random.RandomState(0).rand(1, 4, 5, 6).astype(np.float32), _geometry()
    header["ImageToken"] = "ct"
    for patch, augmentations in (([0, 0, 0], None), ([0, 0, 0], {"DataAugmentation_0": flip}), ([2, 3, 3], None)):
        tree = boxed_tree(patch)["Predictor"]
        tree["Model"]["classpath"], tree["combine"] = "keeps_net:Net", "Mean"
        tree["Dataset"]["groups_src"]["IMAGE"]["groups_dest"]["IMAGE"] = _group({"TensorCast": {"dtype": "float32"}})
        output = {"dataset_filename": "Dataset:mha", "same_as_group": "IMAGE:IMAGE", "reduction": "Mean"}
        tree["outputs_dataset"] = {name: {"OutputDataset": {**output, "group": name}} for name in ("Scaled", "Same")}
        tree["Dataset"]["augmentations"] = augmentations
        with api.PredictionSession(["1.0.pt", "3.0.pt"], {"Predictor": tree}) as session:
            for _ in range(2):
                answer = session.run({"CASE": {"IMAGE": (values, header)}})["CASE"]
                np.testing.assert_allclose(answer["Scaled"][0], 2 * values, rtol=1e-6)
                np.testing.assert_allclose(answer["Same"][0], values, rtol=1e-6)


def test_a_case_is_left_unread_only_where_its_patch_is_the_case_as_it_lies(tmp_path: Path) -> None:
    dataset = Dataset(tmp_path / "D", "mha")
    dataset.write("CT", "A", np.zeros((1, 1, 7, 8), np.int16), _geometry())
    for patch, stages, unread in (
        ([0, 0, 0], [TensorCast("float32")], True),
        ([0, 0, 0], [], False),  # handed as its store holds it
        ([1, 0, 0], [TensorCast("float32")], False),  # a 2D network's: the slice axis goes
        ([1, 4, 8], [TensorCast("float32")], False),
        ([4, 7, 8], [TensorCast("float32")], False),  # padded
    ):
        manager = DatasetManager(0, "CT", "CT", "A", dataset, DatasetPatch(patch), stages, [])
        expected = manager.get_data(0, 0, [], True)
        manager.on_demand = torch.device("cpu")
        handed = manager.get_data(0, 0, [], True)
        assert isinstance(handed, OnDemand) == unread and torch.equal(handed, expected)


def test_a_case_the_network_fails_to_read_is_set_aside_and_the_others_go_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "by_parts_cut.py").write_text(BY_PARTS)
    for case in ("CUT", "GOOD"):
        (tmp_path / "Dataset" / case).mkdir(parents=True)
        values = np.random.RandomState(0).rand(20, 24, 24).astype(np.float32)
        sitk.WriteImage(sitk.GetImageFromArray(values), str(tmp_path / "Dataset" / case / "IMAGE.mha"))
    cut = tmp_path / "Dataset" / "CUT" / "IMAGE.mha"
    cut.write_bytes(cut.read_bytes()[: cut.stat().st_size // 3])  # its first voxel reads, not its middle slice
    tree = boxed_tree([0, 0, 0])
    tree["Predictor"]["Model"]["classpath"] = "by_parts_cut:Net"
    tree["Predictor"]["Dataset"]["groups_src"]["IMAGE"]["groups_dest"]["IMAGE"] = _group(
        {"TensorCast": {"dtype": "float32", "inverse": False}}
    )
    with pytest.raises(CaseReadError, match="have no prediction: CUT"):
        api.predict([], tree, quiet=True, overwrite=True)
    assert [path.parent.name for path in tmp_path.glob("Predictions/BOXED/Dataset/*/PRED.mha")] == ["GOOD"]


def test_a_session_run_after_one_that_set_a_case_aside_reads_its_own_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "boxed_net.py").write_text(BOXED)
    get_infos = Dataset.get_infos

    def unreadable(dataset: Dataset, group: str, name: str):  # the first run's case cannot be read
        if name.startswith("BAD"):
            raise CaseReadError("unreadable")
        return get_infos(dataset, group, name)

    monkeypatch.setattr(Dataset, "get_infos", unreadable)
    values = np.full((1, 6, 7, 8), 3, np.float32)
    with api.PredictionSession([], boxed_tree([0, 0, 0])) as session:
        with pytest.raises(CaseReadError, match="None of the 1 case"):
            session.run({"BAD": {"IMAGE": (values, _geometry())}})
        assert session.run({"A": {"IMAGE": (values, _geometry())}})["A"]["PRED"][0].all()


def test_a_session_s_output_does_not_pass_for_the_image_it_is_made_of(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What is kept of an image goes by its token: an output handed back as the next run's input is another image."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "boxed_net.py").write_text(BOXED)
    header = _geometry()
    header["ImageToken"] = "ct"
    values = np.full((1, 6, 7, 8), 3, np.float32)
    with api.PredictionSession([], boxed_tree([0, 0, 0])) as session:
        mask, attributes = session.run({"A": {"IMAGE": (values, header)}})["A"]["PRED"]
    assert mask.all() and "ImageToken" not in attributes and "ImageToken" in header
