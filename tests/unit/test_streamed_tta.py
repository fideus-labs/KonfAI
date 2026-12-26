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

"""Streamed test-time augmentation: the slab-synchronized cross-copy reduce.

A TTA case streams when every copy's un-augment acts slab by slab (a draw whose declared remap fixes
the slab axis): each copy keeps its own sliding-window accumulator, a :class:`SlabAligner` holds the
copies' finalized slabs until the slowest frontier passes, and the joint interval runs the SAME
per-copy head and reduction call as the whole-volume ``get_output``: which is why the streamed
output must equal the assembled one bit for bit, for every reduction (Mean, Median, Concat), blend,
and dtype. A draw that moves the slab axis (a z-flip) must refuse and fall back, transparently."""

from pathlib import Path
from typing import ClassVar, cast

import numpy as np
import pytest
import torch
from konfai import api
from konfai.data.augmentation import Brightness, DataAugmentationsList, Flip, Permute
from konfai.data.data_manager import DatasetIter
from konfai.data.data_manager.order import _interleaved_case_entries
from konfai.data.patching import DatasetManager, DatasetPatch, Gaussian, SlabAligner
from konfai.data.reduction import Concat, Mean, Median
from konfai.data.transform import Flip as FlipTransform
from konfai.data.transform import InferenceStack, LocalityKind, Sum
from konfai.predictor import OutputDataset
from konfai.predictor import output as output_module
from konfai.utils.dataset import Attribute, Dataset
from konfai.utils.errors import KonfAIError
from oracle_support import geometry

SHAPE = [6, 4, 3]
PATCH_SIZE = [2, 4, 3]
OVERLAP = 1


def _augmentations(
    augmentation, nb: int = 1, shape: list[int] | None = None, case_index: int = 0
) -> DataAugmentationsList:
    """A one-augmentation list with its draw made for ``case_index`` (prob 1, so every copy is selected)."""
    augmentation.load(1.0)
    augmentations = DataAugmentationsList(nb=nb, data_augmentations={})
    augmentations.data_augmentations = [augmentation]
    augmentation.state_init(case_index, [list(shape or SHAPE) for _ in range(nb)], [Attribute() for _ in range(nb)])
    return augmentations


# --------------------------------------------------------------------------------------
# Byte-identity: the slab-synchronized reduce equals the whole-volume path, per reduction.
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reduction", "dtype", "patch_combine"),
    [
        (Mean(), torch.float32, Gaussian()),
        (Mean(), torch.float16, None),
        (Median(), torch.float32, Gaussian()),
        (Median(), torch.float16, None),
    ],
)
def test_streamed_tta_flip_matches_whole_volume(
    tmp_path, monkeypatch, drive_tta, reduction, dtype, patch_combine
) -> None:
    # An in-plane flip (y and x, never z): the copies' un-augment is slab-parallel, so the case must
    # stream (the whole-volume path never fires) and still match the assembled reference bit for bit.
    kwargs = {"reduction": reduction, "dtype": dtype, "patch_combine": patch_combine}
    streamed, whole_volume = drive_tta(
        tmp_path / "streamed", monkeypatch, augmentation=Flip(f_prob=[0, 1, 1]), streamed=True, **kwargs
    )
    assert not whole_volume, "the TTA case should have streamed"
    reference, whole_volume = drive_tta(
        tmp_path / "reference", monkeypatch, augmentation=Flip(f_prob=[0, 1, 1]), streamed=False, **kwargs
    )
    assert whole_volume
    assert streamed.dtype == reference.dtype
    assert torch.equal(streamed, reference)


def test_streamed_tta_vector_field_flip_matches_whole_volume(tmp_path, monkeypatch, drive_tta) -> None:
    # A displacement field's un-flip negates the mirrored components voxel by voxel, which a slab does
    # on its own: three components on a 3-D grid, so the negation fires.
    kwargs = {"augmentation": Flip(f_prob=[0, 1, 1], vector_field=True), "channels": 3}
    streamed, whole_volume = drive_tta(tmp_path / "streamed", monkeypatch, streamed=True, **kwargs)
    assert not whole_volume, "the TTA case should have streamed"
    reference, _ = drive_tta(tmp_path / "reference", monkeypatch, streamed=False, **kwargs)
    assert torch.equal(streamed, reference)


def test_streamed_tta_concat_layout_matches_whole_volume(tmp_path, monkeypatch, drive_tta) -> None:
    # reduce=Concat keeps the copies as leading blocks for after_reduction to merge (the documented
    # contract): the streamed prefix must hand Sum the same [T, C, ...] layout, slab by slab.
    kwargs = {"reduction": Concat(), "after": [Sum(dim=0)]}
    streamed, whole_volume = drive_tta(
        tmp_path / "streamed", monkeypatch, augmentation=Flip(f_prob=[0, 1, 1]), streamed=True, **kwargs
    )
    assert not whole_volume
    reference, _ = drive_tta(
        tmp_path / "reference", monkeypatch, augmentation=Flip(f_prob=[0, 1, 1]), streamed=False, **kwargs
    )
    assert torch.equal(streamed, reference)


def test_streamed_tta_composes_with_a_region_pipe(tmp_path, monkeypatch, drive_tta) -> None:
    # TTA reduce feeding the write dispatcher's region pipe: the forward Flip on the slab axis leaves
    # a z-mirror inverse in the finalize chain, streamed AFTER the cross-copy reduction. Both layers
    # of the machinery compose without either knowing about the other.
    kwargs = {"transforms": [FlipTransform("0", inverse=True)]}
    streamed, whole_volume = drive_tta(
        tmp_path / "streamed", monkeypatch, augmentation=Flip(f_prob=[0, 1, 1]), streamed=True, **kwargs
    )
    assert not whole_volume
    reference, _ = drive_tta(
        tmp_path / "reference", monkeypatch, augmentation=Flip(f_prob=[0, 1, 1]), streamed=False, **kwargs
    )
    assert torch.equal(streamed, reference)


def test_light_tta_case_takes_the_whole_volume_path_by_the_worth_gate(tmp_path, monkeypatch, drive_tta, capsys) -> None:
    # A TTA case whose assembled accumulators are a sliver of allocatable memory has nothing for the
    # slab-synchronized reduce to save: the worth gate routes it whole-volume, output unchanged, and
    # the fallback is said once (a silent one would hide that a large case pays it).
    streamed, whole_volume = drive_tta(
        tmp_path / "gated", monkeypatch, augmentation=Flip(f_prob=[0, 1, 1]), streamed=True, worth_gate=True
    )
    assert whole_volume, "a toy TTA case should not pay the streamed reduce"
    reference, _ = drive_tta(tmp_path / "reference", monkeypatch, augmentation=Flip(f_prob=[0, 1, 1]), streamed=False)
    assert torch.equal(streamed, reference)
    assert capsys.readouterr().out.count("takes the whole-volume path") == 1


def test_streamed_tta_slab_axis_flip_falls_back_to_whole_volume(tmp_path, monkeypatch, drive_tta) -> None:
    # A z-flip mirrors the slab order: finalizing output slab 0 would need the copy's LAST patch, so
    # the gate must refuse and the case must complete through the whole-volume path, transparently.
    streamed, whole_volume = drive_tta(
        tmp_path / "streamed", monkeypatch, augmentation=Flip(f_prob=[1, 0, 0]), streamed=True
    )
    assert whole_volume, "a slab-axis flip must fall back to the whole-volume path"
    reference, _ = drive_tta(tmp_path / "reference", monkeypatch, augmentation=Flip(f_prob=[1, 0, 0]), streamed=False)
    assert torch.equal(streamed, reference)


NET = """
import torch
from konfai.data.transform import LocalityKind, PatchLocality, TransformInverse
from konfai.network import network


class Scaled(TransformInverse):  # its way back writes into what it is handed
    def patch_locality(self, cache_attribute):
        return PatchLocality(LocalityKind.POINTWISE)

    def __call__(self, name, tensor, cache_attribute):
        return (tensor - 1) / 4

    def inverse(self, name, tensor, cache_attribute):
        return tensor.mul_(4).add_(1)


class Sums(torch.nn.Module):  # along each axis: every mirror of the window answers otherwise
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x.cumsum(2).cumsum(4), x.cumsum(3)], 1)


class Net(network.Network):
    def __init__(self, optimizer=None, schedulers=None, outputs_criterions=None) -> None:
        super().__init__(1, optimizer, schedulers, outputs_criterions, dim=3)
        self.add_module("Sums", Sums(), in_branch=[0])
"""


@pytest.mark.parametrize("patch", [[8, 16, 16], [4, 16, 16]], ids=["one window", "two along the slabs"])
def test_a_window_of_a_case_and_its_mirrors_are_prepared_once_and_put_back_by_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patch: list[int]
) -> None:
    """A copy mirrored along the slabs keeps the case off them, not off the blocks its way back makes of it; and the
    copies share the window the chain lands, read once from the store and never from the whole case."""
    sitk = pytest.importorskip("SimpleITK")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "net.py").write_text(NET)
    image = sitk.GetImageFromArray(np.random.RandomState(0).rand(20, 48, 40).astype(np.float32))
    image.SetSpacing((0.8, 0.9, 2.5))
    image.SetOrigin((-30.0, 12.0, 5.0))
    (tmp_path / "Dataset" / "CASE").mkdir(parents=True)
    sitk.WriteImage(image, str(tmp_path / "Dataset" / "CASE" / "IMAGE.mha"))
    chain = {
        "Resample": {"spacing": [1.0, 1.0, 2.0], "inverse": True},
        "Crop": {"shape": [8, 16, 16], "fill": 0.0, "inverse": True},
        "net:Scaled": {"inverse": True},
    }
    group = {"transforms": chain, "patch_transforms": None, "is_input": True}
    flips = {"Flip": {"f_prob": [0.5, 0.5, 0.5], "prob": 1}}
    output = {"dataset_filename": "Dataset:mha", "group": "PRED", "same_as_group": "IMAGE:IMAGE", "reduction": "Mean"}
    tree = {
        "Predictor": {
            "train_name": "MIRRORS",
            "Model": {"classpath": "net:Net"},
            "Dataset": {
                "dataset_filenames": ["./Dataset:a:mha"],
                "groups_src": {"IMAGE": {"groups_dest": {"IMAGE": group}}},
                "Patch": {"patch_size": patch, "overlap": 0},
                "batch_size": 1,
                "num_workers": 0,
                "augmentations": {"DataAugmentation_0": {"data_augmentations": flips, "nb": 7}},
            },
            "outputs_dataset": {"Sums": {"OutputDataset": output}},
        }
    }
    read: list[int] = []
    blocks: list[int] = []
    read_slice, read_whole, write = Dataset.read_data_slice, Dataset.read_data, OutputDataset._write_stream_block

    def slice_of(self, group, name, slices):
        data, attributes = read_slice(self, group, name, slices)
        read.append(data.size)
        return data, attributes

    def whole(self, group, name):
        data, attributes = read_whole(self, group, name)
        read.append(data.size)
        return data, attributes

    def block(self, index, target, values, attribute):
        blocks.append(values.numel())
        write(self, index, target, values, attribute)

    monkeypatch.setattr(Dataset, "read_data_slice", slice_of)
    monkeypatch.setattr(Dataset, "read_data", whole)
    monkeypatch.setattr(OutputDataset, "_write_stream_block", block)
    monkeypatch.setattr(output_module, "SLAB_VOXELS", 1 << 13)

    def predicted():
        read.clear(), blocks.clear()
        workspace = api.predict([], tree, quiet=True, overwrite=True)
        return sitk.ReadImage(str(workspace / "Dataset" / "CASE" / "PRED.mha"))

    by_parts = predicted()
    stored = 20 * 48 * 40
    assert len(read) == 1 and read[0] < stored / 4
    assert len(blocks) > 2 and max(blocks) <= 1 << 13 and sum(blocks) == 2 * stored

    monkeypatch.setenv("KONFAI_STREAMED_WRITES", "0")
    monkeypatch.setattr(DatasetManager, "landing", lambda self: None)
    reference = predicted()
    assert read == [stored] and not blocks
    assert by_parts.GetOrigin() == reference.GetOrigin() and by_parts.GetSpacing() == reference.GetSpacing()
    assert set(by_parts.GetMetaDataKeys()) == set(reference.GetMetaDataKeys())
    np.testing.assert_array_equal(sitk.GetArrayFromImage(by_parts), sitk.GetArrayFromImage(reference))


def test_a_case_in_one_block_its_final_stages_make_many_times_larger_is_put_back_by_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one-block shortcut is sized on what the way back writes, not on the case it is handed: a padding to three
    times each side is written by blocks, as a whole write of it would hold it all."""
    sitk = pytest.importorskip("SimpleITK")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "net.py").write_text(NET)
    image = sitk.GetImageFromArray(np.random.RandomState(0).rand(8, 16, 16).astype(np.float32))
    (tmp_path / "Dataset" / "CASE").mkdir(parents=True)
    sitk.WriteImage(image, str(tmp_path / "Dataset" / "CASE" / "IMAGE.mha"))
    group = {"transforms": None, "patch_transforms": None, "is_input": True}
    flips = {"Flip": {"f_prob": [0.5, 0.5, 0.5], "prob": 1}}  # mirrored along the slabs: the case is assembled whole
    padded = {"Padding": {"padding": [16, 16, 16, 16, 8, 8], "inverse": False}}
    output = {"dataset_filename": "Dataset:mha", "group": "PRED", "same_as_group": "IMAGE:IMAGE", "reduction": "Mean"}
    tree = {
        "Predictor": {
            "train_name": "PADDED",
            "Model": {"classpath": "net:Net"},
            "Dataset": {
                "dataset_filenames": ["./Dataset:a:mha"],
                "groups_src": {"IMAGE": {"groups_dest": {"IMAGE": group}}},
                "Patch": {"patch_size": [8, 16, 16], "overlap": 0},
                "batch_size": 1,
                "num_workers": 0,
                "augmentations": {"DataAugmentation_0": {"data_augmentations": flips, "nb": 3}},
            },
            "outputs_dataset": {"Sums": {"OutputDataset": output | {"final_transforms": padded}}},
        }
    }
    blocks: list[int] = []
    write = OutputDataset._write_stream_block

    def block(self, index, target, values, attribute):
        blocks.append(values.numel())
        write(self, index, target, values, attribute)

    monkeypatch.setattr(OutputDataset, "_write_stream_block", block)
    stored, slab = 2 * 8 * 16 * 16, 1 << 13
    monkeypatch.setattr(output_module, "SLAB_VOXELS", slab)
    workspace = api.predict([], tree, quiet=True, overwrite=True)
    assert stored <= slab and blocks and max(blocks) <= slab and sum(blocks) == 2 * 24 * 48 * 48
    by_blocks = sitk.GetArrayFromImage(sitk.ReadImage(str(workspace / "Dataset" / "CASE" / "PRED.mha")))
    monkeypatch.setenv("KONFAI_STREAMED_WRITES", "0")
    monkeypatch.setattr(DatasetManager, "landing", lambda self: None)
    blocks.clear()
    workspace = api.predict([], tree, quiet=True, overwrite=True)
    whole = sitk.GetArrayFromImage(sitk.ReadImage(str(workspace / "Dataset" / "CASE" / "PRED.mha")))
    assert not blocks
    np.testing.assert_array_equal(by_blocks, whole)


@pytest.mark.parametrize("after", [None, {"Sum": {"dim": 0}}])
def test_a_concat_of_the_copies_needs_a_stage_that_takes_the_stack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after: dict | None
) -> None:
    """Concat leaves [copies, C, ...], which no image holds: refused unless an after-reduction stage takes it."""
    sitk = pytest.importorskip("SimpleITK")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "net.py").write_text(NET)
    (tmp_path / "Dataset" / "CASE").mkdir(parents=True)
    image = sitk.GetImageFromArray(np.random.RandomState(0).rand(4, 8, 8).astype(np.float32))
    sitk.WriteImage(image, str(tmp_path / "Dataset" / "CASE" / "IMAGE.mha"))
    group = {"transforms": None, "patch_transforms": None, "is_input": True}
    output = {
        "dataset_filename": "Dataset:mha",
        "group": "PRED",
        "same_as_group": "IMAGE:IMAGE",
        "reduction": "Concat",
        "after_reduction_transforms": after,
    }
    flips = {"Flip": {"f_prob": [0, 1, 1], "prob": 1}}
    tree = {
        "Predictor": {
            "train_name": "CONCAT",
            "Model": {"classpath": "net:Net"},
            "Dataset": {
                "dataset_filenames": ["./Dataset:a:mha"],
                "groups_src": {"IMAGE": {"groups_dest": {"IMAGE": group}}},
                "Patch": {"patch_size": [4, 8, 8], "overlap": 0},
                "batch_size": 1,
                "num_workers": 0,
                "augmentations": {"DataAugmentation_0": {"data_augmentations": flips, "nb": 1}},
            },
            "outputs_dataset": {"Sums": {"OutputDataset": output}},
        }
    }
    if after is None:
        with pytest.raises(KonfAIError, match="Concat"):
            api.predict([], tree, quiet=True, overwrite=True)
    else:
        written = api.predict([], tree, quiet=True, overwrite=True) / "Dataset" / "CASE" / "PRED.mha"
        assert sitk.ReadImage(str(written)).GetDimension() == 3


def test_a_batch_run_that_fails_past_a_written_slab_leaves_no_partial_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that fails while a case's output is half written by slabs (here a later window's forward) aborts that
    output's sink, whatever failed: no partial entry is left for a rerun to take, nor the file it was staged in."""
    sitk = pytest.importorskip("SimpleITK")
    monkeypatch.chdir(tmp_path)
    failing = "\n_calls = [0]\n\n\ndef _fail(x):\n    _calls[0] += 1\n    if _calls[0] == 5:\n"
    failing += '        raise RuntimeError("the fifth window fails")\n    return x\n'
    (tmp_path / "failing_net.py").write_text(
        NET.replace("class Sums(", failing + "\n\nclass Sums(", 1).replace(
            "        return torch.cat(", "        x = _fail(x)\n        return torch.cat(", 1
        )
    )
    image = sitk.GetImageFromArray(np.random.RandomState(0).rand(32, 16, 16).astype(np.float32))
    (tmp_path / "Dataset" / "CASE").mkdir(parents=True)
    sitk.WriteImage(image, str(tmp_path / "Dataset" / "CASE" / "IMAGE.mha"))
    group = {"transforms": None, "patch_transforms": None, "is_input": True}
    output = {"dataset_filename": "Dataset:mha", "group": "PRED", "same_as_group": "IMAGE:IMAGE", "reduction": "Mean"}
    tree = {
        "Predictor": {
            "train_name": "FAILING",
            "Model": {"classpath": "failing_net:Net"},  # a module of its own: the others' net is imported already
            "Dataset": {
                "dataset_filenames": ["./Dataset:a:mha"],
                "groups_src": {"IMAGE": {"groups_dest": {"IMAGE": group}}},
                "Patch": {"patch_size": [4, 16, 16], "overlap": 0},
                "batch_size": 1,
                "num_workers": 0,
            },
            "outputs_dataset": {"Sums": {"OutputDataset": output}},
        }
    }
    blocks: list[int] = []
    write = OutputDataset._write_stream_block

    def block(self, index, target, values, attribute):
        blocks.append(values.numel())
        write(self, index, target, values, attribute)

    monkeypatch.setattr(OutputDataset, "_write_stream_block", block)
    monkeypatch.setattr(output_module, "SLAB_VOXELS", 1 << 10)
    monkeypatch.setenv("KONFAI_STREAM_WORTH_THRESHOLD", "0")  # a case this light streams too
    with pytest.raises(RuntimeError, match="the fifth window fails"):
        api.predict([], tree, quiet=True, overwrite=True)
    assert blocks  # a slab was written before the run failed
    assert not [path for path in tmp_path.rglob("*") if "PRED" in path.name]  # rglob ignores case on Windows


# --------------------------------------------------------------------------------------
# The gate: slab-parallelism is read from the augmentation's own declarations.
# --------------------------------------------------------------------------------------


def _gate(augmentation, nb: int = 1) -> bool:
    augmentations = _augmentations(augmentation, nb=nb)

    class DummyManager:
        index = 0
        shapes: ClassVar[list[list[int]]] = [list(SHAPE)] * (nb + 1)

    class DummyDatasetIter:
        data_augmentations_list: ClassVar[list[DataAugmentationsList]] = [augmentations]

        @staticmethod
        def get_dataset_from_index(group_dest: str, index: int):
            return DummyManager()

    output_dataset = OutputDataset.__new__(OutputDataset)
    output_dataset.nb_data_augmentation = nb + 1
    output_dataset.group_dest = "dest"
    return output_dataset._tta_streamable(cast(DatasetIter, DummyDatasetIter()), 0, geometry())


def test_gate_reads_the_draw_declarations() -> None:
    # In-plane flips fix every slab; a z-flip mirrors them; Permute always moves the slab axis
    # (its two generators both displace z); a per-voxel colour draw inverts per voxel.
    assert _gate(Flip(f_prob=[0, 1, 1]))
    assert not _gate(Flip(f_prob=[1, 0, 0]))
    assert not _gate(Permute(prob_permute=None), nb=2)
    assert _gate(Brightness(b_std=0.5))


# --------------------------------------------------------------------------------------
# SlabAligner: pure interval arithmetic over ordered emitters.
# --------------------------------------------------------------------------------------


def test_aligner_single_stream_passes_slabs_through() -> None:
    aligner = SlabAligner(1)
    slab = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    emitted = aligner.push(0, [(slice(0, 3), slab)], finished=False)
    assert len(emitted) == 1
    interval, rows = emitted[0]
    assert interval == slice(0, 3) and list(rows) == [0]
    assert torch.equal(rows[0], slab), "a lone stream's rows must be the slab itself"
    assert not aligner.complete
    aligner.push(0, [], finished=True)
    assert aligner.complete


def test_aligner_joint_intervals_carry_every_stream_and_stay_bounded() -> None:
    z = 8
    streams = [torch.randn(1, z, 2), torch.randn(1, z, 2)]
    partitions = {0: [2, 5, 8], 1: [1, 3, 4, 8]}  # deliberately skewed emission boundaries
    aligner = SlabAligner(2)
    outputs = {0: [], 1: []}
    consumed = 0
    for step in range(max(len(p) for p in partitions.values())):
        for stream, cuts in partitions.items():
            if step >= len(cuts):
                continue
            start = 0 if step == 0 else cuts[step - 1]
            stop = cuts[step]
            emitted = aligner.push(stream, [(slice(start, stop), streams[stream][:, start:stop])], finished=stop == z)
            for interval, rows in emitted:
                assert interval.start == consumed, "intervals must tile the axis in order"
                assert sorted(rows) == [0, 1]
                for key, block in rows.items():
                    outputs[key].append(block)
                consumed = interval.stop
            # Nothing beyond the slowest frontier is buffered once emitted rows are pruned.
            for pending in aligner._pending.values():
                assert all(start + slab.shape[1] > consumed for start, slab in pending)
    assert consumed == z and aligner.complete
    for key, stream_volume in enumerate(streams):
        assert torch.equal(torch.cat(outputs[key], dim=1), stream_volume)


# --------------------------------------------------------------------------------------
# The prediction mapping: copies advance together along the slab axis.
# --------------------------------------------------------------------------------------


def test_streamed_inference_stack_writes_the_stack_region_by_region(tmp_path, monkeypatch, drive_tta) -> None:
    # InferenceStack declares SLAB: per-voxel member reduction plus a per-region side write of the
    # stack. Fed through the streamed prefix it must produce the same main output AND the same stack
    # entry as the whole-volume call: here on a TTA Concat chain, where the stack holds both copies.
    def run(where: str, streamed: bool):
        stack = InferenceStack("", "stack", mode="Seg")
        streamed_out, whole_volume = drive_tta(
            tmp_path / where,
            monkeypatch,
            augmentation=Flip(f_prob=[0, 1, 1]),
            streamed=streamed,
            reduction=Concat(),
            after=[stack],
        )
        stack_data, _ = Dataset(f"{tmp_path / where}/output.h5", "h5").read_data("stack", "CASE_000")
        return streamed_out, torch.from_numpy(stack_data), whole_volume

    assert InferenceStack("", "stack").patch_locality(Attribute()).kind is LocalityKind.SLAB
    got, got_stack, whole_volume = run("streamed", streamed=True)
    assert not whole_volume, "a SLAB stage must not force the whole-volume path"
    want, want_stack, _ = run("reference", streamed=False)
    assert torch.equal(got, want)
    assert torch.equal(got_stack, want_stack)


def test_a_mask_after_reduction_streams_and_reads_its_slab_of_the_mask(tmp_path, monkeypatch, drive_tta) -> None:
    # Mask is per-voxel and reads a companion volume: on the writer it is told where the slab sits
    # (stream_region) and reads that part of the mask, so it keeps the case streamed and lands the
    # same bytes as the whole-volume call.
    sitk = pytest.importorskip("SimpleITK")
    from konfai.data.transform import Argmax, Mask

    mask = (np.random.default_rng(5).random((6, 4, 3)) > 0.5).astype(np.uint8)
    sitk.WriteImage(sitk.GetImageFromArray(mask), str(tmp_path / "mask.mha"))

    def run(where: str, streamed: bool):
        return drive_tta(
            tmp_path / where,
            monkeypatch,
            augmentation=Flip(f_prob=[0, 1, 1]),
            streamed=streamed,
            reduction=Mean(),
            after=[Argmax(0), Mask(path=str(tmp_path / "mask.mha"), value_outside=-9)],
        )

    assert Mask(path="x").patch_locality(Attribute()).kind is LocalityKind.POINTWISE
    got, whole_volume = run("streamed", streamed=True)
    assert not whole_volume, "a per-voxel stage reading a companion must not force the whole-volume path"
    want, _ = run("reference", streamed=False)
    assert torch.equal(got, want)
    assert (got.numpy()[0][mask == 0] == -9).all()


def test_a_mask_behind_a_region_stage_streams_and_reads_its_region_of_the_mask(
    tmp_path, monkeypatch, drive_tta
) -> None:
    # Behind a region stage (Dilate, a halo) the Mask runs inside the write pipe, not the per-slab
    # prefix: it must still be told where its block sits, as the read side's dispatcher tells it.
    sitk = pytest.importorskip("SimpleITK")
    from konfai.data.transform import Argmax, Dilate, Mask

    mask = (np.random.default_rng(7).random((6, 4, 3)) > 0.5).astype(np.uint8)
    sitk.WriteImage(sitk.GetImageFromArray(mask), str(tmp_path / "mask.mha"))

    def run(where: str, streamed: bool):
        return drive_tta(
            tmp_path / where,
            monkeypatch,
            augmentation=Flip(f_prob=[0, 1, 1]),
            streamed=streamed,
            reduction=Mean(),
            after=[Argmax(0), Dilate(1), Mask(path=str(tmp_path / "mask.mha"), value_outside=-9)],
        )

    told, pipes = [], []
    region_call, build_pipe = Mask.stream_region, OutputDataset._make_pipe_state

    def stream_region(self, *args, **kwargs):
        told.append(args[2])
        return region_call(self, *args, **kwargs)

    def make_pipe_state(self, *args, **kwargs):
        pipes.append(build_pipe(self, *args, **kwargs))
        return pipes[-1]

    monkeypatch.setattr(Mask, "stream_region", stream_region)
    monkeypatch.setattr(OutputDataset, "_make_pipe_state", make_pipe_state)
    got, whole_volume = run("streamed", streamed=True)
    assert not whole_volume, "a Mask behind a region stage must not force the whole-volume path"
    assert pipes and all(state is not None for state in pipes), "the case must stream through the pipe"
    assert told, "the Mask must be told where its block sits"
    want, _ = run("reference", streamed=False)
    assert torch.equal(got, want)


def test_streamed_inference_stack_buffers_when_the_sink_refuses_regions(tmp_path, monkeypatch, drive_tta) -> None:
    # A destination that cannot serve region writes must not lose the stack: the SLAB stage buffers
    # and writes classically at the last slab: the whole-volume path's memory, never a missing file.
    stack = InferenceStack(f"{tmp_path}/stack_only.h5:h5", "stack", mode="Seg")
    stack.dataset.open_data_stream = lambda *args, **kwargs: None  # type: ignore[union-attr,method-assign]
    written, whole_volume = drive_tta(
        tmp_path / "streamed",
        monkeypatch,
        augmentation=Flip(f_prob=[0, 1, 1]),
        streamed=True,
        reduction=Concat(),
        after=[stack],
    )
    assert not whole_volume
    stack_data, _ = Dataset(f"{tmp_path}/stack_only.h5", "h5").read_data("stack", "CASE_000")
    # The full stack: both copies, over the case's whole spatial extent.
    assert stack_data.shape == (2, *written.shape[1:])


def test_streamed_tta_binds_the_draw_by_the_manager_case_index(tmp_path, monkeypatch, drive_tta) -> None:
    # A DDP shard remaps case indices to loader-local ones, but the draw was made under the manager's
    # own index: the only key ``who_index`` holds. Both paths must un-augment through it: with the
    # local index (0 here) the state lookup has no entry at all.
    streamed, whole_volume = drive_tta(
        tmp_path / "streamed", monkeypatch, augmentation=Flip(f_prob=[0, 1, 1]), streamed=True, case_index=7
    )
    assert not whole_volume
    reference, _ = drive_tta(
        tmp_path / "reference", monkeypatch, augmentation=Flip(f_prob=[0, 1, 1]), streamed=False, case_index=7
    )
    assert torch.equal(streamed, reference)


def test_streamed_inference_stack_aborts_its_sink_when_the_case_dies(monkeypatch) -> None:
    # A case that dies between slabs must not leave the stack's region sink open: the dispatcher's
    # error path calls stream_abort, which closes and drops whatever the stage held for the case.
    class _Sink:
        aborted = False

        def write_slice(self, target, array):
            del target, array

        def abort(self, error=None):
            # The partial stack must be REMOVED, never finalized under its final name.
            _Sink.aborted = True

    stack = InferenceStack("", "stack", mode="Seg")
    stack._stack_sinks["CASE_000"] = cast(Dataset, _Sink())  # type: ignore[assignment]
    stack.stream_abort("CASE_000")
    assert _Sink.aborted and not stack._stack_sinks
    stack._stack_buffers["CASE_000"] = [np.zeros((1, 1, 1, 1), dtype=np.float32)]
    stack.stream_abort("CASE_000")
    assert not stack._stack_buffers


@pytest.mark.parametrize("streamed", [True, False], ids=["region sink", "buffered"])
@pytest.mark.parametrize("mode", ["Seg", "mean"])
def test_inference_stack_folds_copies_one_at_a_time_as_their_concatenation(
    tmp_path: Path, mode: str, streamed: bool
) -> None:
    """Folding the TTA copies as they come writes the stack and returns the mean the call over their
    concatenation does, through a region sink or, where the destination has none, a buffer."""
    copies = [torch.randn(1, 3 if mode == "Seg" else 1, 4, 5) for _ in range(4)]
    whole = InferenceStack(f"{tmp_path}/whole.h5:h5", "stack", mode=mode)
    folded = InferenceStack(f"{tmp_path}/folded.h5:h5", "stack", mode=mode)
    if not streamed:
        folded.dataset.open_data_stream = lambda *args, **kwargs: None  # type: ignore[union-attr,method-assign]

    expected = whole("CASE", torch.cat(copies), Attribute())
    got = folded.fold_copies("CASE", iter(copies), len(copies), Attribute())

    torch.testing.assert_close(got, expected)
    read = [Dataset(f"{tmp_path}/{name}.h5", "h5").read_data("stack", "CASE")[0] for name in ("whole", "folded")]
    np.testing.assert_array_equal(read[1], read[0])


@pytest.mark.parametrize(("shape", "patch_size"), [(SHAPE, PATCH_SIZE), ([3, 4, 6], [3, 4, 2])], ids=["z", "x"])
def test_interleaved_case_entries_order_copies_by_slab_start(shape: list[int], patch_size: list[int]) -> None:
    """The copies advance together along the axis the grid sweeps, the one the input streams its slabs on."""
    patch = DatasetPatch(patch_size=list(patch_size), overlap=OVERLAP)
    patch.load(list(shape), 0)
    patch.load(list(shape), 1)
    entries = [(a, p) for a in range(2) for p in range(patch.get_size(0))]
    ordered = _interleaved_case_entries([patch, patch], entries)
    assert sorted(ordered) == sorted(entries), "the interleave must be a permutation of the case"
    starts = [patch.get_patch_slices(a)[p][patch.get_sweep_axis(a)].start for a, p in ordered]
    assert starts == sorted(starts), "arrival must be non-decreasing along the sweep axis"
    for a in range(2):
        within_copy = [p for entry_a, p in ordered if entry_a == a]
        assert within_copy == sorted(within_copy), "within a copy the patch order must be untouched"


def test_interleaved_case_entries_keep_the_plain_order_when_groups_disagree() -> None:
    # One shared arrival order must serve every destination group: when their grids disagree on the
    # slab starts (or one cannot even index an entry), the interleave silently steps aside, it is a
    # memory bound, never a correctness requirement.
    patch = DatasetPatch(patch_size=list(PATCH_SIZE), overlap=OVERLAP)
    patch.load(list(SHAPE), 0)
    patch.load(list(SHAPE), 1)
    other = DatasetPatch(patch_size=[3, 4, 3], overlap=OVERLAP)
    other.load(list(SHAPE), 0)
    other.load(list(SHAPE), 1)
    entries = [(a, p) for a in range(2) for p in range(patch.get_size(0))]
    assert _interleaved_case_entries([patch, other], entries) == entries
