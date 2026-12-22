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

from types import SimpleNamespace
from typing import Any, ClassVar, cast

import numpy as np
import pytest
import torch
import tqdm
from konfai.data.data_manager import BatchDataItem, DatasetIter, GrowingBatchSampler
from konfai.data.reduction import Mean
from konfai.data.transform import TransformInverse
from konfai.network.network import Network, place_graph
from konfai.predictor import PREDICTION_CLOCK, ModelComposite, OutputDataset
from konfai.predictor.ensemble import _colocate_loaded_modules
from konfai.predictor.loop import _prediction_report, _Predictor
from konfai.utils import vram
from konfai.utils.clock import SweepClock
from konfai.utils.dataset import Attribute


class DummyPredictNetwork(Network):
    def __init__(self) -> None:
        super().__init__(in_channels=1)
        self.scale = 1.0
        self.load_history: list[float] = []
        self.load_name_history: list[str] = []

    def load(self, state_dict, init: bool = True, ema: bool = False):  # type: ignore[override]
        self.scale = float(state_dict["scale"])
        self.load_history.append(self.scale)
        self.load_name_history.append(self.get_name())

    def forward(self, batch_sample, output_layers=[]):  # type: ignore[override]
        tensor = next(iter(batch_sample.values())).tensor * self.scale
        return [("out", tensor)]


def test_model_composite_streams_ensemble_through_a_single_loaded_model() -> None:
    model = DummyPredictNetwork()
    composite = ModelComposite(model, Mean())
    composite.load([{"scale": 1.0}, {"scale": 3.0}])

    batch_sample = {
        "input": BatchDataItem(
            name=["CASE_000"],
            tensor=torch.ones(1, 1, 2, 2),
            attribute=[Attribute()],
            x=[0],
            a=[0],
            p=[0],
            is_input=True,
        )
    }

    outputs = composite(batch_sample, ["out"])
    streamed_model = composite["Model_0"]

    assert len(list(composite.keys())) == 1
    assert len(outputs) == 1
    assert outputs[0][0] == "out"
    assert outputs[0][1] == [1, 1]
    assert torch.allclose(outputs[0][2], torch.full((1, 1, 2, 2), 2.0, dtype=outputs[0][2].dtype))
    assert isinstance(streamed_model, DummyPredictNetwork)
    assert streamed_model.load_history == [1.0, 3.0]
    assert streamed_model.load_name_history == ["DummyPredictNetwork", "DummyPredictNetwork"]


def test_model_composite_hands_over_a_lone_model_output_and_folds_an_ensemble_in_place() -> None:
    """A single-model run hands the model's own output on: dividing it by one copied every batch
    output (56 MiB per [1, 14, 128^3] fp16 patch; 2 allocations per forward measured against 1).
    An ensemble's mean is folded into the first output in place, the same values as the
    out-of-place quotient to the bit.
    """

    class RecordingNetwork(DummyPredictNetwork):
        def forward(self, batch_sample, output_layers=[]):  # type: ignore[override]
            self.last = next(iter(batch_sample.values())).tensor * self.scale
            return [("out", self.last)]

    def batch() -> dict[str, BatchDataItem]:
        torch.manual_seed(0)
        return {
            "input": BatchDataItem(
                name=["CASE_000"],
                tensor=torch.randn(1, 1, 4, 4, dtype=torch.float16),
                attribute=[Attribute()],
                x=[0],
                a=[0],
                p=[0],
                is_input=True,
            )
        }

    composite = ModelComposite(RecordingNetwork(), Mean())
    composite.load([{"scale": 3.0}])
    output = composite(batch(), ["out"])[0][2]
    assert output is cast(RecordingNetwork, composite["Model_0"]).last

    composite = ModelComposite(RecordingNetwork(), Mean())
    composite.load([{"scale": 1.0}, {"scale": 3.0}, {"scale": 5.0}])
    folded = composite(batch(), ["out"])[0][2]
    outputs = [batch()["input"].tensor * scale for scale in (1.0, 3.0, 5.0)]
    assert torch.equal(folded, (outputs[0] + outputs[1] + outputs[2]) / 3)


@pytest.mark.parametrize(
    ("dtype", "keeps", "accumulated"),
    [
        (torch.float32, False, torch.float16),  # a probability or an intensity: half the memory
        (torch.float32, True, torch.float32),  # a displacement field in world units keeps its precision
        (torch.float64, False, torch.float16),  # never float64: read as float32, then as priced
        (torch.float64, True, torch.float32),
        (torch.float16, False, torch.float16),
    ],
)
def test_model_composite_halves_float32_outputs_unless_the_model_keeps_them(dtype, keeps, accumulated) -> None:
    class FieldNetwork(DummyPredictNetwork):
        full_precision_outputs = keeps

        def forward(self, batch_sample, output_layers=[]):  # type: ignore[override]
            return [("out", torch.full((1, 3, 2, 2), 100.01, dtype=dtype))]

    composite = ModelComposite(FieldNetwork(), Mean())
    composite.load([])
    batch_sample = {
        "input": BatchDataItem(
            name=["CASE_000"],
            tensor=torch.ones(1, 1, 2, 2),
            attribute=[Attribute()],
            x=[0],
            a=[0],
            p=[0],
            is_input=True,
        )
    }
    assert composite(batch_sample, ["out"])[0][2].dtype == accumulated


def test_model_composite_runs_a_weightless_model_without_a_checkpoint() -> None:
    """A model with no trainable weights (0 parameters) runs once, as constructed, with no state sources: a
    classical/optimisation engine (e.g. registration) needs no checkpoint."""
    model = DummyPredictNetwork()  # scale=1.0, held as a plain float -> 0 parameters
    assert not list(model.parameters())
    composite = ModelComposite(model, Mean())
    composite.load([])  # no checkpoints

    batch_sample = {
        "input": BatchDataItem(
            name=["CASE_000"],
            tensor=torch.ones(1, 1, 2, 2),
            attribute=[Attribute()],
            x=[0],
            a=[0],
            p=[0],
            is_input=True,
        )
    }

    outputs = composite(batch_sample, ["out"])
    ran_model = cast(DummyPredictNetwork, composite["Model_0"])

    assert len(outputs) == 1
    assert outputs[0][0] == "out"
    # Runs with the constructed scale (1.0); no state was ever loaded.
    assert torch.allclose(outputs[0][2], torch.ones(1, 1, 2, 2, dtype=outputs[0][2].dtype))
    assert ran_model.load_history == []


def test_model_composite_refuses_empty_sources_for_a_model_with_weights() -> None:
    """Defense in depth: load([]) is only for a weightless model. A model WITH parameters and no checkpoint
    would run random weights, so the composite refuses it rather than relying on the Predictor's guard."""
    from konfai.utils.errors import PredictorError

    class WeightedNetwork(Network):
        def __init__(self) -> None:
            super().__init__(in_channels=1)
            # KonfAI registers weights through the add_module graph, as a real model does.
            self.add_module("Conv", torch.nn.Conv2d(1, 2, 3), in_branch=[0], out_branch=[0])

    weighted = WeightedNetwork()
    assert list(weighted.parameters())  # sanity: it really has trainable weights
    composite = ModelComposite(weighted, Mean())
    with pytest.raises(PredictorError, match="trainable parameters"):
        composite.load([])


def test_output_dataset_uses_batch_attributes_when_manager_cache_is_cold() -> None:
    class DummyPatch:
        patch_size: ClassVar[list[int]] = [2, 2]
        placement = "pad"

        @staticmethod
        def get_patch_slices(index_augmentation: int):
            del index_augmentation
            return [(slice(0, 2), slice(0, 2))]

        @staticmethod
        def get_sweep_axis(index_augmentation: int) -> int:
            # These grids are cut along axis 0, which is what these doubles' slices assume.
            del index_augmentation
            return 0

    class DummyManager:
        name = "CASE_000"
        patch = DummyPatch()
        cache_attributes: ClassVar[list[Attribute]] = [Attribute({"Origin": [0.0, 0.0]})]

    class DummyGroupTransform:
        patch_transforms: ClassVar[list[object]] = []

    class DummyDatasetIter:
        groups_src: ClassVar[dict[str, dict[str, object]]] = {"src": {"dest": DummyGroupTransform()}}

        @staticmethod
        def get_dataset_from_index(group_dest: str, index: int):
            assert group_dest == "dest"
            assert index == 0
            return DummyManager()

    output_dataset = OutputDataset(
        same_as_group="src:dest",
        dataset_filename="./Output:mha",
        group="out",
        patch_combine=None,
        reduction="Mean",
    )

    streamed_attribute = Attribute()
    streamed_attribute["Spacing"] = np.asarray([1.0, 1.0])
    streamed_attribute["Size"] = np.asarray([4, 4])
    streamed_attribute["Size"] = np.asarray([2, 2])

    output_dataset.add_layer(
        index_dataset=0,
        index_augmentation=0,
        index_patch=0,
        layer=torch.zeros(1, 2, 2),
        dataset=cast(DatasetIter, DummyDatasetIter()),
        attribute=streamed_attribute,
    )

    assert "Size" in output_dataset.attributes[0][0][0]
    assert output_dataset.attributes[0][0][0].get_np_array("Size").tolist() == [2.0, 2.0]


def test_output_dataset_offloads_patch_predictions_to_cpu_before_accumulating() -> None:
    class DummyPatch:
        patch_size: ClassVar[list[int]] = [2, 2]
        placement = "pad"

        @staticmethod
        def get_patch_slices(index_augmentation: int):
            # Two patches: a case's only patch is not staged (test_predictor_offload_borrow).
            del index_augmentation
            return [(slice(0, 2), slice(0, 2)), (slice(2, 4), slice(0, 2))]

        @staticmethod
        def get_sweep_axis(index_augmentation: int) -> int:
            # These grids are cut along axis 0, which is what these doubles' slices assume.
            del index_augmentation
            return 0

    class DummyManager:
        name = "CASE_000"
        patch = DummyPatch()
        cache_attributes: ClassVar[list[Attribute]] = [Attribute({"Origin": [0.0, 0.0]})]

    class DummyGroupTransform:
        patch_transforms: ClassVar[list[object]] = []

    class DummyDatasetIter:
        groups_src: ClassVar[dict[str, dict[str, object]]] = {"src": {"dest": DummyGroupTransform()}}

        @staticmethod
        def get_dataset_from_index(group_dest: str, index: int):
            assert group_dest == "dest"
            assert index == 0
            return DummyManager()

    class FakeCudaTensor:
        def __init__(self) -> None:
            self.device = torch.device("cuda:0")
            self.cpu_calls = 0

        # Small enough to stay under the pinned-offload threshold, so ``_offload_to_cpu`` takes the
        # plain ``detach().cpu()`` path this test asserts on.
        def numel(self) -> int:
            return 4

        def element_size(self) -> int:
            return 4

        def detach(self):
            return self

        def cpu(self) -> torch.Tensor:
            self.cpu_calls += 1
            return torch.ones(1, 2, 2)

    output_dataset = OutputDataset(
        same_as_group="src:dest",
        dataset_filename="./Output:mha",
        group="out",
        patch_combine=None,
        reduction="Mean",
    )

    fake_layer = FakeCudaTensor()
    output_dataset.add_layer(
        index_dataset=0,
        index_augmentation=0,
        index_patch=0,
        layer=cast(torch.Tensor, fake_layer),
        dataset=cast(DatasetIter, DummyDatasetIter()),
        attribute=Attribute(),
    )

    # The accumulator blends each patch straight into a running CPU buffer (no per-patch list), so
    # the offloaded patch must have been moved to CPU exactly once before being blended.
    accumulator = output_dataset.output_layer_accumulator[0][0]
    assert fake_layer.cpu_calls == 1
    assert accumulator._result is not None
    assert accumulator._result.device.type == "cpu"


def _single_patch_dataset_iter() -> DatasetIter:
    """A dataset double whose one case is one 2x2 patch, swept along axis 0, with no transform."""

    class DummyPatch:
        patch_size: ClassVar[list[int]] = [2, 2]
        placement = "pad"

        @staticmethod
        def get_patch_slices(index_augmentation: int):
            del index_augmentation
            return [(slice(0, 2), slice(0, 2))]

        @staticmethod
        def get_sweep_axis(index_augmentation: int) -> int:
            del index_augmentation
            return 0

    class DummyManager:
        name = "CASE_000"
        patch = DummyPatch()
        cache_attributes: ClassVar[list[Attribute]] = [Attribute({"Origin": [0.0, 0.0]})]

    class DummyGroupTransform:
        transforms: ClassVar[list[object]] = []
        patch_transforms: ClassVar[list[object]] = []

    class DummyDatasetIter:
        groups_src: ClassVar[dict[str, dict[str, object]]] = {"src": {"dest": DummyGroupTransform()}}

        @staticmethod
        def get_dataset_from_index(group_dest: str, index: int):
            assert group_dest == "dest"
            assert index == 0
            return DummyManager()

    return cast(DatasetIter, DummyDatasetIter())


def _three_patch_dataset_iter(patch_transforms: list[object]) -> DatasetIter:
    """A dataset double whose one case is three 2x2 patches down axis 0, mirroring ``patch_transforms``."""

    class DummyPatch:
        patch_size: ClassVar[list[int]] = [2, 2]
        placement = "pad"

        @staticmethod
        def get_patch_slices(index_augmentation: int):
            del index_augmentation
            return [(slice(row, row + 2), slice(0, 2)) for row in (0, 2, 4)]

        @staticmethod
        def get_sweep_axis(index_augmentation: int) -> int:
            del index_augmentation
            return 0

    class DummyManager:
        name = "CASE_000"
        patch = DummyPatch()
        cache_attributes: ClassVar[list[Attribute]] = [Attribute({"Origin": [0.0, 0.0]})]

    class DummyGroupTransform:
        pass

    group = DummyGroupTransform()
    group.patch_transforms = patch_transforms  # type: ignore[attr-defined]

    class DummyDatasetIter:
        groups_src: ClassVar[dict[str, dict[str, object]]] = {"src": {"dest": group}}

        @staticmethod
        def get_dataset_from_index(group_dest: str, index: int):
            assert group_dest == "dest"
            assert index == 0
            return DummyManager()

    return cast(DatasetIter, DummyDatasetIter())


def test_patch_headers_are_copied_only_for_a_patch_inverse_to_undo_on() -> None:
    """One header per (case, augmentation), at index 0, unless a patch-level inverse reads one per
    patch: then every patch gets a copy of its own, taken before any inverse ran, so what one
    inverse pushes never reaches the next patch's. On a grid of 18,000 thin 2.5D patches with
    nothing to undo the copies cost 473 ms and 18,000 dicts held per (case, augmentation),
    measured; 17 ms and one header now.
    """

    class Undo(TransformInverse):
        def __init__(self) -> None:
            super().__init__(inverse=True)
            self.undone_on: list[Attribute] = []

        def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
            return tensor

        def inverse(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
            cache_attribute["Undone"] = 1
            self.undone_on.append(cache_attribute)
            return tensor

    def output_dataset() -> OutputDataset:
        return OutputDataset(
            same_as_group="src:dest",
            dataset_filename="./Output:mha",
            group="out",
            patch_combine=None,
            reduction="Mean",
        )

    plain = output_dataset()
    for index_patch in range(3):
        plain.add_layer(0, 0, index_patch, torch.zeros(1, 2, 2), _three_patch_dataset_iter([]), Attribute())
    assert list(plain.attributes[0][0]) == [0]

    undo = Undo()
    inverted = output_dataset()
    for index_patch in range(3):
        inverted.add_layer(0, 0, index_patch, torch.zeros(1, 2, 2), _three_patch_dataset_iter([undo]), Attribute())
    headers = inverted.attributes[0][0]
    assert list(headers) == [0, 1, 2]
    assert [undone is headers[index_patch] for index_patch, undone in enumerate(undo.undone_on)] == [True] * 3
    assert all("Undone_0" in header and "Undone_1" not in header for header in headers.values())


def test_get_output_hands_the_assembled_volume_on_as_a_view() -> None:
    """One model chunk: the assembled volume reaches the reduction without a copy.

    Stacking a lone chunk copied it: 448 MiB and 54 ms per copy of a [14, 256^3] fp16 case,
    measured, once per augmentation. No reduction writes into what it is handed (a Mean of one is
    the member itself, a fold of several copies first, Median/Vote/Concat build a new tensor), so
    the accumulator's own buffer, which assemble() has already let go of, can be the answer.
    """
    output_dataset = OutputDataset(
        same_as_group="src:dest",
        dataset_filename="./Output:mha",
        group="out",
        patch_combine=None,
        reduction="Mean",
    )
    dataset = _single_patch_dataset_iter()
    output_dataset.add_layer(0, 0, 0, torch.arange(12, dtype=torch.float32).reshape(3, 2, 2), dataset, Attribute())
    assembled = output_dataset.output_layer_accumulator[0][0]._result
    assert assembled is not None

    stacked = output_dataset._get_output(0, 0, [3], dataset)

    assert stacked.shape == (1, 3, 2, 2)
    assert stacked.data_ptr() == assembled.data_ptr()
    assert torch.equal(stacked[0], torch.arange(12, dtype=torch.float32).reshape(3, 2, 2))


def test_the_reduction_device_is_asked_for_the_case_it_reduces(monkeypatch: pytest.MonkeyPatch) -> None:
    # The transforms price what they hold for the case (case_working_multiple), which only its name tells them.
    output_dataset = OutputDataset(
        same_as_group="src:dest", dataset_filename="./Output:mha", group="out", patch_combine=None, reduction="Mean"
    )
    dataset = _single_patch_dataset_iter()
    output_dataset.add_layer(0, 0, 0, torch.zeros(3, 2, 2), dataset, Attribute())
    asked: list[str] = []
    monkeypatch.setattr(
        OutputDataset, "_reduction_device", lambda self, chunk, name, nb: asked.append(name) or torch.device("cpu")
    )
    output_dataset._get_output(0, 0, [3], dataset)
    assert asked == ["CASE_000"]


def test_predict_log_skips_measure_sync_when_tensorboard_is_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    predictor = _Predictor.__new__(_Predictor)
    predictor_any = cast(Any, predictor)
    predictor_any.tb = None
    predictor_any._has_runtime_measures = True
    predictor_any.world_size = 2
    predictor_any.global_rank = 0
    predictor_any.local_rank = 0
    predictor_any.model_composite = object()

    monkeypatch.setattr(
        "konfai.utils.runtime.DistributedObject.get_measure",
        staticmethod(lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected sync"))),
    )

    predictor._predict_log({})


def _loop_doubles(batches: int) -> tuple[_Predictor, Any, dict[str, Any], Any]:
    """A ``_Predictor`` over ``batches`` identical one-patch batches of one case, two outputs done at
    every batch, no TensorBoard: the doubles the loop tests drive."""

    class DummyPredictionDataset:
        def __init__(self) -> None:
            self.labels: list[str] = []

        def load(self, label: str) -> None:
            self.labels.append(label)

        def __len__(self) -> int:
            return batches  # one patch per batch

    class DummyPredictionLoader:
        def __init__(self, batches: list[dict[str, BatchDataItem]], dataset: DummyPredictionDataset) -> None:
            self._batches = batches
            self.dataset = dataset

        def __iter__(self):
            return iter(self._batches)

        def __len__(self) -> int:
            return len(self._batches)

    class DummyOutputDataset:
        group_dest = "input"

        def __init__(self) -> None:
            self.writes = 0

        def add_layer(self, *args, **kwargs) -> None:
            pass

        def is_done(self, index: int) -> bool:
            assert index == 0
            return True

        def get_output(self, index: int, number_of_channels_per_model: list[int], dataset: DummyPredictionDataset):
            assert index == 0
            assert number_of_channels_per_model == [1]
            assert isinstance(dataset, DummyPredictionDataset)
            return torch.ones(1, 2, 2)

        def write_prediction(self, index: int, name: str, layer: torch.Tensor) -> None:
            assert index == 0
            assert name == "CASE_000"
            assert layer.shape == (1, 2, 2)
            self.writes += 1

        def finalize_writes(self) -> None:
            pass

    class DummyCompositeModule:
        @staticmethod
        def set_state(state) -> None:
            del state

        @staticmethod
        def get_networks() -> dict[str, object]:
            return {}

    class DummyComposite:
        def __init__(self) -> None:
            self.module = DummyCompositeModule()
            self.eval_calls = 0
            self.eval = self._eval

        def _eval(self) -> None:
            self.eval_calls += 1

        def __call__(self, batch_sample, output_layers):
            assert output_layers == ["out_a", "out_b"]
            return [
                ("out_a", [1], torch.ones(1, 1, 2, 2)),
                ("out_b", [1], torch.ones(1, 1, 2, 2) * 2),
            ]

    dataset = DummyPredictionDataset()
    batch = {
        "input": BatchDataItem(
            name=["CASE_000"],
            tensor=torch.ones(1, 1, 2, 2),
            attribute=[Attribute()],
            x=[0],
            a=[0],
            p=[0],
            is_input=True,
        )
    }
    loader = DummyPredictionLoader([batch] * batches, dataset)
    outputs_dataset = {"out_a": DummyOutputDataset(), "out_b": DummyOutputDataset()}
    model_composite = DummyComposite()

    predictor = _Predictor.__new__(_Predictor)
    predictor_any = cast(Any, predictor)
    predictor_any.world_size = 1
    predictor_any.global_rank = 0
    predictor_any.local_rank = 0
    predictor_any.model_composite = model_composite
    predictor_any.dataloader_prediction = loader
    predictor_any.outputs_dataset = outputs_dataset
    predictor_any.autocast = False
    predictor_any.it = 0
    predictor_any.dataset = dataset
    predictor_any.tb = None
    # What ``__init__`` sets for a run whose batch is the loader's (not measured).
    predictor_any.batch = 1
    predictor_any.measure_batch_on = None
    predictor_any._one_patch = None
    predictor_any._weigh_resident_on = None
    predictor_any._sizes_run = set()
    predictor_any._on_cuda = False
    predictor_any.set_aside = {}
    predictor_any.manual_seed = 0
    predictor_any.case_names = {}
    predictor_any.one_case = False
    return predictor, dataset, outputs_dataset, model_composite


def test_predictor_runs_prediction_logging_once_per_batch_even_with_multiple_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    predictor, dataset, outputs_dataset, model_composite = _loop_doubles(batches=1)

    log_calls: list[int] = []
    monkeypatch.setattr(predictor, "_predict_log", lambda batch_sample: log_calls.append(len(batch_sample)))
    monkeypatch.setattr("konfai.predictor.loop.description", lambda model: "stub")

    predictor.run()

    assert log_calls == [1]
    assert dataset.labels == ["Prediction"]
    assert model_composite.eval_calls == 1
    assert outputs_dataset["out_a"].writes == 1
    assert outputs_dataset["out_b"].writes == 1


def test_the_case_seed_holds_through_the_logging_of_a_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Logging a layer runs the forward again (get_layers): the case's seed holds there as in the forward, and ends
    with the step."""
    from konfai.utils.runtime import case_seed, drawn_seed
    from konfai.utils.runtime.distributed import CASE_SEED

    predictor, _, _, _ = _loop_doubles(batches=1)
    seeds: list[int] = []
    monkeypatch.setattr(predictor, "_predict_log", lambda batch_sample: seeds.append(case_seed()))
    monkeypatch.setattr("konfai.predictor.loop.description", lambda model: "stub")

    predictor.run()

    assert seeds == [drawn_seed(0, "CASE_000")]
    assert CASE_SEED.get() is None


@pytest.mark.parametrize(
    ("sizes", "measured", "forwards_expected", "one_case"),
    [
        # Single patches, then pairs, then batches of five: what a loader whose sampler was told 1, 2 and
        # 5 in turn delivers, its prefetched batches first.
        ([1] * 7 + [2] * 3 + [5] * 4 + [3], 5, [1, 2, 5, 5, 5, 5, 5, 5, 3], False),
        # The measure comes back as 1 after the forward of 2: the pairs already prefetched are cut to it.
        ([1] * 3 + [2] * 3 + [1] * 4, 1, [1, 2] + [1] * 10, False),
        # A forward of one case (Model.graphs) merges nothing, and is cut to the size in force too.
        ([1] * 3 + [2] * 3 + [1] * 4, 1, [1] * 13, True),
    ],
)
def test_a_measured_batch_merges_what_the_loader_prefetched_to_its_size_and_loses_no_patch(
    monkeypatch: pytest.MonkeyPatch, sizes: list[int], measured: int, forwards_expected: list[int], one_case: bool
) -> None:
    """While the batch is measured the loader keeps handing over what it had prefetched at the old size:
    the loop merges those batches, cut to the size in force, so a forward runs at 1, 2 and the measured
    size only, and every patch reaches its writer exactly once. (Charging the cut the size the step had
    just grown to lost ten patches of a case, whose stream then never closed.)"""
    predictor, _dataset, outputs_dataset, _model_composite = _loop_doubles(batches=1)
    cast(Any, predictor).one_case = one_case
    patches = iter(range(sum(sizes)))
    batches = []
    for size in sizes:
        indices = [next(patches) for _ in range(size)]
        batches.append(
            {
                "input": BatchDataItem(
                    name=["CASE_000"] * size,
                    tensor=torch.ones(size, 1, 2, 2),
                    attribute=[Attribute() for _ in indices],
                    x=[0] * size,
                    a=[0] * size,
                    p=indices,
                    is_input=True,
                )
            }
        )
    loader = predictor.dataloader_prediction
    loader._batches = batches
    loader.batch_sampler = SimpleNamespace(batch_size=1)

    class Composite:
        module = _model_composite.module

        def eval(self) -> None:
            pass

        def __call__(self, batch_sample, output_layers):
            size = len(batch_sample["input"].x)
            return [("out_a", [1], torch.ones(size, 1, 2, 2)), ("out_b", [1], torch.ones(size, 1, 2, 2))]

    predictor.model_composite = Composite()
    monkeypatch.setattr(predictor, "_predict_log", lambda batch_sample: None)
    monkeypatch.setattr("konfai.predictor.loop.description", lambda model: "stub")
    seen: list[int] = []
    forwards: list[int] = []
    for output in outputs_dataset.values():
        output.is_done = lambda index: False
    outputs_dataset["out_a"].add_layer = lambda index, augmentation, patch, *rest: seen.append(patch)
    outputs_dataset["out_b"].add_layer = lambda *args: None
    step = predictor._step

    def growing_step(batch_sample):
        forwards.append(len(batch_sample["input"].x))
        step(batch_sample)
        if len(forwards) == 1:
            predictor._grow(2)
        elif len(forwards) == 2:
            predictor._grow(measured)

    monkeypatch.setattr(predictor, "_step", growing_step)

    predictor.run()

    assert forwards == forwards_expected, "1, 2, then the size measured; the tail is what is left"
    assert seen == list(range(sum(sizes))), "every patch once, in order"
    assert loader.batch_sampler.batch_size == measured


class _Patches(torch.utils.data.Dataset):
    """``count`` patches of one case, each item its patch index."""

    data: ClassVar[dict[str, list[object]]] = {}
    data_augmentations_list: ClassVar[list[object]] = []

    def __init__(self, count: int) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> int:
        return index

    def get_patch_config(self):
        return [1, 2, 2], 0

    def load(self, label: str) -> None:
        pass


def _collate_patches(indices: list[int]) -> dict[str, BatchDataItem]:
    size = len(indices)
    item = BatchDataItem(
        ["CASE_000"] * size, torch.ones(size, 1, 2, 2), [Attribute()] * size, [0] * size, [0] * size, indices, True
    )
    return {"input": item}


def _run_patches(
    monkeypatch: pytest.MonkeyPatch, loader: torch.utils.data.DataLoader, forwards: list[int], module=None, **kwargs
) -> list[int]:
    """Run ``loader`` through a ``_Predictor`` whose forward appends its batch size to ``forwards``; the
    patches its writer received, in order."""
    seen: list[int] = []

    class Output:
        def set_patch_config(self, *args) -> None:
            pass

        def add_layer(self, index, augmentation, patch, *rest) -> None:
            seen.append(patch)

        def is_done(self, index: int) -> bool:
            return False

        def finalize_writes(self) -> None:
            pass

    class Composite:
        def __init__(self) -> None:
            self.module = module or SimpleNamespace(get_networks=dict, modules=tuple, set_state=lambda state: None)

        def eval(self) -> None:
            pass

        def __call__(self, batch_sample, output_layers):
            forwards.append(len(batch_sample["input"].x))
            return [("out", [1], torch.ones(forwards[-1], 1, 2, 2))]

    monkeypatch.setattr("konfai.predictor.loop.description", lambda model: "stub")
    predictor = _Predictor(
        1, 0, 0, False, cast(Any, None), None, {"out": Output()}, cast(Any, Composite()), loader, **kwargs
    )
    predictor.run()
    return seen


def test_a_configured_batch_runs_each_forward_at_that_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """``batch_size: 4`` forwards four patches at a time, the tail what is left: the loop cut every
    batch the loader delivered into single patches, whatever the configured size."""
    forwards: list[int] = []
    loader = torch.utils.data.DataLoader(_Patches(10), batch_size=4, collate_fn=_collate_patches)

    seen = _run_patches(monkeypatch, loader, forwards)

    assert forwards == [4, 4, 2]
    assert seen == list(range(10)), "every patch once, in order"


class _ResidentMembers:
    """An ensemble whose other members hold ``resident`` bytes on the device until they are released."""

    get_networks = staticmethod(dict)
    modules = staticmethod(tuple)
    set_state = staticmethod(lambda state: None)

    def __init__(self, resident: int) -> None:
        self.resident = resident
        self.released = False

    def resident_bytes(self, device: int) -> int:
        return 0 if self.released else self.resident

    def release_resident(self) -> bool:
        self.released = True
        return True


def _stub_cuda_readings(monkeypatch: pytest.MonkeyPatch, forwards: list[int], usable: float) -> list[int]:
    """A CUDA device read on a CPU run: a forward claims 100 bytes whatever its batch and 10 per patch, and
    ``usable`` bytes are left beside what is allocated. The forward sizes whose peak was read."""
    peaks: list[int] = []

    def peak(device=None) -> int:
        peaks.append(forwards[-1])
        return 100 + 10 * forwards[-1]

    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", peak)
    monkeypatch.setattr(vram, "usable_after_oom", lambda device: usable)
    return peaks


@pytest.mark.parametrize(
    ("usable", "batch_cap", "expected"),
    [
        # Beside the members' 50 bytes 31 patches fit, 16 as a power of two; with them free 33 would, 32.
        (820.0, None, [1, 2, 16, 16, 5]),
        (900.0, None, [1, 2, 32, 5]),
        # An out-of-memory capped the batch at 16.
        (900.0, 16, [1, 2, 16, 16, 5]),
    ],
    ids=["16 beside them, 32 without", "32 beside them", "capped at 16"],
)
def test_the_measured_batch_is_what_fits_beside_the_resident_members(
    monkeypatch: pytest.MonkeyPatch, usable: float, batch_cap: int | None, expected: list[int]
) -> None:
    """Members kept on the device stay there: the measured batch is the largest power of two that fits
    beside them, even where releasing them would double it. Releasing them would load each member again
    for every batch; a larger batch alone does not establish a throughput gain."""
    forwards: list[int] = []
    _stub_cuda_readings(monkeypatch, forwards, usable)
    members = _ResidentMembers(50)
    sampler = GrowingBatchSampler(torch.utils.data.SequentialSampler(range(40)), 1)
    loader = torch.utils.data.DataLoader(_Patches(40), batch_sampler=sampler, collate_fn=_collate_patches)

    seen = _run_patches(monkeypatch, loader, forwards, members, measure_batch_on=0, batch_cap=batch_cap, device=0)

    assert forwards == expected
    assert not members.released
    assert seen == list(range(40)), "every patch once, in order"


@pytest.mark.parametrize(
    ("resident", "usable", "released", "weighed"),
    [(50, 140.0, False, [4]), (50, 139.0, True, [4]), (0, 0.0, False, [])],
    ids=["fits beside them: resident", "a byte over: released", "nothing resident: nothing read"],
)
def test_a_configured_batch_keeps_the_members_resident_only_when_its_forward_fits_beside_them(
    monkeypatch: pytest.MonkeyPatch, resident: int, usable: float, released: bool, weighed: list[int]
) -> None:
    """``batch_size: 4``: the first forward of four patches claims 140 bytes. The members stay on the device
    when that fits the usable VRAM beside them, weighed once; a run with none resident reads no memory."""
    forwards: list[int] = []
    peaks = _stub_cuda_readings(monkeypatch, forwards, usable)
    members = _ResidentMembers(resident)
    loader = torch.utils.data.DataLoader(_Patches(10), batch_size=4, collate_fn=_collate_patches)

    _run_patches(monkeypatch, loader, forwards, members, device=0)

    assert forwards == [4, 4, 2]
    assert members.released is released
    assert peaks == weighed


def test_prediction_loop_refreshes_its_status_every_tenth_batch_and_clocks_its_phases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bar's status (an NVML query, two psutil calls and a forced redraw: 95 us per batch,
    measured) is set every ``_DESCRIPTION_EVERY`` batches without a redraw; the bar redraws on its
    own clock. The loop charges ``PREDICTION_CLOCK``: the fetch of each batch, the forward, the
    case finalize, and the run's wall, which bounds their sum; a run under a second reports nothing.
    """
    predictor, _dataset, outputs_dataset, _model_composite = _loop_doubles(batches=25)
    monkeypatch.setattr(predictor, "_predict_log", lambda batch_sample: None)
    described: list[str] = []
    monkeypatch.setattr("konfai.predictor.loop.description", lambda model: described.append("status") or "status")
    refreshes: list[bool] = []
    set_description = tqdm.tqdm.set_description

    def recording(self, desc=None, refresh=True):
        refreshes.append(refresh)
        return set_description(self, desc, refresh)

    monkeypatch.setattr(tqdm.tqdm, "set_description", recording)

    predictor.run()

    assert outputs_dataset["out_a"].writes == 25
    assert len(described) == 1 + 3, "the bar's own description, then batches 0, 10 and 20"
    assert refreshes == [False] * 3
    clock = PREDICTION_CLOCK
    assert clock.spent("fetch") > 0 and clock.spent("forward") > 0 and clock.spent("finalize(case)") > 0
    assert clock.spent("prediction") >= clock.spent("fetch") + clock.spent("forward") + clock.spent("finalize(case)")
    assert _prediction_report(clock) is None


def test_prediction_report_closes_on_the_loop_s_own_thread() -> None:
    """The sum before the bar is the loop's thread and closes exactly (what no phase names is
    ``other``); after it, the writer's own time and how long the loop waited on it."""
    clock = SweepClock()
    spent = {
        "prediction": 10.0,
        "fetch": 1.0,
        "forward": 5.0,
        "blend": 2.0,
        "finalize(stream)": 0.6,
        "finalize(case)": 0.2,
        "drain": 0.2,
        "write": 3.0,
        "wait(write)": 0.5,
    }
    clock._spent = dict(spent)

    assert _prediction_report(clock) == (
        "[KonfAI] prediction 10.0 s = fetch 1.0 + forward 5.0 + blend 2.0 + finalize(stream) 0.6"
        " + finalize(case) 0.2 + drain 0.2 + other 1.0 | writer 3.0 s, waited on 0.5 s"
    )
    clock._spent = {"prediction": 0.9}
    assert _prediction_report(clock) is None


def test_gate_approved_blend_falls_back_to_cpu_when_the_allocation_fails() -> None:
    # The gate samples free VRAM once per case; another process can reclaim it before the
    # volume-sized first allocation lands. The blend must retry on the memory-safe CPU path instead
    # of killing the run (``get_output`` reconciles mixed devices afterwards).
    class DummyGroupTransform:
        patch_transforms: ClassVar[list[object]] = []

    class DummyDatasetIter:
        groups_src: ClassVar[dict[str, dict[str, object]]] = {"src": {"dest": DummyGroupTransform()}}

    class OOMThenRecordAccumulator:
        def __init__(self) -> None:
            self.devices: list[str] = []

        def is_empty(self) -> bool:
            return True

        def add_layer(self, index: int, layer: torch.Tensor) -> None:
            if not self.devices and layer.device.type != "cpu":
                self.devices.append("oom")
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            self.devices.append(layer.device.type)

    class FakeCudaTensor:
        def __init__(self) -> None:
            self.device = torch.device("cuda:0")

        def numel(self) -> int:
            return 4

        def element_size(self) -> int:
            return 4

        def detach(self):
            return self

        def cpu(self) -> torch.Tensor:
            return torch.ones(1, 2, 2)

    output_dataset = OutputDataset(
        same_as_group="src:dest",
        dataset_filename="./Output:mha",
        group="out",
        patch_combine=None,
        reduction="Mean",
    )
    accumulator = OOMThenRecordAccumulator()
    output_dataset.output_layer_accumulator[0] = {0: cast(Any, accumulator)}
    output_dataset.attributes[0] = {0: {0: Attribute()}}
    output_dataset.names[0] = "CASE_000"
    output_dataset._accum_device[0] = torch.device("cuda", 0)

    output_dataset.add_layer(
        index_dataset=0,
        index_augmentation=0,
        index_patch=0,
        layer=cast(torch.Tensor, FakeCudaTensor()),
        dataset=cast(DatasetIter, DummyDatasetIter()),
        attribute=Attribute(),
    )

    assert accumulator.devices == ["oom", "cpu"]
    assert output_dataset._accum_device[0].type == "cpu"


def test_mid_blend_oom_stays_fatal() -> None:
    # Only the volume-sized FIRST allocation may retry on CPU: once patches are blended into a
    # GPU-resident buffer, a CPU retry would mix devices inside one accumulator: re-raise instead.
    class DummyGroupTransform:
        patch_transforms: ClassVar[list[object]] = []

    class DummyDatasetIter:
        groups_src: ClassVar[dict[str, dict[str, object]]] = {"src": {"dest": DummyGroupTransform()}}

    class MidBlendOOMAccumulator:
        @staticmethod
        def is_empty() -> bool:
            return False  # a previous patch is already blended in

        @staticmethod
        def add_layer(index: int, layer: torch.Tensor) -> None:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    class FakeCudaTensor:
        device = torch.device("cuda:0")

        @staticmethod
        def numel() -> int:
            return 4

        @staticmethod
        def element_size() -> int:
            return 4

    output_dataset = OutputDataset(
        same_as_group="src:dest",
        dataset_filename="./Output:mha",
        group="out",
        patch_combine=None,
        reduction="Mean",
    )
    output_dataset.output_layer_accumulator[0] = {0: cast(Any, MidBlendOOMAccumulator())}
    output_dataset.attributes[0] = {0: {0: Attribute()}}
    output_dataset.names[0] = "CASE_000"
    output_dataset._accum_device[0] = torch.device("cuda", 0)

    with pytest.raises(torch.cuda.OutOfMemoryError):
        output_dataset.add_layer(
            index_dataset=0,
            index_augmentation=0,
            index_patch=1,
            layer=cast(torch.Tensor, FakeCudaTensor()),
            dataset=cast(DatasetIter, DummyDatasetIter()),
            attribute=Attribute(),
        )
    assert output_dataset._accum_device[0].type == "cuda"


def test_an_out_of_memory_restart_finishes_on_the_host_only_after_an_error_in_the_outputs_stages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An error in a forward beside nothing of the output's on the device keeps the restart's other steps (members,
    # batch, patch); one raised in the output's own stages, or beside their memory on the device, moves them to the
    # host, once, for the rest of the run.
    import konfai.predictor.output as output_module

    monkeypatch.setattr(output_module, "_free_vram", lambda device, needed: float("inf"))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
    output_dataset = OutputDataset(
        same_as_group="src:dest", dataset_filename="./Output:mha", group="out", patch_combine=None, reduction="Mean"
    )
    output_dataset.device = 0
    output_dataset.reduction = Mean()
    layer = cast(
        torch.Tensor, SimpleNamespace(device=torch.device("cuda:0"), shape=(2, 4, 4, 4), element_size=lambda: 4)
    )
    accumulator = cast(Any, SimpleNamespace(footprint_shape=[4, 4, 4], shape=[4, 4, 4]))
    chunk = torch.zeros(2, 4, 4, 4)
    assert not output_dataset.finish_on_host()  # an error in the forward: nothing recorded
    assert output_dataset._accumulate_device(layer, accumulator).type == "cuda"

    def out_of_memory(*args: object) -> torch.Tensor:
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(OutputDataset, "_get_output", out_of_memory)
    output_dataset.output_layer_accumulator[0] = {0: cast(Any, accumulator)}
    with pytest.raises(torch.cuda.OutOfMemoryError):
        output_dataset.get_output(0, [], cast(DatasetIter, None))
    output_dataset.reset()  # the restart resets the output before it reads the record
    assert output_dataset.finish_on_host() and not output_dataset.finish_on_host()  # taken once
    assert output_dataset._accumulate_device(layer, accumulator).type == "cpu"
    assert output_dataset._reduction_device(chunk, "case").type == "cpu"

    # A forward that ran out of memory while a case's accumulator sat on the device: the host frees it.
    beside = OutputDataset(
        same_as_group="src:dest", dataset_filename="./Output:mha", group="out", patch_combine=None, reduction="Mean"
    )
    beside._accum_device[0] = torch.device("cuda", 0)
    beside.reset()
    assert beside.finish_on_host()


# ---------------------------------------------------------------------------
# Device co-location of modules a per-model load() adds after placement
# ---------------------------------------------------------------------------
class _LateHeadNetwork(Network):
    """Model whose load() appends a checkpoint-sized module: a head sized from the checkpoint."""

    def __init__(self) -> None:
        super().__init__(in_channels=1)
        self.add_module("Stem", torch.nn.Conv3d(1, 2, kernel_size=1))

    def load(self, state_dict, init: bool = True, ema: bool = False):  # type: ignore[override]
        # A head sized from the checkpoint, created at load time -> defaults to CPU.
        self.add_module("Head", torch.nn.Conv3d(2, int(state_dict["nb_class"]), kernel_size=1))

    def forward(self, batch_sample, output_layers=[]):  # type: ignore[override]
        return []


def test_colocate_is_a_safe_noop_when_model_is_all_cpu() -> None:
    # With no device-placed parameter there is nothing to co-locate; the helper must be a no-op.
    model = torch.nn.Sequential(torch.nn.Conv3d(1, 2, 1), torch.nn.Conv3d(2, 3, 1))
    _colocate_loaded_modules(model)
    assert all(not p.is_cuda for p in model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="device co-location only manifests on GPU")
def test_ensemble_load_colocates_late_added_head_on_gpu() -> None:
    # A head added at load: the model is placed on the GPU, then a per-model load() appends
    # a Head on CPU. The forward must not hit "Input cuda, weight CPU".
    composite = ModelComposite(_LateHeadNetwork(), Mean())
    place_graph(composite, 0)  # place on cuda:0, exactly as the predictor does before inference

    composite.load([{"nb_class": 5}])  # single source -> triggers _ensure_model_loaded(0)
    model = composite["Model_0"]

    head = dict(model.named_modules())["Head"]
    assert list(head.parameters()), "test setup: Head should have parameters"
    assert all(p.is_cuda for p in head.parameters()), "load-added Head must be co-located onto the GPU"
    # the whole model must live on a single device
    assert len({p.device for p in model.parameters()}) == 1


# ---------------------------------------------------------------------------
# CPU offload of patch predictions (pinned staging buffer)
# ---------------------------------------------------------------------------
def _dataset(monkeypatch: pytest.MonkeyPatch) -> OutputDataset:
    monkeypatch.setenv("KONFAI_config_file", "unused.yml")
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    return OutputDataset(same_as_group="default:default", dataset_filename="default|./Dataset:mha")


def test_offload_cpu_tensor_is_passed_through(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = _dataset(monkeypatch)
    x = torch.randn(3, 4, 4)
    out = ds._offload_to_cpu(x)
    assert torch.equal(out, x.detach().cpu())
    assert ds._pin_buffer is None  # no page-locked buffer allocated for a CPU patch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned staging only applies to CUDA patches")
def test_offload_large_cuda_patch_is_bit_identical_and_pageable(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = _dataset(monkeypatch)
    # above _PINNED_OFFLOAD_MIN_BYTES (64 MiB): 40M fp16 elements = 80 MiB
    x = torch.empty(40 * 1024 * 1024, dtype=torch.float16, device="cuda").normal_()

    out = ds._offload_to_cpu(x)

    assert torch.equal(out, x.detach().cpu())  # staging through pinned memory changes nothing numerically
    assert out.device.type == "cpu"
    assert not out.is_pinned()  # the stored patch must be pageable, not page-locked
    assert ds._pin_buffer is not None and ds._pin_buffer.is_pinned()
    # the one-patch pinned buffer is reused, not reallocated, for the next same-shape patch
    reused = ds._pin_buffer
    ds._offload_to_cpu(x)
    assert ds._pin_buffer is reused


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned staging only applies to CUDA patches")
def test_offload_small_cuda_patch_takes_plain_path(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = _dataset(monkeypatch)
    x = torch.randn(8, 8, 8, device="cuda")  # well under the staging threshold
    out = ds._offload_to_cpu(x)
    assert torch.equal(out, x.detach().cpu())
    assert ds._pin_buffer is None  # small patches never allocate the pinned buffer


class _StockNet(Network):
    """A network with a weight and the stock loader: the ``Model`` entry is where its weights come from."""

    def __init__(self) -> None:
        super().__init__(in_channels=1, dim=2)
        self.add_module("Conv", torch.nn.Conv2d(1, 1, 1))


def test_model_composite_refuses_a_checkpoint_without_a_weights_entry() -> None:
    """A raw ``state_dict()`` or a ``{"state_dict": ...}`` wrapper carries no ``Model`` entry: the stock
    loader took nothing from it and the run predicted with the constructor's weights, successfully."""
    from konfai.utils.errors import PredictorError

    raw = {"Conv.weight": torch.ones(1, 1, 1, 1), "Conv.bias": torch.zeros(1)}
    for state in (raw, {"state_dict": raw}, {"Model_EMA": _StockNet().network_states()}):
        composite = ModelComposite(_StockNet(), Mean())
        with pytest.raises(PredictorError, match="no 'Model' entry"):
            composite.load([state])  # refused at load, before any case is predicted


def test_model_composite_loads_a_konfai_checkpoint_and_a_custom_loader() -> None:
    source = _StockNet()
    with torch.no_grad():
        source["Conv"].weight.fill_(2.0)
        source["Conv"].bias.fill_(0.25)
    composite = ModelComposite(_StockNet(), Mean())
    composite.load([{"Model": source.network_states()}])
    loaded = composite._model_for_index(0)
    assert float(loaded["Conv"].weight.sum()) == 2.0 and float(loaded["Conv"].bias.sum()) == 0.25

    custom = ModelComposite(DummyPredictNetwork(), Mean())  # owns its format through its own load()
    custom.load([{"scale": 3.0}])
    assert custom._model_for_index(0).scale == 3.0


def test_model_composite_uses_the_declared_model_weights_when_ema_is_also_present() -> None:
    source, ema = _StockNet(), _StockNet()
    with torch.no_grad():
        source["Conv"].weight.fill_(2.0)
        source["Conv"].bias.fill_(0.25)
        ema["Conv"].weight.fill_(9.0)
        ema["Conv"].bias.fill_(1.0)
    composite = ModelComposite(_StockNet(), Mean())
    composite.load([{"Model": source.network_states(), "Model_EMA": ema.network_states()}])
    loaded = composite._model_for_index(0)
    torch.testing.assert_close(loaded["Conv"](torch.ones(1, 1, 2, 2)), torch.full((1, 1, 2, 2), 2.25))


def test_model_composite_caches_only_the_inference_entries_of_a_checkpoint() -> None:
    """A training checkpoint carries the optimizer state beside the weights, as large again per
    member for Adam; an ensemble held every member's whole file on the host."""
    source = _StockNet()
    state = {
        "Model": source.network_states(),
        "_StockNet_optimizer_state_dict": {"state": {"big": torch.zeros(1000)}},
        "epoch": 3,
    }
    composite = ModelComposite(_StockNet(), Mean())
    composite.load([state])
    composite._model_for_index(0)
    assert set(composite._state_cache[0]) == {"Model"}

    custom = ModelComposite(DummyPredictNetwork(), Mean())  # owns its format: the file is kept whole
    custom.load([{"scale": 3.0, "extra": 1}])
    custom._model_for_index(0)
    assert set(custom._state_cache[0]) == {"scale", "extra"}


def test_a_window_set_aside_for_a_single_patch_is_back_once_a_replan_tiles_the_axes(tmp_path) -> None:
    # A free patch ([0, 0, 0]) spans the volume and takes no combine. The restart that tiles it after an
    # out-of-memory must blend again: without its window, each patch overwrites the one before it.
    from konfai.data.patching import Cosinus

    output = OutputDataset(
        same_as_group="src:dest",
        dataset_filename=f"{tmp_path}/output:mha",
        group="out",
        patch_combine="Cosinus",
        reduction="Mean",
    )
    window = Cosinus()
    output.patch_combine = window

    output.set_patch_config([0, 0, 0], "20%", 1)
    assert output.patch_combine is None

    output.set_patch_config([100, 80, 100], "20%", 1)
    assert output.patch_combine is window
    assert window.overlaps == [20, 16, 20]


def test_a_fold_stays_on_a_grid_of_one_patch(tmp_path) -> None:
    # The output is what it leaves: dropped as a window is, the output would be the model's own channels.
    from konfai.data.patching import Fold

    class Kept(Fold):
        def fold(self, held: torch.Tensor, patch: torch.Tensor) -> torch.Tensor:
            return patch

    output = OutputDataset(
        same_as_group="src:dest",
        dataset_filename=f"{tmp_path}/output:mha",
        group="out",
        patch_combine="Mean",
        reduction="Mean",
    )
    output.patch_combine = fold = Kept()
    for overlap in ("20%", None):
        output.set_patch_config([0, 0, 0], overlap, 1)
        assert output.patch_combine is fold


@pytest.mark.parametrize("sink", ["OutputDataset", "OutputLayerDataset"])
def test_a_fold_enters_each_patch_once_also_the_first_of_a_case(sink: str) -> None:
    # The case opens on what the fold holds, on the patch's grid (a layer's output scales the case's by it), and an
    # enter may work in place: the patch blended is entered once.
    from konfai.data.patching import Fold
    from konfai.predictor.output import OutputLayerDataset

    class Raised(Fold):
        def enter(self, patch: torch.Tensor) -> torch.Tensor:
            return patch.add_(1)

        def fold(self, held: torch.Tensor, patch: torch.Tensor) -> torch.Tensor:
            return patch

    if sink == "OutputLayerDataset":
        output_dataset: OutputDataset = OutputLayerDataset(dataset_filename="./Output:mha", group="out")
        output_dataset.group_src, output_dataset.group_dest = "src", "dest"
    else:
        output_dataset = OutputDataset(
            same_as_group="src:dest", dataset_filename="./Output:mha", group="out", patch_combine=None, reduction="Mean"
        )
    output_dataset.patch_combine = Raised()
    dataset = _single_patch_dataset_iter()
    output_dataset.add_layer(0, 0, 0, torch.zeros(2, 2, 2), dataset, Attribute())

    assert torch.equal(output_dataset._get_output(0, 0, [2], dataset), torch.ones(1, 2, 2, 2))


def _labels_of_three_models(after_reduction: list, fold=None) -> torch.Tensor:
    """Three models of three classes, concatenated, labelling every voxel 2, 1 and 2: an app's per-model Fold reads
    each one's label, and ``after_reduction`` runs on the labels it leaves."""
    from konfai.data.patching import Fold
    from konfai.data.reduction import Concat

    class Highest(Fold):
        per_model = True

        def enter(self, patch: torch.Tensor) -> torch.Tensor:
            return patch.unflatten(0, (-1, 3)).argmax(1).to(torch.uint8)

        def fold(self, held: torch.Tensor, patch: torch.Tensor) -> torch.Tensor:
            return patch

    output_dataset = OutputDataset(
        same_as_group="src:dest", dataset_filename="./Output:mha", group="out", patch_combine=None, reduction="Concat"
    )
    output_dataset.patch_combine, output_dataset.reduction = fold or Highest(), Concat()
    output_dataset.after_reduction_transforms = after_reduction
    output_dataset._streaming_enabled = False
    dataset = _single_patch_dataset_iter()
    probabilities = torch.eye(3)[[2, 1, 2]].flatten()[:, None, None].expand(-1, 2, 2).clone()
    output_dataset.add_layer(0, 0, 0, probabilities, dataset, Attribute(), [3, 3, 3])
    return output_dataset.get_output(0, [3, 3, 3], dataset)


def test_the_labels_an_app_s_fold_leaves_of_several_models_vote(tmp_path) -> None:
    from konfai.data.transform import InferenceStack

    voted = _labels_of_three_models([InferenceStack(f"{tmp_path}:mha", mode="Seg")])
    assert voted.dtype == torch.uint8 and torch.equal(voted, torch.full((1, 2, 2), 2, dtype=torch.uint8))


def test_most_confident_leaves_the_labels_of_several_models_to_vote(tmp_path) -> None:
    from konfai.data.patching import MostConfident
    from konfai.data.transform import InferenceStack

    voted = _labels_of_three_models([InferenceStack(f"{tmp_path}:mha", mode="Seg")], MostConfident())
    assert voted.dtype == torch.uint8 and torch.equal(voted, torch.full((1, 2, 2), 2, dtype=torch.uint8))


def test_the_labels_an_app_s_fold_leaves_of_several_models_merge_past_each_model_s_classes() -> None:
    # The second model's label 1 is global 3, the third's label 2 global 6: past each earlier model's two classes.
    from konfai.data.transform import MergeLabels

    assert torch.equal(_labels_of_three_models([MergeLabels()]), torch.full((1, 2, 2), 6, dtype=torch.uint8))


def test_most_confident_refuses_models_of_different_class_counts() -> None:
    # Two classes beside four: halves of the six channels would take the second model's first class for the first's.
    from konfai.data.patching import MostConfident
    from konfai.utils.errors import PredictorError

    output_dataset = OutputDataset(
        same_as_group="src:dest", dataset_filename="./Output:mha", group="out", patch_combine=None, reduction="Concat"
    )
    output_dataset.patch_combine = MostConfident()
    with pytest.raises(PredictorError, match=r"\[2, 4\]"):
        output_dataset.add_layer(0, 0, 0, torch.rand(6, 2, 2), _single_patch_dataset_iter(), Attribute(), [2, 4])


def test_an_app_s_fold_splits_models_of_different_class_counts_itself() -> None:
    # Two classes beside four, split where the app knows them to be: each model leaves its own label.
    from konfai.data.patching import Fold

    class Parts(Fold):
        per_model = True

        def enter(self, patch: torch.Tensor) -> torch.Tensor:
            return torch.stack([part.argmax(0) for part in patch.split([2, 4])])

        def fold(self, held: torch.Tensor, patch: torch.Tensor) -> torch.Tensor:
            return patch

    output_dataset = OutputDataset(
        same_as_group="src:dest", dataset_filename="./Output:mha", group="out", patch_combine=None, reduction="Concat"
    )
    output_dataset.patch_combine = Parts()
    output_dataset._streaming_enabled = False
    dataset = _single_patch_dataset_iter()
    probabilities = torch.tensor([0.0, 1, 0, 0, 0, 1])[:, None, None].expand(-1, 2, 2).clone()
    output_dataset.add_layer(0, 0, 0, probabilities, dataset, Attribute(), [2, 4])
    assert output_dataset._get_output(0, 0, [2, 4], dataset)[..., 0, 0].flatten().tolist() == [1, 3]


def test_the_mean_of_several_models_folds_whole_by_an_app_s_fold() -> None:
    # Three models of three classes, averaged: the three channels the Fold leaves are classes, not a model each.
    from konfai.data.patching import Fold

    class Last(Fold):
        per_model = True

        def fold(self, held: torch.Tensor, patch: torch.Tensor) -> torch.Tensor:
            return patch

    output_dataset = OutputDataset(
        same_as_group="src:dest", dataset_filename="./Output:mha", group="out", patch_combine=None, reduction="Mean"
    )
    output_dataset.patch_combine = Last()
    output_dataset._streaming_enabled = False
    dataset = _single_patch_dataset_iter()
    output_dataset.add_layer(0, 0, 0, torch.rand(3, 2, 2), dataset, Attribute(), [3, 3, 3])
    assert output_dataset._get_output(0, 0, [3, 3, 3], dataset).shape == (1, 3, 2, 2)
