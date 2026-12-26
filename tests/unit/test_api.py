# Copyright (c) 2025 Valentin Boussot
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

"""The Python front door (:mod:`konfai.api`): live objects and the YAML file are two spellings of
one engine. Pins the kwargs recording, the object->tree serialization, the run contract (raise, not
exit; the process env left as found; one workflow at a time), and byte-identity between the two
spellings of the same run."""

import copy
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

sitk = pytest.importorskip("SimpleITK")

from konfai import api  # noqa: E402
from konfai.data.augmentation import Flip  # noqa: E402
from konfai.data.reduction import Std  # noqa: E402
from konfai.data.transform import (  # noqa: E402
    Clip,
    Crop,
    Expand,
    Magnitude,
    Resample,
    Save,
    Squeeze,
    Standardize,
    Write,
)
from konfai.metric.measure import MAE, Dice  # noqa: E402
from konfai.predictor import OutputDataset  # noqa: E402
from konfai.utils.errors import ConfigError, DatasetManagerError, KonfAIError  # noqa: E402

# --------------------------------------------------------------------------- recording and trees


def test_a_stage_records_the_arguments_as_given() -> None:
    stage = Clip(min_value=-100.0, max_value=300.0)
    assert stage._konfai_given == {"min_value": -100.0, "max_value": 300.0}


def test_a_criterion_records_too() -> None:
    assert "labels" in Dice(labels=[1, 2])._konfai_given


def test_a_subclass_with_no_init_of_its_own_records_the_inherited_one() -> None:
    """Accuracy inherits Criterion's constructor whole: the recording must come with it."""
    from konfai.metric.measure import Accuracy

    assert Accuracy()._konfai_given == {}


def test_a_repeated_mapping_stage_is_qualified_by_resolution() -> None:
    """The second occurrence of a bare mapping name gets the module the binder would resolve."""
    tree = api._chain_tree(
        [{"Clip": {"min_value": 0.0}}, {"Clip": {"max_value": 1.0}}],
        api._STAGE_MODULES,
        "chains.CT.CT",
    )
    assert list(tree) == ["Clip", "konfai.data.transform:Clip"]


def test_a_numpy_scalar_is_spelled_as_a_plain_scalar() -> None:
    """np.float64 IS a float subclass; unspelled, ruamel refuses it at dump time."""
    spelled = api._yaml_safe(np.float64(1.5), "chains.CT.CT.Clip.min_value")
    assert type(spelled) is float and spelled == 1.5


def test_a_config_file_is_copied_not_rewritten(tmp_path: Path) -> None:
    """Reading a config rewrites it; a caller's file is not this call's to rewrite."""
    source = tmp_path / "Prediction.yml"
    source.write_text("Predictor: {}\n", encoding="utf-8")
    copy = api._config_copy(source)
    assert copy != source
    assert Path(copy).read_text(encoding="utf-8") == source.read_text(encoding="utf-8")


def test_a_subclass_delegating_to_super_keeps_its_own_spelling() -> None:
    """The recorded spelling is the caller's: a subclass expanding into ``Resample`` arguments
    inside ``super().__init__`` records its OWN kwargs, so the tree references the subclass with
    what the caller wrote and rebinds identically."""

    class FieldBeside(Resample):
        def __init__(self, group: str) -> None:
            super().__init__(field_group=group)

    assert FieldBeside(group="DVF")._konfai_given == {"group": "DVF"}


def test_the_chain_tree_is_the_yaml_subtree() -> None:
    tree = api._chain_tree([Clip(min_value=0.0), Write(dataset="./Out:mha")], api._STAGE_MODULES, "chains.CT.CT")
    assert tree == {"Clip": {"min_value": 0.0}, "Write": {"dataset": "./Out:mha"}}


def test_an_unrecordable_stage_is_refused_by_name() -> None:
    class VarArgs(Clip):
        def __init__(self, *bounds: float) -> None:
            super().__init__(min_value=min(bounds))

    with pytest.raises(ConfigError, match="VarArgs"):
        api._chain_tree([VarArgs(1.0, 2.0)], api._STAGE_MODULES, "chains.CT.CT")


def test_a_non_spellable_argument_is_refused_by_name() -> None:
    with pytest.raises(ConfigError, match="max_value"):
        api._chain_tree([Clip(max_value=np.ones(2))], api._STAGE_MODULES, "chains.CT.CT")


# ------------------------------------------------------------------------------------ run contract


def _write_case(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(sitk.GetImageFromArray(values), str(path))


@pytest.fixture()
def cohort(tmp_path: Path) -> Path:
    rng = np.random.default_rng(7)
    for case in ("P000", "P001"):
        _write_case(tmp_path / "Raw" / case / "CT.mha", rng.normal(0.0, 200.0, (6, 7, 8)).astype(np.float32))
    return tmp_path


def test_objects_and_yaml_are_two_spellings_of_one_run(cohort: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(cohort)
    result = api.transform(
        "BY_OBJECTS",
        "./Raw:mha",
        {"CT": {"CT": [Clip(min_value=-50.0, max_value=100.0), Write(dataset="./OutA:mha")]}},
        transforms_dir=cohort / "Transforms",
        quiet=True,
    )
    api.transform(
        "BY_TREE",
        "./Raw:mha",
        {"CT": {"CT": {"Clip": {"min_value": -50.0, "max_value": 100.0}, "Write": {"dataset": "./OutB:mha"}}}},
        transforms_dir=cohort / "Transforms",
        quiet=True,
    )
    for case in ("P000", "P001"):
        by_objects = (cohort / "OutA" / case / "CT.mha").read_bytes()
        by_tree = (cohort / "OutB" / case / "CT.mha").read_bytes()
        assert by_objects == by_tree
    assert result.workspace == cohort / "Transforms" / "BY_OBJECTS"
    assert result.outputs[0]["dataset"] == str(cohort / "OutA")
    assert result.outputs[0]["path"] == str(cohort / "OutA")
    assert result.config.is_file()


def test_a_designed_refusal_raises_instead_of_exiting(cohort: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(cohort)
    with pytest.raises(KonfAIError):
        api.transform(
            "NO_WRITE",
            "./Raw:mha",
            {"CT": {"CT": [Clip(min_value=0.0)]}},
            transforms_dir=cohort / "Transforms",
            quiet=True,
        )


def test_the_environment_is_left_as_found(cohort: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(cohort)
    for key in [key for key in os.environ if key.startswith("KONFAI")]:
        monkeypatch.delenv(key)
    api.transform(
        "ENV",
        "./Raw:mha",
        {"CT": {"CT": [Write(dataset="./OutEnv:mha")]}},
        transforms_dir=cohort / "Transforms",
        quiet=True,
    )
    assert [key for key in os.environ if key.startswith("KONFAI")] == []


@pytest.mark.parametrize("second_budget", [None, "1GiB"])
def test_a_calls_memory_budget_does_not_reach_the_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second_budget: str | None
) -> None:
    """The per-rank budget a run publishes is process state: the next call's build reads it before
    that call publishes its own, so it must find what a fresh process finds."""
    from konfai.utils.budget import per_rank_budget_bytes

    monkeypatch.chdir(tmp_path)
    volume = np.zeros((24, 28, 32), dtype=np.float32)
    volume[6:20, 4:22, 10:26] = 1.0
    _write_case(tmp_path / "Raw" / "P001" / "CT.mha", volume)
    api.transform(
        "SMALL",
        "./Raw:mha",
        {"CT": {"CT": [Clip(min_value=0.0, max_value=1.0), Write(dataset="./OutSmall:mha")]}},
        memory_budget="1MiB",
        transforms_dir=tmp_path / "Transforms",
        quiet=True,
    )
    # The Crop measures its foreground box while the chain is bound, before this call's plan runs.
    api.transform(
        "NEXT",
        "./Raw:mha",
        {"CT": {"CT": [Crop(inverse=False), Write(dataset="./OutNext:mha")]}},
        memory_budget=second_budget,
        transforms_dir=tmp_path / "Transforms",
        quiet=True,
    )
    assert sitk.ReadImage(str(tmp_path / "OutNext" / "P001" / "CT.mha")).GetSize() == (16, 18, 14)
    assert per_rank_budget_bytes() is None  # the caller's process is left as found


_PROBE = """
import multiprocessing
import resource
from pathlib import Path

import torch
from konfai.data.transform import Transform
from konfai.utils.budget import host_limited


def _report(queue):
    queue.put(resource.getrlimit(resource.RLIMIT_DATA)[0])


class Probe(Transform):
    \"\"\"Records the data limit of the run and of a process it starts.\"\"\"

    def __init__(self, record: str = "") -> None:
        super().__init__()
        self.record = record

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute) -> torch.Tensor:
        queue = multiprocessing.SimpleQueue()
        child = multiprocessing.Process(target=_report, args=(queue,))
        child.start()
        child.join()
        with Path(self.record).open("a") as record:
            record.write(f"{host_limited()} {queue.get()}\\n")
        return tensor

    def transform_shape(self, group_src: str, name: str, shape: list[int], cache_attribute) -> list[int]:
        return shape
"""

_TWO_RUNS = """
import multiprocessing
import sys

from konfai import api
from konfai.data.transform import Write
from probe import Probe

if __name__ == "__main__":
    multiprocessing.set_start_method("forkserver")
    for budget in ("1GiB", "2GiB"):
        api.transform(
            budget,
            "./Raw:mha",
            {"CT": {"CT": [Probe(record=sys.argv[1]), Write(dataset=f"./Out{budget}:mha")]}},
            memory_budget=budget,
            transforms_dir="./Transforms",
            quiet=True,
        )
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the data limit binds on Linux")
def test_a_later_run_s_processes_never_hold_an_earlier_run_s_host_limit(tmp_path: Path) -> None:
    """Two runs in one process, each held to its own budget on the host: a forkserver the first starts would hold
    that run's limit for every process it starts later, the second run's included."""
    import subprocess  # nosec B404

    _write_case(tmp_path / "Raw" / "P001" / "CT.mha", np.zeros((4, 8, 8), dtype=np.float32))
    (tmp_path / "probe.py").write_text(_PROBE)
    (tmp_path / "two_runs.py").write_text(_TWO_RUNS)
    record = tmp_path / "limits.txt"
    environment = os.environ | {"CUDA_VISIBLE_DEVICES": ""}
    subprocess.run(  # nosec B603
        [sys.executable, "two_runs.py", str(record)], cwd=tmp_path, env=environment, check=True, timeout=300
    )
    (first, _), (second, started) = [tuple(map(int, line.split())) for line in record.read_text().splitlines()]
    assert first != second and started != first


def test_a_quiet_run_prints_nothing(
    cohort: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The build lists the cohort before the run's log captures the console: a quiet run printed that line."""
    monkeypatch.chdir(cohort)
    api.transform(
        "QUIET", "./Raw:mha", {"CT": {"CT": [Write(dataset="./OutQ:mha")]}}, transforms_dir=cohort / "T", quiet=True
    )
    assert capsys.readouterr().out == ""


def test_the_output_is_not_left_open_in_the_callers_process(cohort: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run's pooled h5 read handles are released when the call returns: HDF5 refuses to open for
    writing a file this process still holds for reading, so a notebook could not append to the
    output it just produced (nor to the source it just read)."""
    h5py = pytest.importorskip("h5py")
    monkeypatch.chdir(cohort)
    result = api.transform(
        "H5",
        "./Raw:mha",
        {"CT": {"CT": [Save(dataset="./Cache:h5"), Clip(min_value=0.0), Write(dataset="./OutH5:h5")]}},
        transforms_dir=cohort / "Transforms",
        quiet=True,
    )
    for name in ("Cache.h5", "OutH5.h5"):
        with h5py.File(cohort / name, "a") as handle:
            assert "CT" in handle
    assert result.outputs[0]["dataset"] == str(cohort / "OutH5") and result.outputs[0]["path"] == str(
        cohort / "OutH5.h5"
    )


def test_a_dicom_series_rewritten_between_two_calls_is_read_as_it_now_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another tool re-saves the series in place between two calls: the second call reads the header
    a fresh process reads, not the one the first call memoised."""
    pydicom = pytest.importorskip("pydicom")
    from konfai.utils.dataset import Attribute, Dataset

    monkeypatch.chdir(tmp_path)
    attributes = Attribute()
    attributes["Origin"], attributes["Spacing"], attributes["Direction"] = np.zeros(3), np.ones(3), np.eye(3).flatten()
    volume = np.arange(4 * 8 * 8, dtype=np.int16).reshape(1, 4, 8, 8)
    Dataset(tmp_path / "Raw", "dicom").write("CT", "P000", volume, attributes)

    def run(name: str) -> tuple[float, ...]:
        chains = {"CT": {"CT": [Write(dataset=f"./{name}:mha")]}}
        api.transform(name, "./Raw:dicom", chains, transforms_dir=tmp_path / "Transforms", quiet=True)
        return sitk.ReadImage(str(tmp_path / name / "P000" / "CT.mha")).GetSpacing()

    assert run("First") == (1.0, 1.0, 1.0)
    for path in sorted((tmp_path / "Raw" / "P000" / "CT").glob("*.dcm")):
        dataset = pydicom.dcmread(path)
        dataset.PixelSpacing = [2.0, 2.0]
        dataset.save_as(path)
    from konfai.utils.dicom import read_dicom_series  # the unmemoised read, as a fresh process sees it

    assert tuple(read_dicom_series(tmp_path / "Raw" / "P000" / "CT")[2]) == (2.0, 2.0, 1.0)
    assert run("Second") == (2.0, 2.0, 1.0)


def test_an_ome_zarr_store_replaced_between_two_calls_is_read_as_it_now_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another tool puts a store at the path between two calls: the second call reads the store that
    is there, not the parse the first call memoised."""
    pytest.importorskip("zarr")
    import shutil

    from konfai.utils.dataset import Attribute, Dataset

    monkeypatch.chdir(tmp_path)
    volume = np.zeros((1, 4, 8, 8), np.float32)
    for root, spacing in (("Raw", 1.0), ("Other", 2.0)):
        attributes = Attribute()
        attributes["Origin"], attributes["Direction"] = np.zeros(3), np.eye(3).flatten()
        attributes["Spacing"] = np.full(3, spacing)
        Dataset(tmp_path / root, "omezarr").write("CT", "P000", volume, attributes)

    def run(name: str) -> tuple[float, ...]:
        chains = {"CT": {"CT": [Write(dataset=f"./{name}:mha")]}}
        api.transform(name, "./Raw:omezarr", chains, transforms_dir=tmp_path / "Transforms", quiet=True)
        return sitk.ReadImage(str(tmp_path / name / "P000" / "CT.mha")).GetSpacing()

    assert run("First") == (1.0, 1.0, 1.0)
    shutil.rmtree(tmp_path / "Raw")
    shutil.copytree(tmp_path / "Other", tmp_path / "Raw")
    assert run("Second") == (2.0, 2.0, 2.0)


def test_one_workflow_at_a_time_per_process(cohort: Path) -> None:
    assert api._ACTIVE.acquire(blocking=False)
    try:
        with pytest.raises(ConfigError, match="cannot run while"):
            api.transform("BUSY", "./Raw:mha", {"CT": {"CT": [Write(dataset="./Out:mha")]}})
    finally:
        api._ACTIVE.release()


def test_the_reference_follows_the_case(cohort: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``reference: '{case}'`` adopts, per case, the grid of that case's own entry: two cases whose
    Ref grids differ land each on their own, not both on a memoized first."""
    monkeypatch.chdir(cohort)
    grids = {"P000": ((1.0, 1.2, 0.8), (5.0, -3.0, 2.0)), "P001": ((2.0, 0.7, 1.1), (-8.0, 4.0, 0.5))}
    for case, (spacing, origin) in grids.items():
        reference = sitk.GetImageFromArray(np.zeros((5, 6, 7), dtype=np.float32))
        reference.SetSpacing(spacing)
        reference.SetOrigin(origin)
        sitk.WriteImage(reference, str(cohort / "Raw" / case / "Ref.mha"))
    api.transform(
        "PER_CASE",
        "./Raw:mha",
        {"CT": {"Moved": [Resample(reference="{case}", reference_group="Ref"), Write(dataset="./Moved:mha")]}},
        transforms_dir=cohort / "Transforms",
        on_fallback="error",
        quiet=True,
    )
    for case, (spacing, origin) in grids.items():
        moved = sitk.ReadImage(str(cohort / "Moved" / case / "Moved.mha"))
        assert moved.GetSpacing() == pytest.approx(spacing)
        assert moved.GetOrigin() == pytest.approx(origin)
        assert moved.GetSize() == (7, 6, 5)


@pytest.mark.parametrize(
    ("stored", "written", "verdict"),
    [
        ("nii.gz", "nii.gz", "STREAM"),  # read from its uncompressed twin, written in slabs
        ("gipl", "mha", "LOAD"),  # serves no region and fits: read once
        ("nrrd", "nrrd", "STREAM"),
        ("mhd", "mhd", "WHOLE-VOLUME"),
        ("mha", "mha", "STREAM"),
    ],
)
def test_a_crop_writes_the_region_of_interest_header_on_every_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: str, written: str, verdict: str
) -> None:
    """A case read from disk stacks its geometry (``Origin_0``): whichever route the plan takes, the
    written header is ITK's ``RegionOfInterest`` over the foreground box."""
    monkeypatch.chdir(tmp_path)
    volume = np.zeros((12, 14, 16), dtype=np.float32)
    volume[3:10, 2:11, 5:13] = 1.0  # foreground box: index (x, y, z) = (5, 2, 3), size (8, 9, 7)
    image = sitk.GetImageFromArray(volume)
    image.SetOrigin((0.5, -1.0, 2.5))
    image.SetSpacing((1.05, 0.95, 1.15))
    image.SetDirection((0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0))  # the origin moves along D's columns
    source = tmp_path / "Raw" / "P000" / f"CT.{stored}"
    source.parent.mkdir(parents=True)
    sitk.WriteImage(image, str(source))
    chains = {"CT": {"CT": [Crop(inverse=False), Write(dataset=f"./Out:{written}")]}}

    plan = api.plan_transform(
        "CROP_PLAN", f"./Raw:{stored}", chains, transforms_dir=tmp_path / "Transforms", quiet=True
    )
    assert [entry.verdict for entry in plan.entries] == [verdict]
    api.transform("CROP", f"./Raw:{stored}", chains, transforms_dir=tmp_path / "Transforms", quiet=True)

    expected = sitk.RegionOfInterest(sitk.ReadImage(str(source)), [8, 9, 7], [5, 2, 3])
    cropped = sitk.ReadImage(str(tmp_path / "Out" / "P000" / f"CT.{written}"))
    assert cropped.GetSize() == expected.GetSize()
    assert cropped.GetOrigin() == pytest.approx(expected.GetOrigin(), abs=1e-5)
    assert cropped.GetSpacing() == pytest.approx(expected.GetSpacing(), abs=1e-6)
    assert cropped.GetDirection() == pytest.approx(expected.GetDirection(), abs=1e-6)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(cropped), sitk.GetArrayFromImage(expected))


def test_evaluate_scores_the_stored_values_when_no_chain_is_declared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No chain declared scores the values as stored. Two groups each rescaled to [-1, 1] by their own
    extrema would lose the difference between them: on a pair related by ``0.9 x + 0.05`` the MAE
    would read 1.9e-8 for 0.025."""
    monkeypatch.chdir(tmp_path)
    truth = np.linspace(0.0, 1.0, 6 * 7 * 8, dtype=np.float32).reshape(6, 7, 8)
    prediction = (0.9 * truth + 0.05).astype(np.float32)
    _write_case(tmp_path / "Raw" / "P000" / "CT.mha", truth)
    _write_case(tmp_path / "Raw" / "P000" / "sCT.mha", prediction)

    result = api.evaluate(
        "STORED_VALUES",
        "./Raw:mha",
        {"sCT": {"CT": [MAE()]}},
        evaluations_dir=tmp_path / "Evaluations",
        quiet=True,
        overwrite=True,
    )

    assert result.metrics["TRAIN"]["case"]["sCT:CT:MAE"]["P000"] == pytest.approx(
        float(np.abs(prediction - truth).mean()), rel=1e-5
    )


def test_evaluate_takes_the_none_target_of_a_measure_of_the_output_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A criterion that reads the output alone (a field's Jacobian) is declared under the target ``None``, as a
    config file declares it: the API loads no dataset group of that name."""
    monkeypatch.chdir(tmp_path)
    field = np.zeros((6, 7, 8, 3), dtype=np.float32)
    field[..., 0] = np.linspace(0.0, 2.0, 8, dtype=np.float32)  # a stretch along x: det J > 0 everywhere
    image = sitk.GetImageFromArray(field, isVector=True)
    (tmp_path / "Raw" / "P000").mkdir(parents=True)
    sitk.WriteImage(image, str(tmp_path / "Raw" / "P000" / "DVF.mha"))

    result = api.evaluate(
        "FIELD_ALONE",
        "./Raw:mha",
        {"DVF": {"None": {"JacobianFolding": {}, "JacobianMin": {}}}},
        evaluations_dir=tmp_path / "Evaluations",
        quiet=True,
        overwrite=True,
    )

    case = result.metrics["TRAIN"]["case"]
    assert case["DVF:None:JacobianFolding"]["P000"] == 0.0
    assert case["DVF:None:JacobianMin"]["P000"] == pytest.approx(1.0 + 2.0 / 7, rel=1e-3)


def test_a_local_module_classpath_resolves_from_the_working_directory_as_under_the_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``konfai.main`` puts the working directory on ``sys.path``; a script kept elsewhere and run from the
    experiment directory has only its own directory there, and ``LocalMetric:OffsetMAE`` raised
    ModuleNotFoundError through the API where the CLI resolved it."""
    import sys

    (tmp_path / "LocalMetric.py").write_text(
        "from konfai.metric.measure import MAE\n\n\nclass OffsetMAE(MAE):\n    pass\n", encoding="utf-8"
    )
    truth = np.zeros((6, 7, 8), dtype=np.float32)
    _write_case(tmp_path / "Raw" / "P000" / "CT.mha", truth)
    _write_case(tmp_path / "Raw" / "P000" / "sCT.mha", truth + 2.0)
    elsewhere = [entry for entry in sys.path if entry not in ("", os.getcwd(), str(tmp_path))]
    monkeypatch.setattr(sys, "path", elsewhere)
    monkeypatch.delitem(sys.modules, "LocalMetric", raising=False)
    monkeypatch.chdir(tmp_path)

    result = api.evaluate(
        "LOCAL_MODULE",
        "./Raw:mha",
        {"sCT": {"CT": {"LocalMetric:OffsetMAE": {}}}},
        evaluations_dir=tmp_path / "Evaluations",
        quiet=True,
    )

    assert list(result.metrics["TRAIN"]["case"].values()) == [{"P000": pytest.approx(2.0)}]
    assert sys.path == elsewhere


def test_a_gpu_the_process_does_not_see_is_refused_before_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ids the CLI's --gpu accepts: gpu=[7] under CUDA_VISIBLE_DEVICES='' printed 'Running on cuda:7'
    and scored on CPU."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    _write_case(tmp_path / "Raw" / "P000" / "CT.mha", np.zeros((6, 7, 8), dtype=np.float32))
    _write_case(tmp_path / "Raw" / "P000" / "sCT.mha", np.zeros((6, 7, 8), dtype=np.float32))

    with pytest.raises(ConfigError, match=r"gpu=\[7\] names \[7\].*visible: none"):
        api.evaluate("HIDDEN_GPU", "./Raw:mha", {"sCT": {"CT": [MAE()]}}, gpu=[7], quiet=True)
    assert not (tmp_path / "Evaluations").exists()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


def test_an_evaluation_yml_without_transforms_scores_the_stored_values(tmp_path: Path) -> None:
    """A hand-written Evaluation.yml that leaves out the groups' transforms scores the stored values:
    a min-max Normalize per group would score a prediction 10 HU off its reference at an MAE of 1e-10."""
    from konfai.evaluator import evaluate

    truth = np.linspace(-100.0, 100.0, 6 * 7 * 8, dtype=np.float32).reshape(6, 7, 8)
    _write_case(tmp_path / "Raw" / "P000" / "CT.mha", truth)
    _write_case(tmp_path / "Raw" / "P000" / "sCT.mha", truth + 10.0)
    config = tmp_path / "Evaluation.yml"
    config.write_text(
        "Evaluator:\n"
        "  train_name: NO_CHAIN\n"
        "  metrics:\n"
        "    sCT:\n"
        "      targets_criterions:\n"
        "        CT:\n"
        "          criterions_loader:\n"
        "            MAE: {}\n"
        "  Dataset:\n"
        f"    dataset_filenames: ['{tmp_path / 'Raw'}:mha']\n"
        "    groups_src:\n"
        "      CT:\n"
        "        groups_dest:\n"
        "          CT: {}\n"
        "      sCT:\n"
        "        groups_dest:\n"
        "          sCT: {}\n",
        encoding="utf-8",
    )

    evaluate(overwrite=True, quiet=True, evaluations_file=config, evaluations_dir=tmp_path / "Evaluations")

    report = json.loads((tmp_path / "Evaluations" / "NO_CHAIN" / "Metric_TRAIN.json").read_text(encoding="utf-8"))
    assert report["case"]["sCT:CT:MAE"]["P000"] == pytest.approx(10.0, rel=1e-5)
    assert "Normalize" not in config.read_text(encoding="utf-8")


@pytest.mark.parametrize("workflow", ["evaluate", "predict"])
def test_an_expand_in_a_prediction_or_evaluation_chain_is_refused_before_the_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workflow: str
) -> None:
    """Only TRANSFORM writes an Expand's copies. Here the run once read the case alone, never ran the
    draw past the marker and exited 0 on the untransformed input."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(3)
    for case in ("P000", "P001"):
        for group in ("CT", "sCT"):
            _write_case(tmp_path / "Raw" / case / f"{group}.mha", rng.normal(0.0, 100.0, (4, 8, 8)).astype(np.float32))
    transforms = {"CT": [Expand(nb=2), Flip()]}

    with pytest.raises(ConfigError, match="'Expand' changes how many cases"):
        if workflow == "evaluate":
            api.evaluate(
                "EXPAND",
                "./Raw:mha",
                {"CT": {"sCT": [MAE()]}},
                transforms=transforms,
                evaluations_dir=tmp_path / "Evaluations",
                quiet=True,
            )
        else:
            api.predict_model(
                torch.nn.Conv2d(1, 1, 3, padding=1),
                "./Raw:mha",
                inputs="CT",
                patch=[1, 8, 8],
                output="./Pred:mha",
                transforms=transforms,
                name="EXPAND",
                predictions_dir=tmp_path / "Predictions",
                quiet=True,
            )
    assert not (tmp_path / "Evaluations").exists() and not (tmp_path / "Predictions").exists()


@pytest.mark.parametrize("dim", [0, -4])
def test_a_squeeze_of_the_channel_axis_the_model_reads_keeps_its_one_channel(
    cohort: Path, monkeypatch: pytest.MonkeyPatch, dim: int
) -> None:
    """A case of one channel lost that axis and the run stopped on an IndexError assembling its prediction."""
    monkeypatch.chdir(cohort)
    model = torch.nn.Conv3d(1, 1, 1)
    for name, transforms in (("PLAIN", None), ("SQUEEZE", {"CT": [Squeeze(dim)]})):
        api.predict_model(
            model,
            "./Raw:mha",
            inputs="CT",
            patch=[6, 7, 8],
            output=f"./{name}:mha",
            transforms=transforms,
            name=name,
            predictions_dir=cohort / "Predictions",
            quiet=True,
        )
    for case in ("P000", "P001"):
        plain = cohort / "Predictions" / "PLAIN" / "PLAIN" / case / "PRED.mha"
        assert (cohort / "Predictions" / "SQUEEZE" / "SQUEEZE" / case / "PRED.mha").read_bytes() == plain.read_bytes()


_READ_PROBE = """
import os
import threading

from konfai.data.transform import Transform


class ReadProbe(Transform):
    def __call__(self, name, tensor, cache_attribute):
        with open(os.environ["READ_PROBE_LOG"], "a") as log:
            log.write(name + "\\n")
        return tensor
"""


@pytest.mark.parametrize(
    ("lost_train", "lost_validation"), [(["P001"], []), ([], ["P003"])], ids=["train-row-lost", "validation-row-lost"]
)
def test_a_resumed_evaluation_reads_only_the_cases_it_has_not_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost_train: list[str], lost_validation: list[str]
) -> None:
    """An interrupted run's scored cases are neither read nor transformed again, and each split, a
    split every case of which was scored included, still writes its report from the rows on disk."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "read_probe.py").write_text(_READ_PROBE, encoding="utf-8")
    monkeypatch.setenv("READ_PROBE_LOG", str(tmp_path / "reads.txt"))
    rng = np.random.default_rng(5)
    for case in ("P000", "P001", "P002", "P003"):
        truth = rng.normal(0.0, 100.0, (4, 5, 6)).astype(np.float32)
        _write_case(tmp_path / "Raw" / case / "CT.mha", truth)
        _write_case(tmp_path / "Raw" / case / "sCT.mha", truth + rng.normal(0.0, 10.0, truth.shape).astype(np.float32))

    def run() -> dict[str, dict[str, object]]:
        return api.evaluate(
            "RESUMED",
            "./Raw:mha",
            {"sCT": {"CT": [MAE()]}},
            transforms={"CT": {"read_probe:ReadProbe": {}}},
            dataset_options={"validation": ["P002", "P003"]},
            evaluations_dir=tmp_path / "Evaluations",
            quiet=True,
        ).metrics

    first = run()
    workspace = tmp_path / "Evaluations" / "RESUMED"
    for split, lost in (("TRAIN", lost_train), ("VALIDATION", lost_validation)):
        (workspace / f"Metric_{split}.json").unlink()
        rows = workspace / f"Metric_{split}.cases.rank0.jsonl"
        kept = [line for line in rows.read_text().splitlines() if json.loads(line)["name"] not in lost]
        rows.write_text("".join(f"{line}\n" for line in kept))
    (tmp_path / "reads.txt").unlink()

    resumed = run()

    assert sorted((tmp_path / "reads.txt").read_text().split()) == lost_train + lost_validation
    for split in ("TRAIN", "VALIDATION"):
        assert resumed[split]["case"] == first[split]["case"]


# --------------------------------------------------------------------------- uncertainty vocabulary


def test_std_reduction_matches_torch_incrementally() -> None:
    rng = np.random.default_rng(3)
    members = [torch.from_numpy(rng.normal(size=(1, 4, 5, 6)).astype(np.float32)) for _ in range(5)]
    expected = torch.stack(members).std(0)

    torch.testing.assert_close(Std()(list(members)), expected)

    incremental = Std()
    incremental.start()
    for member in members:
        incremental.accumulate(member)
    torch.testing.assert_close(incremental.finalize(), expected)


def test_std_of_a_single_case_is_zero() -> None:
    member = torch.ones(1, 2, 3)
    assert Std()([member]).abs().max() == 0.0


def test_magnitude_is_the_channel_norm_and_pointwise() -> None:
    from konfai.data.transform import LocalityKind
    from konfai.utils.dataset import Attribute

    field = torch.tensor([[[3.0]], [[4.0]]])
    stage = Magnitude()
    torch.testing.assert_close(stage("case", field, Attribute()), torch.tensor([[[5.0]]]))
    assert stage.patch_locality(Attribute()).kind is LocalityKind.POINTWISE


# ------------------------------------------------------------------------------------- config tree


def test_a_config_tree_must_hold_the_workflow_root() -> None:
    from konfai.utils.runtime.environment import _materialized_config

    with pytest.raises(ConfigError, match="Transformer"):
        _materialized_config({"Trainer": {}}, "Transformer")
    path = _materialized_config({"Transformer": {"name": "X"}}, "Transformer")
    assert path.is_file()


# ---------------------------------------------------------------------------- component discovery


def test_list_components_names_the_config_vocabulary() -> None:
    """The catalog answers with the exact spelling a YAML config references each component by."""
    transforms = {component.name: component for component in api.list_components("transform")}
    assert transforms["Resample"].config_reference == "Resample" and transforms["Resample"].doc

    assert {"Dice", "MAE"} <= {component.name for component in api.list_components("criterion")}
    assert "Median" in {component.name for component in api.list_components("reduction")}
    assert "CosineAnnealing" in {component.name for component in api.list_components("scheduler")}
    assert "Flip" in {component.name for component in api.list_components("augmentation")}
    assert "Conv" in {component.name for component in api.list_components("block")}

    models = {component.config_reference for component in api.list_components("model")}
    assert "default|UNet.yml" in models  # the declarative catalog
    assert "segmentation.UNet.UNet" in models  # the Python catalog, in Model.classpath spelling


def test_a_declarative_model_is_listed_with_the_summary_of_its_header() -> None:
    """``konfai list model`` prints one line per model: a declarative file's summary is its header's
    first paragraph, not the whole header (up to 67 comment lines)."""
    docs = {
        component.config_reference: component.doc
        for component in api.list_components("model")
        if component.config_reference.startswith("default|")
    }
    assert docs["default|DynUNet.yml"] == "Declarative KonfAI DynUNet (nnU-Net-style dynamic U-Net)."
    assert docs["default|AttentionUNet.yml"] == (
        "Declarative KonfAI Attention U-Net (Oktay et al., 2018,"
        ' "Attention U-Net: Learning Where to Look for the Pancreas", arXiv:1804.03999).'
    )
    assert all(doc and len(doc) < 400 for doc in docs.values()), docs


@pytest.mark.parametrize("kind", ["optimizer", "transforms", "loss"])
def test_list_components_refuses_a_name_that_is_no_kind(kind: str) -> None:
    with pytest.raises(ConfigError, match="Expected one of: transform, augmentation, criterion"):
        api.list_components(kind)


# ------------------------------------------------------------- a model YAML named by a relative path


def test_a_relative_model_yaml_is_anchored_to_the_config_files_directory(tmp_path: Path) -> None:
    """The copy lives in a scratch directory, and a relative model YAML resolves next to the
    config file that names it: anchored here, or the shipped examples' ``classpath: UNet.yml``
    would be looked for in the scratch directory."""
    (tmp_path / "UNet.yml").write_text("name: UNet\n", encoding="utf-8")
    source = tmp_path / "Config.yml"
    source.write_text("Trainer:\n  Model:\n    classpath: UNet.yml  # the shipped spelling\n", encoding="utf-8")
    copy = api._config_copy(source)
    assert f"classpath: {tmp_path.resolve() / 'UNet.yml'}" in Path(copy).read_text(encoding="utf-8")
    assert "Trainer:\n  Model:\n    classpath: UNet.yml" in source.read_text(encoding="utf-8")  # untouched


def test_a_tree_anchors_a_relative_model_yaml_to_the_working_directory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    tree = api._config_copy({"Predictor": {"Model": {"classpath": "nets/UNet.yml"}}})
    assert tree["Predictor"]["Model"]["classpath"] == str(tmp_path.resolve() / "nets" / "UNet.yml")


def test_catalog_absolute_and_class_spellings_are_left_alone(tmp_path: Path) -> None:
    tree = {
        "Trainer": {
            "Model": {"classpath": "default|UNet.yml"},
            "Other": {"classpath": str(tmp_path / "abs.yml")},
            "Class": {"classpath": "Model:MyNet"},
        }
    }
    assert api._config_copy(dict(tree)) == tree
    source = tmp_path / "Prediction.yml"
    source.write_text("Predictor:\n  Model:\n    classpath: default|UNet.yml\n", encoding="utf-8")
    assert Path(api._config_copy(source)).read_bytes() == source.read_bytes()


def test_a_call_releases_its_scratch_config_and_restores_the_callers_rng(
    cohort: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tree is materialized under a scratch directory a spawned rank re-reads; it was removed at
    interpreter exit only, so a notebook's thousandth call held a thousand. And building a workflow
    draws (the split, the init): the caller's generators come back as they were."""
    import random
    import tempfile

    from konfai.utils.runtime.environment import _SCRATCH_CONFIGS

    monkeypatch.chdir(cohort)
    # A directory of its own: the system one is shared with the other test workers' scratch configs.
    scratch_root = cohort / "tmp"
    scratch_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch_root))
    before = {p.name for p in scratch_root.glob("konfai_transformer_*")}
    random.seed(3)
    torch.manual_seed(5)
    states = (random.getstate(), torch.get_rng_state().clone(), np.random.get_state()[1].copy())
    registered = len(_SCRATCH_CONFIGS)

    api.transform(
        "SCOPED",
        "./Raw:mha",
        {"CT": {"CT": [Write(dataset="./OutScoped:mha")]}},
        transforms_dir=cohort / "Transforms",
        quiet=True,
    )

    assert {p.name for p in scratch_root.glob("konfai_transformer_*")} == before
    assert len(_SCRATCH_CONFIGS) == registered
    assert random.getstate() == states[0]
    assert torch.equal(torch.get_rng_state(), states[1])
    assert np.array_equal(np.random.get_state()[1], states[2])


def test_a_third_stage_of_one_class_is_spelled_by_occurrence() -> None:
    tree = api._chain_tree(
        [Clip(min_value=0.0), Clip(max_value=1.0), Clip(min_value=0.5)], api._STAGE_MODULES, "chains.CT.CT"
    )
    assert list(tree) == ["Clip", "konfai.data.transform:Clip", "Clip#3"]


def test_three_clips_run_as_one_chain(cohort: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The third occurrence binds under Clip#3 and runs in order: three nested clips equal the
    innermost."""
    monkeypatch.chdir(cohort)
    api.transform(
        "THREE",
        "./Raw:mha",
        {
            "CT": {
                "CT": [
                    Clip(min_value=-100.0, max_value=100.0),
                    Clip(min_value=-50.0, max_value=80.0),
                    Clip(min_value=-20.0, max_value=60.0),
                    Write(dataset="./OutThree:mha"),
                ]
            }
        },
        transforms_dir=cohort / "Transforms",
        quiet=True,
    )
    api.transform(
        "ONE",
        "./Raw:mha",
        {"CT": {"CT": [Clip(min_value=-20.0, max_value=60.0), Write(dataset="./OutOne:mha")]}},
        transforms_dir=cohort / "Transforms",
        quiet=True,
    )
    for case in ("P000", "P001"):
        three = sitk.GetArrayFromImage(sitk.ReadImage(str(cohort / "OutThree" / case / "CT.mha")))
        one = sitk.GetArrayFromImage(sitk.ReadImage(str(cohort / "OutOne" / case / "CT.mha")))
        np.testing.assert_array_equal(three, one)


@pytest.mark.parametrize("live_objects", [False, True])
def test_repeated_qualified_stages_preserve_their_module_and_application_order(
    cohort: Path, monkeypatch: pytest.MonkeyPatch, live_objects: bool
) -> None:
    import sys
    from types import ModuleType

    modules = [ModuleType("first_clip_module"), ModuleType("second_clip_module")]
    for module in modules:
        module.Clip = type("Clip", (Clip,), {"__module__": module.__name__})
        monkeypatch.setitem(sys.modules, module.__name__, module)
    kwargs = [{"min_value": -100.0}, {"max_value": 80.0}, {"min_value": -20.0}, {"max_value": 60.0}]
    stages = [
        modules[index % 2].Clip(**arguments) if live_objects else {f"{modules[index % 2].__name__}:Clip": arguments}
        for index, arguments in enumerate(kwargs)
    ]
    output = cohort / "Qualified"
    api.transform(
        "QUALIFIED",
        f"{cohort / 'Raw'}:mha",
        {"CT": {"CT": [*stages, Write(dataset=f"{output}:mha")]}},
        transforms_dir=cohort / "Transforms",
        quiet=True,
    )
    for case in ("P000", "P001"):
        source = sitk.GetArrayFromImage(sitk.ReadImage(str(cohort / "Raw" / case / "CT.mha")))
        predicted = sitk.GetArrayFromImage(sitk.ReadImage(str(output / case / "CT.mha")))
        np.testing.assert_array_equal(predicted, np.clip(source, -20.0, 60.0))


@pytest.mark.parametrize("workflow", ["plan", "predict"])
@pytest.mark.parametrize("missing_input", [False, True])
def test_plans_and_live_predictions_release_scratch_on_success_and_failure(
    cohort: Path, monkeypatch: pytest.MonkeyPatch, workflow: str, missing_input: bool
) -> None:
    import random
    import tempfile

    from konfai.utils.runtime.environment import _SCRATCH_CONFIGS

    created: list[Path] = []
    mkdtemp = tempfile.mkdtemp

    def tracked_mkdtemp(*args, **kwargs):
        path = Path(mkdtemp(*args, **kwargs))
        if path.name.startswith("konfai_"):
            created.append(path)
        return str(path)

    monkeypatch.setattr(tempfile, "mkdtemp", tracked_mkdtemp)
    source = f"{cohort / ('Missing' if missing_input else 'Raw')}:mha"
    output = cohort / "ScopedOutput"
    model = torch.nn.Conv3d(1, 1, 1)
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
    registered = len(_SCRATCH_CONFIGS)

    def call():
        if workflow == "plan":
            return api.plan_transform(
                "SCOPED_PLAN",
                source,
                {"CT": {"CT": [Write(dataset=f"{output}:mha")]}},
                transforms_dir=cohort / "Transforms",
                quiet=True,
            )
        return api.predict_model(
            model,
            source,
            inputs="CT",
            patch=[6, 7, 8],
            output=f"{output}:mha",
            predictions_dir=cohort / "Predictions",
            quiet=True,
        )

    if missing_input:
        with pytest.raises(KonfAIError, match="Group source 'CT'"):
            call()
    else:
        result = call()
        assert result is not None
        if workflow == "predict":
            predicted = sitk.ReadImage(str(output / "P000" / "PRED.mha"))
            assert predicted.GetSize() == (8, 7, 6)
    assert created, "the workflow exercised its actual scratch-config path"
    assert not any(path.exists() for path in created)
    assert len(_SCRATCH_CONFIGS) == registered
    assert random.getstate() == states[0]
    assert np.array_equal(np.random.get_state()[1], states[1][1])
    assert torch.equal(torch.get_rng_state(), states[2])


@pytest.mark.parametrize("output", ["./Pred", "C:\\out\\Pred", "s3://bucket/pred"])
def test_predict_model_refuses_an_output_without_its_format(output: str) -> None:
    """A drive letter and a URI scheme carry a colon that does not name the format."""
    with pytest.raises(ConfigError, match="must name a dataset root and its format"):
        api.predict_model(torch.nn.Conv3d(1, 1, 1), "./Dataset:mha", inputs="CT", patch=[4, 4, 4], output=output)


def test_released_scratch_does_not_accumulate_exit_callbacks(tmp_path: Path) -> None:
    import atexit

    from konfai.utils.runtime.environment import _SCRATCH_CONFIGS, register_scratch_config, release_scratch_configs

    before = atexit._ncallbacks()
    for index in range(3):
        scratch = tmp_path / str(index)
        scratch.mkdir()
        mark = len(_SCRATCH_CONFIGS)
        register_scratch_config(scratch)
        release_scratch_configs(mark)
        assert not scratch.exists()
    assert atexit._ncallbacks() == before


# ------------------------------------------------------------------------------ bring your model


def test_a_model_built_in_python_trains_and_predicts_in_ten_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ten-line path: an ``nn.Module`` with one tensor in and one out, a dataset root, the
    groups it reads and scores, a loss, a patch. Trained one epoch on the CPU, then predicted three
    times: from the checkpoint the training wrote, as logits and as a label map, and from the weights
    the module holds in memory."""
    from konfai.data.transform import Argmax, TensorCast
    from konfai.metric.measure import CrossEntropyLoss

    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(3)
    for case in ("P000", "P001"):
        _write_case(tmp_path / "Raw" / case / "CT.mha", rng.normal(0.0, 100.0, (4, 8, 8)).astype(np.float32))
        _write_case(tmp_path / "Raw" / case / "SEG.mha", rng.integers(0, 2, (4, 8, 8)).astype(np.uint8))
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(4, 2, 1))

    checkpoints = api.train_model(
        model,
        "./Raw:mha",
        inputs="CT",
        targets="SEG",
        loss=CrossEntropyLoss(),
        patch=[1, 8, 8],
        epochs=1,
        batch_size=2,
        transforms={"SEG": [TensorCast(dtype="int64")]},
        validation=0.5,
        name="TEN_LINES",
        manual_seed=1,
        checkpoints_dir=tmp_path / "Checkpoints",
        statistics_dir=tmp_path / "Statistics",
        quiet=True,
    )
    saved = sorted(checkpoints.glob("[0-9]*.pt"))
    assert checkpoints == tmp_path / "Checkpoints" / "TEN_LINES"
    assert len(saved) == 1, "the documented glob matches the one dated checkpoint BEST keeps, not resume_latest.pt"
    record = (tmp_path / "Statistics" / "TEN_LINES" / "Trainer.yml").read_text(encoding="utf-8")
    assert "konfai.api:live_model" in record, (
        "the run record names the live model, as every run keeps its resolved config"
    )

    workspace = api.predict_model(
        model,
        "./Raw:mha",
        inputs="CT",
        patch=[1, 8, 8],
        output="./Pred:mha",
        checkpoints=saved[-1],
        name="TEN_LINES",
        predictions_dir=tmp_path / "Predictions",
        quiet=True,
    )
    assert workspace == tmp_path / "Predictions" / "TEN_LINES"
    # A relative output root lands under the run's workspace, as it does for every prediction.
    predicted = sitk.GetArrayFromImage(sitk.ReadImage(str(workspace / "Pred" / "P000" / "PRED.mha")))
    assert predicted.shape == (4, 8, 8, 2), "the two logit channels, as a vector image on the case's grid"

    # The documented snippet writes a label map: the logits reduced before the write.
    labels_workspace = api.predict_model(
        model,
        "./Raw:mha",
        inputs="CT",
        patch=[1, 8, 8],
        output="./Labels:mha",
        checkpoints=saved[-1],
        final_transforms=[Argmax(), TensorCast(dtype="uint8")],
        name="TEN_LINES_LABELS",
        predictions_dir=tmp_path / "Predictions",
        quiet=True,
    )
    labels = sitk.ReadImage(str(labels_workspace / "Labels" / "P000" / "PRED.mha"))
    assert labels.GetNumberOfComponentsPerPixel() == 1 and labels.GetPixelID() == sitk.sitkUInt8
    np.testing.assert_array_equal(sitk.GetArrayFromImage(labels), predicted.argmax(-1))

    # No checkpoint named: the weights the module holds are what predicts, written as one for the run.
    live_workspace = api.predict_model(
        model,
        "./Raw:mha",
        inputs="CT",
        patch=[1, 8, 8],
        output=f"{tmp_path / 'PredLive'}:mha",  # absolute: written where it says
        name="TEN_LINES_LIVE",
        predictions_dir=tmp_path / "Predictions",
        quiet=True,
    )
    assert live_workspace == tmp_path / "Predictions" / "TEN_LINES_LIVE"
    live = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "PredLive" / "P000" / "PRED.mha")))
    assert live.shape == predicted.shape
    (
        np.testing.assert_allclose(live, predicted, rtol=1e-5, atol=1e-5),
        "the checkpoint holds the weights the module holds",
    )


def test_a_live_model_token_is_released_when_the_run_returns() -> None:
    model = object()
    with api._registered_live_model(model) as token:
        assert api.live_model(token) is model
    assert token not in api._LIVE_MODELS
    with pytest.raises(ConfigError, match="No live model"):
        api.live_model(token)


def test_a_live_model_refuses_several_ranks() -> None:
    with pytest.raises(ConfigError, match="one rank"):
        api.train_model(
            torch.nn.Identity(), "./Raw:mha", inputs="CT", targets="SEG", loss=[], patch=[1, 8, 8], gpu=[0, 1]
        )


def test_a_monai_unet_trains_and_predicts_through_the_same_ten_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The library model the adoption page promises: MONAI's UNet, untouched, through train_model
    and predict_model."""
    monai_nets = pytest.importorskip("monai.networks.nets")
    from konfai.data.transform import TensorCast
    from konfai.metric.measure import CrossEntropyLoss

    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(5)
    for case in ("P000", "P001"):
        _write_case(tmp_path / "Raw" / case / "CT.mha", rng.normal(0.0, 100.0, (4, 16, 16)).astype(np.float32))
        _write_case(tmp_path / "Raw" / case / "SEG.mha", rng.integers(0, 3, (4, 16, 16)).astype(np.uint8))
    model = monai_nets.UNet(spatial_dims=2, in_channels=1, out_channels=3, channels=(4, 8, 16), strides=(2, 2))

    checkpoints = api.train_model(
        model,
        "./Raw:mha",
        inputs="CT",
        targets="SEG",
        loss=CrossEntropyLoss(),
        patch=[1, 16, 16],
        epochs=1,
        batch_size=2,
        transforms={"SEG": [TensorCast(dtype="int64")]},
        validation=0.5,
        name="MONAI",
        manual_seed=1,
        checkpoints_dir=tmp_path / "Checkpoints",
        statistics_dir=tmp_path / "Statistics",
        quiet=True,
    )
    workspace = api.predict_model(
        model,
        "./Raw:mha",
        inputs="CT",
        patch=[1, 16, 16],
        output="./Pred:mha",
        checkpoints=sorted(checkpoints.glob("[0-9]*.pt"))[-1],
        name="MONAI",
        predictions_dir=tmp_path / "Predictions",
        quiet=True,
    )
    predicted = sitk.GetArrayFromImage(sitk.ReadImage(str(workspace / "Pred" / "P001" / "PRED.mha")))
    assert predicted.shape == (4, 16, 16, 3)


def _wrapped_model_training(tmp_path: Path, model: dict) -> dict:
    rng = np.random.default_rng(5)
    for case in ("P000", "P001"):
        _write_case(tmp_path / "Raw" / case / "CT.mha", rng.normal(0.0, 1.0, (4, 16, 16)).astype(np.float32))
        _write_case(tmp_path / "Raw" / case / "SEG.mha", rng.integers(0, 2, (4, 16, 16)).astype(np.uint8))
    groups = {
        "CT": {"groups_dest": {"CT": {"transforms": None, "patch_transforms": None, "is_input": True}}},
        "SEG": {
            "groups_dest": {
                "SEG": {"transforms": {"TensorCast": {"dtype": "int64"}}, "patch_transforms": None, "is_input": False}
            }
        },
    }
    dataset = {
        "dataset_filenames": ["./Raw:mha"],
        "groups_src": groups,
        "augmentations": None,
        "Patch": {"patch_size": [1, 16, 16]},
        "batch_size": 2,
        "validation": 0.5,
    }
    return {"Trainer": {"train_name": "WRAPPED", "manual_seed": 1, "epochs": 1, "Model": model, "Dataset": dataset}}


@pytest.mark.parametrize(("patch", "overlap"), [([16, 16, 16], None), ([8, 8, 8], 0)], ids=["whole", "patches"])
def test_a_layer_at_half_resolution_is_written_on_its_own_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patch: list[int], overlap: int | None
) -> None:
    """OutputLayerDataset writes an output tied to no input group: a stride-2 layer comes out on a grid half the
    size, its first voxel on the input's first. A layer that does not fit the memory budget is refused."""
    monkeypatch.chdir(tmp_path)
    image = sitk.GetImageFromArray(np.random.default_rng(0).random((16, 16, 16), dtype=np.float32))
    image.SetSpacing((1.0, 1.0, 2.0))
    image.SetOrigin((5.0, 5.0, 5.0))
    (tmp_path / "Dataset" / "CASE_0").mkdir(parents=True)
    sitk.WriteImage(image, str(tmp_path / "Dataset" / "CASE_0" / "CT.mha"))
    copy_config = api._config_copy

    def as_layer(tree: dict) -> Path:
        output = tree["Predictor"]["outputs_dataset"]["Model"]["OutputDataset"]
        output["name_class"] = "OutputLayerDataset"
        del output["same_as_group"]
        return copy_config(tree)

    monkeypatch.setattr(api, "_config_copy", as_layer)
    torch.manual_seed(0)
    model = torch.nn.Conv3d(1, 4, 3, stride=2, padding=1)

    api.predict_model(
        model, "./Dataset:mha", inputs="CT", patch=patch, overlap=overlap, output="./Pred:mha", quiet=True
    )

    written = sitk.ReadImage(str(next(tmp_path.glob("**/Pred/CASE_0/PRED.mha"))))
    assert written.GetSize() == (8, 8, 8) and written.GetNumberOfComponentsPerPixel() == 4
    assert written.GetSpacing() == (2.0, 2.0, 4.0) and written.GetOrigin() == (5.0, 5.0, 5.0)
    if patch == [16, 16, 16]:
        with torch.no_grad():
            expected = model(torch.from_numpy(sitk.GetArrayFromImage(image))[None, None])[0].numpy()
        # The prediction combines in float16.
        np.testing.assert_allclose(np.moveaxis(sitk.GetArrayFromImage(written), -1, 0), expected, atol=1e-3)

    # The 8x8x8 grid of four float32 channels, with its weight, is 10 kB; one of its patches is 1.3 kB.
    monkeypatch.setattr(OutputDataset, "_budget_bytes", lambda self: 5000.0)
    with pytest.raises(KonfAIError, match="memory budget"):
        api.predict_model(
            model, "./Dataset:mha", inputs="CT", patch=patch, overlap=overlap, output="./Big:mha", quiet=True
        )


def test_the_adoption_page_s_monai_model_block_trains_one_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """docs/source/usage/adopting-konfai.md shows a MONAI network named by classpath, with its loss on
    the wrapped module's output. The block, as printed, trains."""
    import re

    from ruamel.yaml import YAML

    pytest.importorskip("monai.networks.nets")
    page = Path(__file__).resolve().parents[2] / "docs" / "source" / "usage" / "adopting-konfai.md"
    blocks = re.findall(r"```yaml\n(.*?)```", page.read_text(encoding="utf-8"), re.S)
    block = next(body for body in blocks if "classpath: monai.networks.nets:" in body)
    monkeypatch.chdir(tmp_path)

    checkpoints = api.train(
        _wrapped_model_training(tmp_path, YAML(typ="safe").load(block)["Model"]),
        checkpoints_dir=tmp_path / "Checkpoints",
        statistics_dir=tmp_path / "Statistics",
        quiet=True,
    )

    assert sorted(checkpoints.glob("[0-9]*.pt")), "one epoch wrote a checkpoint"


def _session_tree(token: str, transforms: dict | None = None, patch: tuple[int, ...] = (1, 8, 8)) -> dict:
    """A prediction config of the live model for a session: the session puts its own stores in place of the roots."""
    output = {
        "name_class": "OutputDataset",
        "before_reduction_transforms": None,
        "after_reduction_transforms": None,
        "final_transforms": None,
        "dataset_filename": "./Unused:mha",
        "group": "PRED",
        "same_as_group": "CT:CT",
        "reduction": "Mean",
    }
    return {
        "Predictor": {
            "Model": {
                "classpath": "konfai.api:live_model",
                "live_model": {
                    "token": token,
                    "in_channels": 1,
                    "dim": 2,
                    "outputs_criterions": None,
                    "ModelPatch": None,
                },
            },
            "Dataset": {
                "groups_src": api._group_tree("CT", None, transforms),
                "augmentations": None,
                "Patch": api._patch_tree(list(patch), None, 0),
                "dataset_filenames": ["./Unused:mha"],
                "batch_size": 1,
            },
            "outputs_dataset": {"Model": {"OutputDataset": output}},
            "train_name": "SESSION",
            "autocast": False,
            "combine": "Mean",
        }
    }


@pytest.mark.parametrize("mode", ["tile", "resample"])
def test_a_prediction_session_sizes_its_patch_afresh_for_each_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """What a run sizes on its own cases (the free patch axes, a ``resample`` patch's coarsening) is sized again on
    the next run's: a later, larger case is neither cut to the window nor coarsened to the grid an earlier one set,
    and gives what the file-based prediction writes."""
    from konfai.utils.dataset.attribute import image_to_data

    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    # a model that halves its input: the free axes are rounded up to even sizes, sized on the run's cases
    model = torch.nn.Sequential(
        torch.nn.AvgPool2d(2), torch.nn.Upsample(scale_factor=2), torch.nn.Conv2d(1, 2, 3, padding=1)
    )
    rng = np.random.default_rng(3)
    # tile: the small case first sets a window the large one would be cut to; resample: the large one is coarsened
    sides = (7, 24) if mode == "tile" else (24, 7)
    for case, side in zip(("P000", "P001"), sides, strict=True):
        _write_case(tmp_path / "Raw" / case / "CT.mha", rng.normal(0.0, 1.0, (2, side, side)).astype(np.float32))
    with api._registered_live_model(model) as token:
        checkpoint = api._live_checkpoint(model, tmp_path)
        tree = _session_tree(token, patch=(1, 0, 0))
        if mode == "resample":  # every case coarsened to a 2 x 8 x 8 grid
            tree["Predictor"]["Dataset"]["Patch"].update(mode="resample", max_voxels=2 * 8 * 8)
        files = copy.deepcopy(tree)
        files["Predictor"]["Dataset"]["dataset_filenames"] = ["./Raw:mha"]
        files["Predictor"]["outputs_dataset"]["Model"]["OutputDataset"]["dataset_filename"] = "./Pred:mha"
        workspace = api.predict([checkpoint], files, quiet=True, predictions_dir=tmp_path / "Predictions")
        with api.PredictionSession([checkpoint], tree, predictions_dir=tmp_path / "Session") as session:
            for case in ("P000", "P001"):
                image = sitk.ReadImage(str(tmp_path / "Raw" / case / "CT.mha"))
                values, _ = session.run({case: {"CT": image_to_data(image)}})[case]["PRED"]
                expected = sitk.GetArrayFromImage(sitk.ReadImage(str(workspace / "Pred" / case / "PRED.mha")))
                np.testing.assert_allclose(np.moveaxis(values, 0, -1), expected, rtol=0, atol=1e-6, err_msg=case)


@pytest.mark.parametrize(("shape", "patch"), [((8, 8), None), ((8, 8), ()), ((8, 8), (0, 0)), ((4, 8, 8), (1, 0, 0))])
def test_an_image_of_fewer_axes_than_the_network_convolves_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: tuple[int, ...], patch: tuple[int, ...] | None
) -> None:
    """torch reads the batch of a 2-D image as one volume without a batch: the prediction was written, and wrong."""
    monkeypatch.chdir(tmp_path)
    image = np.zeros((1, *shape), dtype=np.float32), {}
    model = torch.nn.Sequential(torch.nn.Conv3d(1, 2, 3, padding=1))
    with api._registered_live_model(model) as token:
        checkpoint = api._live_checkpoint(model, tmp_path)
        tree = _session_tree(token, patch=patch or ())
        if patch is None:
            tree["Predictor"]["Dataset"]["Patch"] = "None"
        with (
            pytest.raises(DatasetManagerError, match=r"convolves 3 axes, and case 'FLAT.*' gives it 2"),
            api.PredictionSession([checkpoint], tree, predictions_dir=tmp_path / "Session") as session,
        ):
            session.run({"FLAT": {"CT": image}})


def test_an_empty_patch_size_is_the_whole_case_whatever_its_axes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``patch_size: []`` declares no axis: one session runs a 2-D case then a 3-D one, whole, or cut under a cap."""
    monkeypatch.chdir(tmp_path)
    model, seen = torch.nn.Sequential(torch.nn.LeakyReLU()), []
    model.register_forward_pre_hook(lambda _module, inputs: seen.append(tuple(inputs[0].shape[2:])))
    with api._registered_live_model(model) as token:
        checkpoint = api._live_checkpoint(model, tmp_path)
        for cap, windows in ((None, [(9, 8), (5, 9, 8)]), (200, [(9, 8), (5, 5, 8), (5, 5, 8)])):
            tree = _session_tree(token, patch=())
            tree["Predictor"]["Dataset"]["Patch"].update(max_voxels=cap, overlap=0)
            seen.clear()
            with api.PredictionSession([checkpoint], tree, predictions_dir=tmp_path / "Session") as session:
                for shape in ((9, 8), (5, 9, 8)):
                    image = np.ones((1, *shape), dtype=np.float32), {}
                    values, _ = session.run({"P": {"CT": image}})["P"]["PRED"]
                    np.testing.assert_array_equal(values, image[0])
            assert seen == windows


def test_a_session_s_forward_draws_the_seed_of_the_case_it_is_handed_on_every_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A forward's case seed is drawn from the case's name the session is handed, not from the name a run stages it
    under: the same on every run of the case, as KonfAI Edge draws it."""
    from konfai.utils.dataset.attribute import image_to_data
    from konfai.utils.runtime import case_seed, drawn_seed

    monkeypatch.chdir(tmp_path)
    seeds = []

    class Seeded(torch.nn.Conv2d):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seeds.append(case_seed())
            return super().forward(x)

    model = torch.nn.Sequential(Seeded(1, 2, 3, padding=1))
    _write_case(tmp_path / "Raw" / "CT.mha", np.random.default_rng(0).normal(size=(2, 8, 8)).astype(np.float32))
    image = image_to_data(sitk.ReadImage(str(tmp_path / "Raw" / "CT.mha")))
    with api._registered_live_model(model) as token:
        checkpoint = api._live_checkpoint(model, tmp_path)
        with api.PredictionSession([checkpoint], _session_tree(token), predictions_dir=tmp_path / "Session") as session:
            for _ in range(2):
                session.run({"O0000": {"CT": image}})
    assert seeds and set(seeds) == {drawn_seed(0, "O0000")}


def test_a_forward_of_the_app_s_own_runs_one_case_whatever_the_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model naming its sub-networks (``Model.graphs``) runs its forward on one case at a time, as KonfAI Edge runs
    it: a batch holding patches of two cases is cut between them, and each forward draws its own case's seed."""
    from konfai.utils.dataset.attribute import image_to_data
    from konfai.utils.runtime import case_seed, drawn_seed

    monkeypatch.chdir(tmp_path)
    seeds: list[tuple[int, int]] = []

    class Seeded(torch.nn.Conv2d):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seeds.append((case_seed(), x.shape[0]))
            return super().forward(x)

    model = torch.nn.Sequential(Seeded(1, 2, 3, padding=1))
    _write_case(tmp_path / "Raw" / "CT.mha", np.random.default_rng(0).normal(size=(2, 8, 8)).astype(np.float32))
    image = image_to_data(sitk.ReadImage(str(tmp_path / "Raw" / "CT.mha")))
    with api._registered_live_model(model) as token:
        tree = _session_tree(token)
        tree["Predictor"]["Model"]["graphs"] = ["Model:0"]
        tree["Predictor"]["Dataset"]["batch_size"] = 3  # two patches a case: [A, A, B] then [B]
        checkpoint = api._live_checkpoint(model, tmp_path)
        with api.PredictionSession([checkpoint], tree, predictions_dir=tmp_path / "Session") as session:
            session.run({"A": {"CT": image}, "B": {"CT": image}})
    a, b = drawn_seed(0, "A"), drawn_seed(0, "B")
    assert seeds == [(a, 2), (b, 1), (b, 1)]


def test_a_prediction_session_runs_case_after_case_in_memory_as_predict_writes_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session builds and loads its model once and predicts one set of cases after another, handed and taken in
    memory: each run gives what the file-based prediction writes, a set of another size included, and a case name
    handed again with another image (other values, shape and geometry) gives that image's prediction. Each run is a
    revision of the session's store, which holds every case's last outputs, those the run returns; the run before comes
    back without a run, and a revert reverts too. Nothing is written, and closing the session releases its model and
    its stores."""
    import gc
    import weakref

    from konfai.predictor.ensemble import ModelComposite
    from konfai.utils.dataset import memory_file
    from konfai.utils.dataset.attribute import image_to_data
    from konfai.utils.dataset.memory_file import _STORES

    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3, padding=1))
    rng = np.random.default_rng(5)
    cases = ("P000", "P001", "P002", "P003")
    for case, depth in zip(cases, (4, 4, 4, 3), strict=True):
        _write_case(tmp_path / "Raw" / case / "CT.mha", rng.normal(0.0, 1.0, (depth, 8, 8)).astype(np.float32))
    moved = sitk.ReadImage(str(tmp_path / "Raw" / "P003" / "CT.mha"))
    moved.SetSpacing((0.5, 0.75, 2.0))
    moved.SetOrigin((10.0, -4.0, 3.0))
    sitk.WriteImage(moved, str(tmp_path / "Raw" / "P003" / "CT.mha"))
    # A stage that keeps what it measured of a case by the case's name: a name handed again must be measured again.
    transforms = {"CT": [Standardize(nonzero=True, inverse=False)]}
    workspace = api.predict_model(
        model,
        "./Raw:mha",
        inputs="CT",
        patch=[1, 8, 8],
        output="./Pred:mha",
        name="FILES",
        transforms=transforms,
        predictions_dir=tmp_path / "Predictions",
        quiet=True,
    )
    written = {case: sitk.ReadImage(str(workspace / "Pred" / case / "PRED.mha")) for case in cases}
    monkeypatch.setenv("KONFAI_INLINE_SINGLE_RANK", "0")  # a session keeps its rank here, where its stores are
    loads = []
    load = ModelComposite.load
    monkeypatch.setattr(
        ModelComposite, "load", lambda self, *args, **kwargs: (loads.append(1), load(self, *args, **kwargs))[1]
    )
    stores = len(_STORES)

    def held(case: str) -> dict:
        return {"CT": image_to_data(sitk.ReadImage(str(tmp_path / "Raw" / case / "CT.mha")))}

    with api._registered_live_model(model) as token:
        checkpoint = api._live_checkpoint(model, tmp_path)
        tree = _session_tree(token, transforms)
        with api.PredictionSession([checkpoint], tree, predictions_dir=tmp_path / "Session") as session:

            def holds(cases: dict[str, str]) -> None:  # the store: each case's output of the image it last held
                entries = memory_file.held(session.store.store)
                assert sorted(entries) == sorted(f"PRED/{name}" for name in cases)
                for name, case in cases.items():
                    np.testing.assert_allclose(
                        np.moveaxis(entries[f"PRED/{name}"][0], 0, -1),
                        sitk.GetArrayFromImage(written[case]),
                        rtol=0,
                        atol=1e-6,
                        err_msg=name,
                    )

            revisions: list[dict[str, str]] = [{}]
            # P003 handed as P000: another image under a name the session has seen
            for chosen in ({"P000": "P000", "P001": "P001"}, {"P002": "P002"}, {"P000": "P003"}):
                outputs = session.run({name: held(case) for name, case in chosen.items()})
                assert sorted(outputs) == sorted(chosen)
                for name, case in chosen.items():
                    values, attributes = outputs[name]["PRED"]
                    expected = written[case]
                    np.testing.assert_allclose(
                        np.moveaxis(values, 0, -1), sitk.GetArrayFromImage(expected), rtol=0, atol=1e-6, err_msg=case
                    )
                    np.testing.assert_allclose(attributes.get_np_array("Spacing"), expected.GetSpacing())
                    np.testing.assert_allclose(attributes.get_np_array("Origin"), expected.GetOrigin())
                    assert values is session.store.read("PRED", name)[0] and not values.flags.writeable
                revisions.append({**revisions[-1], **chosen})
                assert session.store.revision == len(revisions) - 1
                holds(revisions[-1])
            session.store.revert(2)
            holds(revisions[2])
            session.store.revert(3)
            holds(revisions[3])
            session.run({"P001": held("P003")})  # on the revert
            holds({**revisions[3], "P001": "P003"})
            composite = weakref.ref(session._workflow.model_composite)
    gc.collect()
    assert loads == [1], "the model is loaded once, and its composite kept by the session"
    assert composite() is None and len(_STORES) == stores and not api._ACTIVE.locked()
    assert not (tmp_path / "Unused").exists() and not any((tmp_path / "Session").rglob("*.mha"))


def test_a_run_that_fails_mid_case_writes_nothing_and_the_next_run_is_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose forward fails on a case's last slice, the slices before it accumulated, raises its error and leaves
    the store at the revision it started from; the session keeps its model, and the next run gives exactly what the
    first gave for the same cases."""
    from konfai.predictor.ensemble import ModelComposite
    from konfai.utils.dataset.memory_file import held

    class Refuses(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 2, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if torch.isnan(x).any():
                raise ValueError("a NaN reached the model")
            return self.conv(x)

    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    model = Refuses()
    rng = np.random.default_rng(11)
    cases = {name: {"CT": (rng.normal(0.0, 1.0, (1, 4, 8, 8)).astype(np.float32), None)} for name in ("P000", "P001")}
    poisoned = cases["P000"]["CT"][0] + 1.0  # slices of other values, then the one the model refuses
    poisoned[0, 3] = np.nan
    loads = []
    load = ModelComposite.load
    monkeypatch.setattr(
        ModelComposite, "load", lambda self, *args, **kwargs: (loads.append(1), load(self, *args, **kwargs))[1]
    )
    with api._registered_live_model(model) as token:
        checkpoint = api._live_checkpoint(model, tmp_path)
        with api.PredictionSession([checkpoint], _session_tree(token), predictions_dir=tmp_path / "Session") as session:
            first = session.run(cases)
            before = held(session.store.store)
            with pytest.raises(Exception, match="NaN"):
                session.run({**cases, "P000": {"CT": (poisoned, None)}})
            after = held(session.store.store)
            assert session.store.revision == 1 and sorted(after) == sorted(before)
            assert all(after[entry][0] is before[entry][0] for entry in before)
            again = session.run(cases)
            for name in cases:
                np.testing.assert_array_equal(again[name]["PRED"][0], first[name]["PRED"][0], err_msg=name)
            assert session.store.revision == 2
    assert loads == [1], "the model is loaded once, the failed run's included"


def test_a_prediction_session_runs_one_prediction_at_a_time_in_this_process_and_again_after_a_failed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session runs in this process (one GPU or one CPU rank), one run at a time; while it is open no other workflow
    runs here; a run that fails (here before its workflow is built) fails alone, and the lock is the process's again
    once the session is closed."""
    from konfai.utils.runtime import run_distributed_app

    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError, match="in this process"):
        api.PredictionSession(None, None, gpu=[0, 1])

    @run_distributed_app
    def other() -> None:
        raise AssertionError("ran under an open session")

    model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3, padding=1))
    with api._registered_live_model(model) as token:
        checkpoint = api._live_checkpoint(model, tmp_path)
        with api.PredictionSession([checkpoint], _session_tree(token), predictions_dir=tmp_path / "Session") as session:
            with pytest.raises(ConfigError, match="session is open"):
                other()
            session._running.acquire()  # a run in progress, as another thread's
            try:  # released whatever run() does: a session closed on a held lock would wait for it forever
                with pytest.raises(ConfigError, match="already running"):
                    session.run({})
            finally:
                session._running.release()
            with pytest.raises(ConfigError, match="open already"):  # entered again: refused, the session goes on
                session.__enter__()
            assert session._scope is not None
            with pytest.raises(KonfAIError):
                session.run({"P000": {"MR": (np.zeros((1, 4, 8, 8), np.float32), None)}})  # no CT: the run fails
            assert session.store.revision == 0
            outputs = session.run({"P000": {"CT": (np.zeros((1, 4, 8, 8), np.float32), None)}})
            assert outputs["P000"]["PRED"][0].shape == (2, 4, 8, 8) and session.store.revision == 1
            assert api._ACTIVE.locked(), "the lock stays with the session until it is closed"
        assert not api._ACTIVE.locked()
    # close waits for a run in progress before it lets the lock go
    with api._registered_live_model(model) as token:
        session = api.PredictionSession([checkpoint], _session_tree(token), predictions_dir=tmp_path / "Session")
        session.__enter__()
        session._running.acquire()
        threading.Timer(0.3, session._running.release).start()
        session.close()
        assert session._scope is None and not session._running.locked() and not api._ACTIVE.locked()
