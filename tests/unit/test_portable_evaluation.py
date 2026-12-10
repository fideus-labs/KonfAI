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

"""The EVALUATION half of the portable contract: what an ``Evaluation.yml`` compiles to, and what is refused."""

from pathlib import Path

import pytest
from konfai.utils.errors import ConfigError, EvaluatorError


def _evaluation(
    tmp_path: Path,
    metrics: str,
    groups: str = "",
    validation: str = "None",
    shape: tuple[int, ...] = (8, 9, 10),
    chain: str = "              Statistics: {}\n              TensorCast: {dtype: float32}\n",
) -> Path:
    """An Evaluation.yml over two small MetaImage cases of ``shape``, each ``Volume_0``, ``Reference_0``, ``Mask_0``
    and ``Unread_0``, the output prepared by ``chain``."""
    import numpy as np

    sitk = pytest.importorskip("SimpleITK")

    count = int(np.prod(shape))
    for case in ("P000", "P001"):
        (tmp_path / "Dataset" / case).mkdir(parents=True)
        for name, array in [
            ("Volume_0", np.arange(count, dtype=np.float32).reshape(shape) % 7),
            ("Reference_0", np.arange(count, dtype=np.float32).reshape(shape) % 5),
            ("Mask_0", np.ones(shape, np.uint8)),
            ("Unread_0", np.zeros(shape, np.uint8)),
        ]:
            sitk.WriteImage(sitk.GetImageFromArray(array), str(tmp_path / "Dataset" / case / f"{name}.mha"))
    config = tmp_path / "Evaluation.yml"
    config.write_text(
        "Evaluator:\n  train_name: T\n  metrics:\n    Output:\n      targets_criterions:\n"
        f"        Reference;Mask:\n          criterions_loader:\n{metrics}"
        "  Dataset:\n    groups_src:\n"
        "      Volume_0:\n        groups_dest:\n          Output:\n            transforms:\n"
        f"{chain}"
        "      Reference_0:\n        groups_dest:\n          Reference:\n            transforms: None\n"
        "      Mask_0:\n        groups_dest:\n          Mask:\n            transforms: None\n"
        f"{groups}"
        f"    dataset_filenames: ['{tmp_path / 'Dataset'}:mha']\n    validation: {validation}\n"
    )
    return config


def _nested(group: str, manifest: dict) -> dict:
    """What konfai-apps' exporter makes of a nested app: its graph and manifest, the weights it reads, pinned, and the
    defaults of its stage."""
    return {"id": group, "manifest": manifest, "checkpoint": f"r@c:{group}.safetensors", "defaults": {}}


def _compile(tmp_path: Path, metrics: str, **more: str) -> dict:
    from konfai.portable_evaluation import compile_evaluation

    config = _evaluation(tmp_path, metrics, **more)
    return compile_evaluation(config, tmp_path / "Evaluations", tmp_path / "program" / "evaluation.json")


def test_an_evaluation_compiles_its_groups_criteria_and_maps_under_konfais_keys(tmp_path: Path) -> None:
    from konfai.portable_schema import program_schema

    program = _compile(
        tmp_path,
        "            DiceSaveMap: {labels: None, dataset: './Evaluations/T/Output:mha', group: Seg_map}\n"
        "            Dice: {labels: [1, 2]}\n"
        "            MAE: {reduction: sum}\n"
        "            PSNR: {dynamic_range: 1000}\n"
        "            SSIM: {dynamic_range: None}\n",
        groups="      Unread_0:\n        groups_dest:\n          Unread:\n            transforms: None\n",
    )
    # Only the groups a criterion reads, each with its chain: Statistics where it records, then the cast.
    assert [(g["group_src"], g["group_dest"]) for g in program["groups"]] == [
        ("Volume_0", "Output"),
        ("Reference_0", "Reference"),
        ("Mask_0", "Mask"),
    ]
    assert program["groups"][0]["steps"] == [{"op": "statistics"}, {"op": "cast", "dtype": "float32"}]
    (metric,) = program["metrics"]
    assert (metric["output"], metric["targets"]) == ("Output", ["Reference", "Mask"])
    # A repeated class records under `Name#2`, as konfai's `criterion_keys` names it.
    assert [c["key"] for c in metric["criteria"]] == [
        "Output:Reference;Mask:Dice",
        "Output:Reference;Mask:Dice#2",
        "Output:Reference;Mask:MAE",
        "Output:Reference;Mask:PSNR",
        "Output:Reference;Mask:SSIM",
    ]
    dice, labelled, mae, psnr, ssim = metric["criteria"]
    assert dice["map"]["root"] == "Evaluations/T/Output" and dice["map"]["group"] == "Seg_map"
    assert (dice["maximize"], labelled["labels"], "map" in labelled) == (True, [1, 2], False)
    assert (mae["reduction"], mae["maximize"]) == ("sum", False)
    assert (psnr["dynamic_range"], ssim["dynamic_range"]) == (1000.0, 4095.0)
    assert (program["evaluations"], program["cases"]) == (str(tmp_path / "Evaluations" / "T"), ["P000", "P001"])
    import jsonschema

    jsonschema.validate(program, program_schema())


def test_a_registration_s_segmentation_evaluation_compiles(tmp_path: Path) -> None:
    # A registration's moving segmentation, pulled onto the fixed one through the transform it is scored by: the
    # reference and the transform are looked up in the evaluation's own datasets, as the run reads them, and the
    # overlap and surface criteria keep their labels and tolerance.
    import jsonschema
    from konfai.portable_evaluation import compile_evaluation
    from konfai.portable_schema import program_schema

    sitk = pytest.importorskip("SimpleITK")
    config = _evaluation(
        tmp_path,
        "            Jaccard: {}\n            VolumeDifference: {labels: [1, 2]}\n            HD95: {}\n"
        "            ASSD: {}\n            SurfaceDice: {tolerance: 2.0}\n",
        chain="              Resample:\n                reference: '{case}'\n                reference_group: Reference_0\n"
        "                transforms: {Transform_0: false}\n                interpolation: nearest\n",
    )
    for case in ("P000", "P001"):
        sitk.WriteTransform(sitk.Euler3DTransform(), str(tmp_path / "Dataset" / case / "Transform_0.itk.txt"))
    program = compile_evaluation(config, tmp_path / "Evaluations", tmp_path / "program" / "evaluation.json")
    dataset = {"root": str(tmp_path / "Dataset"), "format": "mha"}
    (resample,) = program["groups"][0]["steps"]
    assert resample["reference"] == {"entry": "{case}", "datasets": [{**dataset, "group": "Reference_0"}]}
    assert resample["transforms"] == {"groups": [{"group": "Transform_0", "invert": False}], "datasets": [dataset]}
    assert resample["interpolation"] == "nearest"
    criteria = [{k: v for k, v in c.items() if k != "key"} for c in program["metrics"][0]["criteria"]]
    assert criteria == [
        {"maximize": True, "metric": "jaccard", "labels": None},
        {"maximize": False, "metric": "volume_difference", "labels": [1, 2]},
        {"maximize": False, "metric": "hd95", "labels": None},
        {"maximize": False, "metric": "assd", "labels": None},
        {"maximize": True, "metric": "surface_dice", "labels": None, "tolerance": 2.0},
    ]
    jsonschema.validate(program, program_schema())


def test_a_registration_s_image_evaluation_compiles(tmp_path: Path) -> None:
    # The moving image against the fixed one (NMI, NCC, LNCC), and the share of the fixed grid the registration sends
    # outside the moving image: an image filled with 0, resampled with 1 outside it.
    import jsonschema
    from konfai.portable_schema import program_schema

    program = _compile(
        tmp_path,
        "            NMI: {bins: 32, target_range: [0, 4]}\n            NCC: {}\n            LNCC: {kernel: 5}\n",
        chain="              Fill: {value: 0}\n              TensorCast: {dtype: float32}\n",
    )
    assert program["groups"][0]["steps"] == [{"op": "fill", "fill": 0.0}, {"op": "cast", "dtype": "float32"}]
    criteria = [{k: v for k, v in c.items() if k not in ("key", "maximize")} for c in program["metrics"][0]["criteria"]]
    assert criteria == [
        {"metric": "nmi", "bins": 32, "target_range": [0.0, 4.0]},
        {"metric": "ncc"},
        {"metric": "lncc", "kernel": 5},
    ]
    jsonschema.validate(program, program_schema())


def _field_evaluation(tmp_path: Path, target: str, criteria: str) -> Path:
    """An Evaluation.yml scoring ``criteria`` on each case's transform sampled on the fixed image's grid, against
    ``target``: TransformToField samples it there, the transform and that grid looked up in the evaluation's datasets
    as a Resample looks them up."""
    import numpy as np

    sitk = pytest.importorskip("SimpleITK")
    for case in ("P000", "P001"):
        (tmp_path / "Dataset" / case).mkdir(parents=True)
        sitk.WriteTransform(sitk.Euler3DTransform(), str(tmp_path / "Dataset" / case / "Volume_0.itk.txt"))
        sitk.WriteImage(
            sitk.GetImageFromArray(np.zeros((6, 7, 8), np.float32)),
            str(tmp_path / "Dataset" / case / "Reference_0.mha"),
        )
    config = tmp_path / "Evaluation.yml"
    config.write_text(
        f"Evaluator:\n  train_name: T\n  metrics:\n    Transform:\n      targets_criterions:\n        {target}:\n"
        f"          criterions_loader:\n{criteria}"
        "  Dataset:\n    groups_src:\n      Volume_0:\n        groups_dest:\n          Transform:\n            transforms:\n"
        "              TransformToField: {group: Volume_0, reference_group: Reference_0}\n"
        + ("" if target == "None" else f"      {target}:\n        groups_dest:\n          {target}: {{}}\n")
        + f"    dataset_filenames: ['{tmp_path / 'Dataset'}:mha']\n    validation: None\n"
    )
    return config


def test_a_class_of_the_app_s_past_a_sampled_transform_is_probed_on_the_field(tmp_path: Path, monkeypatch) -> None:
    # A transform stored as text reads as its parameters; TransformToField hands on three channels on the fixed grid.
    from konfai.portable_evaluation import compile_evaluation

    (tmp_path / "OnField.py").write_text(
        "from konfai.data.transform import LocalityKind, Transform\n\n"
        "class Check(Transform):\n"
        "    locality = LocalityKind.WHOLE_VOLUME\n\n"
        "    def __call__(self, name, tensor, cache_attribute):\n"
        "        if tensor.dim() != 4 or tensor.shape[0] != 3:\n"
        "            raise ValueError(f'a 3D field, not {list(tensor.shape)}')\n"
        "        return tensor\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    config = _field_evaluation(tmp_path, "None", "            JacobianFolding: {}\n")
    sampled = "TransformToField: {group: Volume_0, reference_group: Reference_0}\n"
    config.write_text(config.read_text().replace(sampled, f"{sampled}              OnField:Check: {{}}\n"))
    extension = tmp_path / "own.wasm"
    extension.write_bytes(b"\0asm")
    program = compile_evaluation(
        config, tmp_path / "Evaluations", tmp_path / "program" / "evaluation.json", extension=extension
    )
    assert [step["op"] for step in program["groups"][0]["steps"]] == ["transform_to_field", "extension"]


def test_a_field_read_with_no_reference_group_compiles_with_no_reference(tmp_path: Path) -> None:
    # konfai's TransformToField hands a stored field on as it is and refuses a transform with no grid when it runs:
    # with no reference_group the program names none, whatever groups the datasets hold.
    import jsonschema
    import numpy as np
    from konfai.portable_evaluation import compile_evaluation
    from konfai.portable_schema import program_schema

    sitk = pytest.importorskip("SimpleITK")
    config = _field_evaluation(tmp_path, "None", "            JacobianFolding: {}\n")
    config.write_text(config.read_text().replace("reference_group: Reference_0", "reference_group: None"))
    for case in ("P000", "P001"):  # a field stored as an image, beside the fixed image
        (tmp_path / "Dataset" / case / "Volume_0.itk.txt").unlink()
        field = sitk.GetImageFromArray(np.zeros((6, 7, 8, 3), np.float32), isVector=True)
        sitk.WriteImage(field, str(tmp_path / "Dataset" / case / "Volume_0.mha"))
    program = compile_evaluation(config, tmp_path / "Evaluations", tmp_path / "program" / "evaluation.json")
    step = program["groups"][0]["steps"][0]
    assert step["op"] == "transform_to_field" and "reference" not in step
    jsonschema.validate(program, program_schema())


def test_a_class_of_the_app_s_past_a_stored_2d_field_is_probed_at_the_field_s_rank(tmp_path: Path, monkeypatch) -> None:
    # A stored field passes TransformToField as it is: a 2D one keeps its rank, whatever the reference would be.
    import numpy as np
    from konfai.portable_evaluation import compile_evaluation

    sitk = pytest.importorskip("SimpleITK")
    (tmp_path / "OnPlane.py").write_text(
        "from konfai.data.transform import LocalityKind, Transform\n\n"
        "class Check(Transform):\n"
        "    locality = LocalityKind.WHOLE_VOLUME\n\n"
        "    def __call__(self, name, tensor, cache_attribute):\n"
        "        if tensor.dim() != 3 or tensor.shape[0] != 2:\n"
        "            raise ValueError(f'a 2D field, not {list(tensor.shape)}')\n"
        "        return tensor\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    config = _field_evaluation(tmp_path, "None", "            Displacement: {statistic: p95}\n")
    sampled = "TransformToField: {group: Volume_0, reference_group: Reference_0}\n"
    config.write_text(config.read_text().replace(sampled, f"{sampled}              OnPlane:Check: {{}}\n"))
    for case in ("P000", "P001"):
        (tmp_path / "Dataset" / case / "Volume_0.itk.txt").unlink()
        (tmp_path / "Dataset" / case / "Reference_0.mha").unlink()
        field = sitk.GetImageFromArray(np.zeros((7, 8, 2), np.float32), isVector=True)
        sitk.WriteImage(field, str(tmp_path / "Dataset" / case / "Volume_0.mha"))
    extension = tmp_path / "own.wasm"
    extension.write_bytes(b"\0asm")
    program = compile_evaluation(
        config, tmp_path / "Evaluations", tmp_path / "program" / "evaluation.json", extension=extension
    )
    assert [step["op"] for step in program["groups"][0]["steps"]] == ["transform_to_field", "extension"]


def test_a_registration_s_reference_free_evaluation_compiles(tmp_path: Path) -> None:
    # How plausible a transform is, read alone.
    import jsonschema
    from konfai.portable_evaluation import compile_evaluation
    from konfai.portable_schema import program_schema

    config = _field_evaluation(
        tmp_path,
        "None",
        "            JacobianFolding: {}\n            JacobianMin: {}\n            JacobianLogStd: {}\n"
        "            BendingEnergy: {}\n            Displacement: {statistic: p95}\n",
    )
    program = compile_evaluation(config, tmp_path / "Evaluations", tmp_path / "program" / "evaluation.json")
    dataset = {"root": str(tmp_path / "Dataset"), "format": "mha"}
    assert program["groups"][0]["steps"] == [
        {
            "op": "transform_to_field",
            "transforms": {"groups": [{"group": "Volume_0", "invert": False}], "datasets": [dataset]},
            "reference": {"entry": "{case}", "datasets": [{**dataset, "group": "Reference_0"}]},
        }
    ]
    criteria = [{k: v for k, v in c.items() if k not in ("key", "maximize")} for c in program["metrics"][0]["criteria"]]
    assert criteria == [
        {"metric": "jacobian_folding"},
        {"metric": "jacobian_min"},
        {"metric": "jacobian_log_std"},
        {"metric": "bending_energy"},
        {"metric": "displacement", "statistic": "p95"},
    ]
    assert program["metrics"][0]["criteria"][-1]["key"] == "Transform:None:DisplacementP95"
    jsonschema.validate(program, program_schema())


@pytest.mark.parametrize(
    ("target", "criterion", "refusal"),
    [
        ("None", "JacobianLogStd: {offset: 3, margin: 2}", "offset 3.0 and margin 2"),
        ("Reference_0", "JacobianFolding: {}", "within the mask 'Reference_0'"),
    ],
)
def test_a_jacobian_statistic_the_runtime_counts_otherwise_is_refused(
    tmp_path: Path, target: str, criterion: str, refusal: str
) -> None:
    # The portable runtime takes the log of the determinant itself, over the whole field: Learn2Reg's offset and
    # margin, or a mask, would score another value than konfai's.
    from konfai.portable_evaluation import compile_evaluation
    from konfai.utils.errors import EvaluatorError

    config = _field_evaluation(tmp_path, target, f"            {criterion}\n")
    with pytest.raises(EvaluatorError, match=refusal):
        compile_evaluation(config, tmp_path / "Evaluations", tmp_path / "program" / "evaluation.json")


def test_a_registration_s_inverse_consistency_compiles(tmp_path: Path) -> None:
    # Each fixed voxel sent through the forward map, then the backward one: its world coordinates resampled through both
    # stored transforms, against where it started.
    import jsonschema
    import numpy as np
    from konfai.portable_evaluation import compile_evaluation
    from konfai.portable_schema import program_schema

    sitk = pytest.importorskip("SimpleITK")
    for case in ("P000", "P001"):
        (tmp_path / "Dataset" / case).mkdir(parents=True)
        for group in ("Volume_0", "Reference_0"):
            sitk.WriteTransform(sitk.Euler3DTransform(), str(tmp_path / "Dataset" / case / f"{group}.itk.txt"))
        sitk.WriteImage(
            sitk.GetImageFromArray(np.zeros((6, 7, 8), np.float32)),
            str(tmp_path / "Dataset" / case / "Reference_1.mha"),
        )
    config = tmp_path / "Evaluation.yml"
    config.write_text(
        "Evaluator:\n  train_name: T\n  metrics:\n    RoundTrip:\n      targets_criterions:\n        Start:\n"
        "          criterions_loader:\n            PointDistance: {statistic: p95, name: InverseConsistencyP95}\n"
        "  Dataset:\n    groups_src:\n      Reference_1:\n        groups_dest:\n          Start:\n            transforms:\n"
        "              WorldCoordinates: {}\n          RoundTrip:\n            transforms:\n"
        "              WorldCoordinates: {}\n              Resample:\n                reference: '{case}'\n"
        "                reference_group: Reference_1\n                transforms: {Reference_0: false, Volume_0: false}\n"
        "                interpolation: linear\n                fill: .nan\n"
        f"    dataset_filenames: ['{tmp_path / 'Dataset'}:mha']\n    validation: None\n"
    )
    program = compile_evaluation(config, tmp_path / "Evaluations", tmp_path / "program" / "evaluation.json")
    start, round_trip = program["groups"]
    assert start["steps"] == [{"op": "world_coordinates"}]
    world, resample = round_trip["steps"]
    assert world == {"op": "world_coordinates"} and resample["fill"] == "nan"  # JSON has no NaN
    assert [g["group"] for g in resample["transforms"]["groups"]] == ["Reference_0", "Volume_0"]
    (criterion,) = program["metrics"][0]["criteria"]
    assert (criterion["key"], criterion["metric"], criterion["statistic"]) == (
        "RoundTrip:Start:InverseConsistencyP95",
        "point_distance",
        "p95",
    )
    jsonschema.validate(program, program_schema())


def test_an_ensemble_s_registration_uncertainty_compiles(tmp_path: Path) -> None:
    # An ensemble's stack of fields: its spread, its quantile, and landmarks pushed through every member.
    import jsonschema
    from konfai.portable_evaluation import compile_uncertainty
    from konfai.portable_schema import program_schema

    sitk = pytest.importorskip("SimpleITK")
    fcsv = "# Markups fiducial file version = 4.11\n# CoordinateSystem = LPS\n# columns = id,x,y,z\n"
    case = tmp_path / "Dataset" / "P000"
    case.mkdir(parents=True)
    np = pytest.importorskip("numpy")
    stack = sitk.GetImageFromArray(np.zeros((4, 5, 6, 6), np.float32), isVector=True)
    stack.SetMetaData("konfai_members", "2")
    sitk.WriteImage(stack, str(case / "Volume_0.mha"))
    for group in ("Reference_0", "Reference_1"):
        (case / f"{group}.fcsv").write_text(fcsv + "1,1.5,2.5,3.5\n2,4.0,5.0,6.0\n3,1.0,1.0,1.0\n")
    config = tmp_path / "Uncertainty.yml"
    config.write_text(
        "Evaluator:\n  train_name: T\n  metrics:\n    Uncertainty:\n      targets_criterions:\n        None:\n"
        "          criterions_loader:\n            Quantile: {q: 0.95, name: P95}\n"
        "    MemberFid:\n      targets_criterions:\n        None:\n          criterions_loader:\n"
        "            PointSpread: {}\n        MovingFid:\n          criterions_loader:\n            SpreadCalibration: {}\n"
        "  Dataset:\n    groups_src:\n      Volume_0:\n        groups_dest:\n          Uncertainty:\n"
        "            transforms:\n              StandardDeviation: {}\n              Magnitude: {}\n"
        "      Reference_0:\n        groups_dest:\n          MemberFid:\n            transforms:\n"
        "              TransformPoints: {transforms: {Volume_0: false}}\n      Reference_1:\n        groups_dest:\n"
        "          MovingFid:\n            transforms: None\n"
        f"    dataset_filenames: ['{tmp_path / 'Dataset'}:mha']\n    validation: None\n"
    )
    program = compile_uncertainty(config, tmp_path / "Uncertainties", tmp_path / "program" / "uncertainty.json")
    assert program["groups"][0]["steps"] == [{"op": "standard_deviation"}, {"op": "magnitude"}]
    criteria = [
        {k: v for k, v in c.items() if k not in ("key", "maximize")} for m in program["metrics"] for c in m["criteria"]
    ]
    assert criteria == [{"metric": "quantile", "q": 0.95}, {"metric": "point_spread"}, {"metric": "spread_calibration"}]
    jsonschema.validate(program, program_schema())


def test_a_registration_s_landmark_evaluation_compiles(tmp_path: Path) -> None:
    # The fixed landmarks pushed through the registration, against the moving ones (the TRE).
    import jsonschema
    from konfai.portable_evaluation import compile_evaluation
    from konfai.portable_schema import program_schema

    sitk = pytest.importorskip("SimpleITK")
    fcsv = "# Markups fiducial file version = 4.11\n# CoordinateSystem = LPS\n# columns = id,x,y,z\n"
    for case in ("P000", "P001"):
        (tmp_path / "Dataset" / case).mkdir(parents=True)
        sitk.WriteTransform(sitk.Euler3DTransform(), str(tmp_path / "Dataset" / case / "Volume_0.itk.txt"))
        for group in ("Reference_0", "Reference_1"):
            (tmp_path / "Dataset" / case / f"{group}.fcsv").write_text(fcsv + "1,1.5,2.5,3.5\n2,4.0,5.0,6.0\n")
    config = tmp_path / "Evaluation.yml"
    config.write_text(
        "Evaluator:\n  train_name: T\n  metrics:\n    FixedFid:\n      targets_criterions:\n        MovingFid:\n"
        "          criterions_loader:\n            TRE: {}\n            TRE#2: {percentile: 95}\n"
        "  Dataset:\n    groups_src:\n      Reference_0:\n        groups_dest:\n          FixedFid:\n            transforms:\n"
        "              TransformPoints: {transforms: {Volume_0: false}}\n      Reference_1:\n        groups_dest:\n"
        "          MovingFid:\n            transforms: None\n"
        f"    dataset_filenames: ['{tmp_path / 'Dataset'}:mha']\n    validation: None\n"
    )
    program = compile_evaluation(config, tmp_path / "Evaluations", tmp_path / "program" / "evaluation.json")
    dataset = {"root": str(tmp_path / "Dataset"), "format": "mha"}
    stored = {"groups": [{"group": "Volume_0", "invert": False}], "datasets": [dataset]}
    assert program["groups"][0]["steps"] == [{"op": "transform_points", "transforms": stored}]
    criteria = [{k: v for k, v in c.items() if k not in ("key", "maximize")} for c in program["metrics"][0]["criteria"]]
    assert criteria == [{"metric": "tre"}, {"metric": "tre", "percentile": 95.0}]
    jsonschema.validate(program, program_schema())


def test_a_class_of_the_app_s_is_probed_on_what_its_chain_hands_it_of_the_case(tmp_path: Path, monkeypatch) -> None:
    # A OneHot hands the class two channels, of a case of two axes: it is probed on them, not on one channel of three.
    from konfai.portable_evaluation import compile_evaluation

    (tmp_path / "PairOfPlanes.py").write_text(
        "from konfai.data.transform import LocalityKind, Transform\n\n"
        "class Background(Transform):\n"
        "    locality = LocalityKind.WHOLE_VOLUME\n\n"
        "    def __call__(self, name, tensor, cache_attribute):\n"
        "        if tuple(tensor.shape[:1]) != (2,) or tensor.dim() != 3:\n"
        "            raise ValueError(f'two channels of a plane, not {list(tensor.shape)}')\n"
        "        return tensor[:1]\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    chain = "              OneHot: {num_classes: 2}\n              PairOfPlanes:Background: {}\n"
    config = _evaluation(tmp_path, "            Dice: {labels: [1]}\n", shape=(9, 10), chain=chain)
    extension = tmp_path / "own.wasm"
    extension.write_bytes(b"\0asm")
    program = compile_evaluation(
        config, tmp_path / "Evaluations", tmp_path / "program" / "evaluation.json", extension=extension
    )
    assert [step["op"] for step in program["groups"][0]["steps"]] == ["one_hot", "extension"]


@pytest.mark.parametrize("per_channel", [False, True])
def test_a_class_of_the_app_s_past_a_nested_model_is_probed_on_what_the_model_hands_on(
    tmp_path: Path, monkeypatch, per_channel: bool
) -> None:
    # The nested app's head gives three channels, its own chain an argmax of them: one channel, or one for each of the
    # two the group holds when it runs on each.
    from konfai.portable_evaluation import _group_steps

    (tmp_path / "AfterNested.py").write_text(
        "from konfai.data.transform import LocalityKind, Transform\n\n"
        "class Labels(Transform):\n"
        "    locality = LocalityKind.WHOLE_VOLUME\n\n"
        "    def __init__(self, channels: int = 1) -> None:\n"
        "        super().__init__()\n"
        "        self.channels = channels\n\n"
        "    def __call__(self, name, tensor, cache_attribute):\n"
        "        if tensor.shape[0] != self.channels:\n"
        "            raise ValueError(f'{self.channels} channels, not {list(tensor.shape)}')\n"
        "        return tensor\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    manifest = {"model": "Seg.onnx", "output": {"channels": 3}, "postprocessing": [{"op": "argmax"}]}
    inference = {"repo_id": "a", "model_name": "b", "per_channel": per_channel}
    chain = {"KonfAIInference": inference, "AfterNested:Labels": {"channels": 2 if per_channel else 1}}
    steps = _group_steps(
        "Seg", chain, tmp_path, {}, lambda group, _params, _out: _nested(group, manifest), True, (2, 3, 1)
    )
    assert steps[-1]["op"] == "extension"


@pytest.mark.parametrize(
    ("before", "handed"),
    [
        ({"TensorCast": {"dtype": "int16"}}, "int16"),
        ({"KonfAIInference": {"repo_id": "a", "model_name": "b"}}, "int64"),
    ],
    ids=["past-a-cast", "past-a-nested-model's-argmax"],
)
def test_a_class_of_the_app_s_in_an_evaluation_chain_is_probed_in_the_dtype_it_is_handed(
    tmp_path: Path, monkeypatch, before: dict, handed: str
) -> None:
    # Past a cast to int16, or a nested app whose chain ends on an argmax, konfai hands the class integer labels of
    # that dtype, which the class takes alone.
    from konfai.portable_evaluation import _group_steps

    (tmp_path / "EvaluatedLabels.py").write_text(
        "from konfai.data.transform import LocalityKind, Transform\n\n"
        "class Odd(Transform):\n"
        "    locality = LocalityKind.WHOLE_VOLUME\n\n"
        "    def __init__(self, dtype: str = 'int64') -> None:\n"
        "        super().__init__()\n"
        "        self.dtype = dtype\n\n"
        "    def __call__(self, name, tensor, cache_attribute):\n"
        "        if str(tensor.dtype) != f'torch.{self.dtype}':\n"
        "            raise TypeError(f'{self.dtype}, not {tensor.dtype}')\n"
        "        return tensor & 1\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    manifest = {"model": "Seg.onnx", "output": {"channels": 3}, "postprocessing": [{"op": "argmax"}]}
    steps = _group_steps(
        "Seg",
        {**before, "EvaluatedLabels:Odd": {"dtype": handed}},
        tmp_path,
        {},
        lambda group, _params, _out: _nested(group, manifest),
        True,
        (1, 2, 1),
    )
    assert steps[-1]["op"] == "extension"


def test_a_class_of_the_app_s_run_again_to_count_its_channels_is_run_in_the_dtype_it_is_handed(
    tmp_path: Path, monkeypatch
) -> None:
    # Probing the last class runs the ones before it again: the bitwise one past an Argmax takes int64 labels there too.
    from konfai.portable_evaluation import _group_steps

    (tmp_path / "EvaluatedBits.py").write_text(
        "from konfai.data.transform import LocalityKind, Transform\n\n"
        "class Odd(Transform):\n"
        "    locality = LocalityKind.POINTWISE\n\n"
        "    def __call__(self, name, tensor, cache_attribute):\n"
        "        return tensor & 1\n\n"
        "class Whole(Transform):\n"
        "    locality = LocalityKind.WHOLE_VOLUME\n\n"
        "    def __call__(self, name, tensor, cache_attribute):\n"
        "        return tensor\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    chain = {"Argmax": {}, "EvaluatedBits:Odd": {}, "EvaluatedBits:Whole": {}}
    steps = _group_steps("Seg", chain, tmp_path, {}, None, True, (2, 2, 1))
    assert [step["op"] for step in steps] == ["argmax", "extension", "extension"]


@pytest.mark.parametrize(
    ("fold", "before", "members", "channels"),
    [
        ("StandardDeviation", {}, 3, 2),
        ("Variance", {}, 1, 6),
        ("SegmentationDisagreement", {}, 3, 1),
        ("Variance", {"OneHot": {"num_classes": 3}}, None, 1),
        ("StandardDeviation, Variance", {}, 3, 1),
    ],
    ids=[
        "three-members-of-two",
        "one-member-of-six",
        "a-disagreement",
        "one-member-a-channel-of-a-one-hot",
        "a-spread-of-a-spread",
    ],
)
def test_a_class_of_the_app_s_past_a_fold_of_the_members_is_probed_on_what_the_fold_leaves(
    tmp_path: Path, monkeypatch, fold: str, before: dict, members: int | None, channels: int
) -> None:
    # A stack of members cast to int16: a spread leaves one member's, a disagreement one channel, each in float32.
    # Where no header counts them, each channel the fold is handed is a member, as past a fold of them.
    from konfai.portable_evaluation import _group_steps

    (tmp_path / "AfterMembers.py").write_text(
        "import torch\n"
        "from konfai.data.transform import LocalityKind, Transform\n\n"
        "class Count(Transform):\n"
        "    locality = LocalityKind.WHOLE_VOLUME\n\n"
        "    def __init__(self, channels: int = 1) -> None:\n"
        "        super().__init__()\n"
        "        self.channels = channels\n\n"
        "    def __call__(self, name, tensor, cache_attribute):\n"
        "        if tensor.shape[0] != self.channels or tensor.dtype != torch.float32:\n"
        "            raise ValueError(f'{self.channels} float channels, not {tensor.dtype} {list(tensor.shape)}')\n"
        "        return tensor\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    folds = {name: {} for name in fold.split(", ")}
    chain = {**before, "TensorCast": {"dtype": "int16"}, **folds, "AfterMembers:Count": {"channels": channels}}
    stored = 1 if members is None else 2 * members if members > 1 else 6
    steps = _group_steps("Spread", chain, tmp_path, {}, None, True, (stored, 3, members))
    assert steps[-1]["op"] == "extension"


@pytest.mark.parametrize(("members", "count"), [(2, 2), (None, None)])
def test_the_first_case_s_stacked_members_are_read_off_its_header(
    tmp_path: Path, image_attributes, members, count
) -> None:
    # As konfai counts them: the header's count, else none, one member a channel of what the fold is handed.
    from types import SimpleNamespace

    import numpy as np
    from konfai.portable_evaluation import _first_case
    from konfai.utils.dataset import Dataset

    attribute = image_attributes([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    if members is not None:
        attribute["konfai_members"] = members
    dataset = Dataset(tmp_path / "Stacks", "mha")
    dataset.write("Stack", "P0", np.zeros((4, 3, 5, 6), np.float32), attribute)
    assert _first_case(SimpleNamespace(case_names=["P0"], datasets={"stacks": dataset}), "Stack") == (4, 3, count)


@pytest.mark.parametrize(
    "manifest",
    [
        {"output": {"channels": 3}, "blended": {"channels": 2, "dtype": "uint8", "params": {}}},
        {
            "output": {"channels": 1},
            "postprocessing": [
                {"op": "cast", "dtype": "uint8"},
                {"op": "extension", "class": "NestedChain:Repeat", "params": {}, "whole": True},
            ],
        },
    ],
    ids=["what-its-fold-leaves", "past-its-own-chain"],
)
def test_a_class_of_the_app_s_past_a_nested_model_is_probed_in_the_dtype_the_model_hands_on(
    tmp_path: Path, monkeypatch, manifest: dict
) -> None:
    # The nested app's Fold leaves two uint8 channels; or its own chain casts its one to uint8, which a class of its
    # own repeats into two, as it does integers only: two uint8 channels either way.
    from konfai.portable_evaluation import _group_steps

    (tmp_path / "NestedChain.py").write_text(
        "from konfai.data.transform import LocalityKind, Transform\n\n"
        "class Repeat(Transform):\n"
        "    locality = LocalityKind.WHOLE_VOLUME\n\n"
        "    def __call__(self, name, tensor, cache_attribute):\n"
        "        return tensor if tensor.is_floating_point() else tensor[:1].repeat(2, 1, 1, 1)\n\n"
        "class Bytes(Transform):\n"
        "    locality = LocalityKind.WHOLE_VOLUME\n\n"
        "    def __call__(self, name, tensor, cache_attribute):\n"
        "        if str(tensor.dtype) != 'torch.uint8' or tensor.shape[0] != 2:\n"
        "            raise ValueError(f'two uint8 channels, not {tensor.dtype} {list(tensor.shape)}')\n"
        "        return tensor\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    nested = {"model": "Seg.onnx", **manifest}
    steps = _group_steps(
        "Seg",
        {"KonfAIInference": {"repo_id": "a", "model_name": "b"}, "NestedChain:Bytes": {}},
        tmp_path,
        {},
        lambda group, _params, _out: _nested(group, nested),
        True,
        (1, 3, 1),
    )
    assert steps[-1]["op"] == "extension"


@pytest.mark.parametrize("handed", [None, "int16"])
def test_a_class_of_the_app_s_past_a_nested_model_undoing_its_cast_is_probed_in_what_the_run_stores(
    tmp_path: Path, monkeypatch, handed: str | None
) -> None:
    # The nested chain casts what it is handed to uint8 and undoes it: what it hands on is what it was handed, the
    # stored dtype, which only the run knows, or the int16 the chain before it casts to. A class taking floats is
    # probed in float32 past the first, and refused past the second.
    from konfai.portable_evaluation import _group_steps

    (tmp_path / "UndoneNested.py").write_text(
        "from konfai.data.transform import LocalityKind, Transform\n\n"
        "class Floats(Transform):\n"
        "    locality = LocalityKind.WHOLE_VOLUME\n\n"
        "    def __call__(self, name, tensor, cache_attribute):\n"
        "        if not tensor.is_floating_point():\n"
        "            raise ValueError(f'floats, not {tensor.dtype}')\n"
        "        return tensor\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    nested = {
        "model": "Seg.onnx",
        "output": {"channels": 1},
        "preprocessing": [{"op": "cast", "dtype": "uint8", "id": "Cast"}],
        "postprocessing": [{"op": "cast", "dtype": "uint8"}, {"op": "inverse", "of": "Cast"}],
    }
    chain = {"KonfAIInference": {"repo_id": "a", "model_name": "b"}, "UndoneNested:Floats": {}}
    if handed:
        chain = {"TensorCast": {"dtype": handed}, **chain}
    build = lambda group, _params, _out: _nested(group, nested)  # noqa: E731
    if handed:
        with pytest.raises((ConfigError, EvaluatorError), match="takes no volume"):
            _group_steps("Seg", chain, tmp_path, {}, build, True, (1, 3, None))
    else:
        assert _group_steps("Seg", chain, tmp_path, {}, build, True, (1, 3, None))[-1]["op"] == "extension"


def test_a_criterion_with_no_portable_form_is_refused_by_name(tmp_path: Path) -> None:
    with pytest.raises(EvaluatorError, match="Criterion 'MSE' has no portable form"):
        _compile(tmp_path, "            MSE: {reduction: mean}\n")


def test_a_criterion_of_the_apps_own_is_measured_by_its_extension(tmp_path: Path, monkeypatch) -> None:
    # Named by classpath: with the app's extension the program names the criterion by it, with the keys konfai binds
    # it with; without it, the criterion has no portable form.
    import jsonschema
    from konfai.portable_evaluation import compile_evaluation
    from konfai.portable_schema import program_schema

    (tmp_path / "OwnCriteria.py").write_text(
        "import torch\n"
        "from konfai.metric.measure import Criterion\n\n\n"
        "class Bias(Criterion):\n"
        "    def __init__(self, scale: float = 1.0) -> None:\n"
        "        super().__init__()\n"
        "        self.scale = scale\n\n"
        "    def forward(self, output: torch.Tensor, *targets: torch.Tensor) -> torch.Tensor:\n"
        "        return self.scale * (output - targets[0]).mean()\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    config = _evaluation(tmp_path, "            OwnCriteria:Bias: {scale: 2.0}\n")
    out = tmp_path / "program" / "evaluation.json"
    with pytest.raises(EvaluatorError, match="Criterion 'Bias' has no portable form"):
        compile_evaluation(config, tmp_path / "Evaluations", out)
    extension = tmp_path / "own.wasm"
    extension.write_bytes(b"\0asm")
    program = compile_evaluation(config, tmp_path / "Evaluations", out, extension=extension)

    assert program["extension"] == "own.wasm" and (out.parent / "own.wasm").is_file()
    (criterion,) = program["metrics"][0]["criteria"]
    assert (criterion["metric"], criterion["class"]) == ("extension", "OwnCriteria:Bias")
    assert criterion["params"]["scale"] == 2.0
    jsonschema.validate(program, program_schema())


def test_an_evaluation_split_into_train_and_validation_is_refused(tmp_path: Path) -> None:
    with pytest.raises(EvaluatorError, match="scores one split"):
        _compile(tmp_path, "            Dice: {labels: None}\n", validation="[P001]")


def test_a_nested_app_needs_the_exporter_that_resolves_it(tmp_path: Path) -> None:
    from konfai.portable_evaluation import _group_steps

    with pytest.raises(ConfigError, match="nested app"):
        _group_steps("Output_seg", {"KonfAIInference": {"repo_id": "a", "model_name": "b"}}, tmp_path, {}, None)
    exported = []

    def exporter(group: str, params: dict, out: Path) -> dict:
        exported.append(group)
        return _nested(group, {"model": f"{group}.onnx"})

    nested: dict = {}
    for group in ("Output_seg", "Reference_seg"):
        steps = _group_steps(
            group, {"KonfAIInference": {"repo_id": "a", "model_name": "b"}}, tmp_path, nested, exporter
        )
        assert steps == [{"model": "evaluation_Output_seg", "manifest": {"model": "evaluation_Output_seg.onnx"}}]
    # One nested app, however many groups run it, is exported once, under a name no prediction graph takes.
    assert exported == ["evaluation_Output_seg"]


def test_a_group_running_two_nested_apps_exports_each_under_its_own_name(tmp_path: Path) -> None:
    from konfai.portable_evaluation import _group_steps

    def exporter(group: str, params: dict, out: Path) -> dict:
        return _nested(group, {"model": params["model_name"]})

    chain = {
        "KonfAIInference": {"repo_id": "a", "model_name": "b"},
        "KonfAIInference#2": {"repo_id": "a", "model_name": "c"},
    }
    steps = _group_steps("Output_seg", chain, tmp_path, {}, exporter)
    # Named after the group, the second app would overwrite the first's graph.
    assert [(step["model"], step["manifest"]["model"]) for step in steps] == [
        ("evaluation_Output_seg", "b"),
        ("evaluation_Output_seg_2", "c"),
    ]


def test_a_crop_after_a_stage_moving_the_values_is_refused_in_an_evaluation_chain(tmp_path: Path) -> None:
    from konfai.portable_evaluation import _group_steps

    # konfai's Crop finds its box in the group as stored, the runtime in the volume it is handed: one box only
    # while nothing before it moved the grid or the values (`compile_chain` refuses the same).
    steps = _group_steps(
        "Output", {"Statistics": {}, "TensorCast": {"dtype": "float32"}, "Crop": {}}, tmp_path, {}, None
    )
    assert [step["op"] for step in steps] == ["statistics", "cast", "crop"]
    with pytest.raises(EvaluatorError, match=r"(?s)'Crop' follows 'Clip'.*konfai EVALUATION"):
        _group_steps("Output", {"Clip": {"min_value": 0.0, "max_value": 400.0}, "Crop": {}}, tmp_path, {}, None)
    exporter = lambda group, _params, _out: _nested(group, {})  # noqa: E731
    with pytest.raises(EvaluatorError, match="'Crop' follows 'KonfAIInference'"):
        _group_steps("Output", {"KonfAIInference": {"repo_id": "a"}, "Crop": {}}, tmp_path, {}, exporter)


@pytest.mark.parametrize(
    ("chain", "groups"),
    [
        ({"PointsOnGrid": {"reference": "CT"}}, "'CT'"),
        ({"DrawPrompts": {"points": "PROMPTS", "previous": "LAST"}}, "'PROMPTS' and 'LAST'"),
        ({"Crop": {"shape": [8, 8, 8], "points": "PROMPTS"}}, "'PROMPTS'"),
        ({"Crop": {"shape": [8, 8, 8], "onto": "LAST"}}, "'LAST'"),
    ],
)
def test_a_prompt_stage_is_refused_by_name_in_an_evaluation_chain(tmp_path: Path, chain: dict, groups: str) -> None:
    from konfai.portable_evaluation import _group_steps

    # The runtime hands an evaluation chain the group it prepares and no other: its plan and its run would refuse a
    # stage reading the prompts, or the group they lie on, once the program is written.
    (stage,) = chain
    refused = f"(?s)Transform '{stage}' of group 'Output' reads {groups} beside the case.*konfai EVALUATION"
    with pytest.raises(EvaluatorError, match=refused):
        _group_steps("Output", chain, tmp_path, {}, None)


def test_sam_perceptual_names_its_graph_after_the_network_it_loads(tmp_path: Path, monkeypatch) -> None:
    import konfai.portable_evaluation as portable_evaluation
    from konfai.metric.measure import impact

    snapshot = "/cache/models--VBoussot--ImpactSynth/snapshots/abc123"
    monkeypatch.setattr(
        impact,
        "_download_model",
        lambda _criterion, repo_id, filename: (f"{snapshot}/{filename}", f"{repo_id}@abc123:{filename}"),
    )
    written: list[Path] = []
    monkeypatch.setattr(portable_evaluation, "export_sam_perceptual", lambda _model, _tile, path: written.append(path))
    step = portable_evaluation._sam_perceptual(impact.SAM_Perceptual(), "Output", tmp_path)
    assert [step["model"]] == [path.stem for path in written] and written[0].suffix == ".onnx"
    # The graph's weights, the metric-tuned checkpoint, at the commit read.
    assert step["checkpoint"] == "VBoussot/ImpactSynth@abc123:SAM2.1_Small.safetensors"
    # The raw extractor's repository publishes its weights as TorchScript only.
    with pytest.raises(EvaluatorError, match="train: true"):
        portable_evaluation._sam_perceptual(impact.SAM_Perceptual(train=True), "Output", tmp_path)


def test_impact_reg_prices_the_encoder_by_its_blocks(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from konfai.portable_evaluation import impact_reg_activations

    class Normalize(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mean", torch.tensor([-370.0]))
            self.register_buffer("std", torch.tensor([436.6]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x - self.mean) / self.std

    class Block(torch.nn.Module):
        def __init__(self, channels: int, stride: int) -> None:
            super().__init__()
            self.Conv_0 = torch.nn.Conv3d(max(channels // 2, 1), channels, 3, stride=stride, padding=1)
            self.Conv_1 = torch.nn.Conv3d(channels, channels, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.Conv_1(self.Conv_0(x))

    class Encoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.normalize, self.down = Normalize(), torch.nn.ModuleList([Block(2, 1), Block(4, 2)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.normalize(x)
            for block in self.down:
                x = block(x)
            return x

    path = tmp_path / "Encoder.pt"
    torch.jit.save(torch.jit.script(Encoder()), str(path))
    # four of the widest layer (2 a pixel), the kept one (4 over 8 pixels), the two inputs
    assert impact_reg_activations(path, [0, 1]) == 4 * 2 + 0.5 + 2


def test_a_remote_map_root_is_refused_as_konfai_refuses_it() -> None:
    # POSIX would read s3://bucket/maps as the local path s3:/bucket/maps.
    from konfai.portable import _portable_root
    from konfai.utils.errors import DatasetManagerError

    with pytest.raises(DatasetManagerError, match="remote root"):
        _portable_root("s3://bucket/maps")


def test_impact_reg_has_a_portable_form_on_a_whole_volume_only(tmp_path: Path) -> None:
    from types import SimpleNamespace

    import torch
    from konfai.portable_evaluation import _impact_reg

    feature = SimpleNamespace(shape=[64, 64, 64], dim=3, in_channels=1, denormalize=False, weights=[0, 1])
    tiled = SimpleNamespace(model=feature, loss=torch.nn.MSELoss(), pca=0)
    with pytest.raises(EvaluatorError, match="IMPACTReg with a distance, a PCA, a tile"):
        _impact_reg(tiled, "Output", tmp_path)


def test_an_uncertainty_compiles_the_member_folds_the_mean_and_a_nested_app_per_channel(tmp_path: Path) -> None:
    # An app's Uncertainty.yml, as konfai-apps runs it on a two-member stack: no target, a fold over the members.
    import numpy as np
    from konfai.portable_evaluation import _group_steps, compile_uncertainty
    from konfai.portable_schema import program_schema

    sitk = pytest.importorskip("SimpleITK")

    (tmp_path / "Dataset" / "P000").mkdir(parents=True)
    stack = sitk.GetImageFromArray(np.zeros((4, 5, 6, 2), np.float32), isVector=True)
    sitk.WriteImage(stack, str(tmp_path / "Dataset" / "P000" / "Volume_0.mha"))
    config = tmp_path / "Uncertainty.yml"
    config.write_text(
        "Evaluator:\n  train_name: T\n  metrics:\n    Uncertainty:\n      targets_criterions:\n"
        "        None:\n          criterions_loader:\n            Mean: {name: Uncertainty}\n"
        "  Dataset:\n    groups_src:\n      Volume_0:\n        groups_dest:\n          Uncertainty:\n"
        "            transforms:\n              Variance: {}\n              Percentage: {baseline: 1822.49}\n"
        f"              Save: {{dataset: '{tmp_path}/Uncertainties/T/Output:mha', group: None}}\n"
        f"    dataset_filenames: ['{tmp_path / 'Dataset'}:mha']\n    validation: None\n"
    )
    program = compile_uncertainty(config, tmp_path / "Uncertainties", tmp_path / "uncertainty.json")
    (group,) = program["groups"]
    assert [step["op"] for step in group["steps"]] == ["variance", "percentage", "save"]
    assert group["steps"][2]["destination"]["group"] == "Uncertainty"
    assert program["metrics"] == [
        {
            "output": "Uncertainty",
            "targets": [],
            "criteria": [{"key": "Uncertainty:None:Uncertainty", "maximize": False, "metric": "mean"}],
        }
    ]
    import jsonschema

    jsonschema.validate(program, program_schema())

    def exporter(group: str, params: dict, out: Path) -> dict:
        return _nested(group, {"model": f"{group}.onnx"})

    steps = _group_steps(
        "Comformity",
        {"KonfAIInference": {"repo_id": "a", "model_name": "b", "per_channel": True}, "SegmentationDisagreement": {}},
        tmp_path,
        {},
        exporter,
    )
    assert steps == [
        {"model": "evaluation_Comformity", "manifest": {"model": "evaluation_Comformity.onnx"}, "per_channel": True},
        {"op": "segmentation_disagreement"},
    ]
