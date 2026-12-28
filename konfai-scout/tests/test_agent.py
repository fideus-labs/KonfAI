# SPDX-License-Identifier: Apache-2.0
"""The loop: coverage, exploration, budget, provider failures, and what the report records of them."""

import json
from pathlib import Path

import numpy as np
import pytest
from konfai_scout import InspectionCase, ScoutConfig, inspect
from konfai_scout.agent import Inspector, parse_second_reading
from konfai_scout.case import CaseError
from konfai_scout.config import Budget
from konfai_scout.planes import box_to_dict
from konfai_scout.prompts import PROMPT_VERSION
from konfai_scout.providers.base import ProviderError, Turn, Usage
from konfai_scout.providers.mock import HeuristicProvider, ScriptedProvider, call, turn
from konfai_scout.synthetic import MAKERS, registration_case, segmentation_case, synthesis_case
from konfai_scout.views import Renderer


@pytest.mark.parametrize("mode", ["active", "fixed"])
@pytest.mark.parametrize("key", ["segmentation", "registration", "synthesis"])
def test_the_heuristic_inspection_leaves_a_complete_report(fixtures, tmp_path, key, mode):
    case, _defects = fixtures[key]
    report = inspect(case, ScoutConfig(provider="mock", mode=mode, max_px=200), tmp_path / mode)
    assert report.error is None and report.conclusion is not None and report.conclusion.by == "model"
    assert (tmp_path / mode / "report.json").exists() and (tmp_path / mode / "report.md").exists()
    assert (tmp_path / mode / "transcript.json").exists() and (tmp_path / mode / "case.json").exists()
    assert report.observations and report.observations[0].views
    assert all((tmp_path / mode / v.path).exists() for v in report.views)
    tools = [c.tool for c in report.tool_calls]
    if mode == "fixed":
        assert "view" not in tools and "montage" not in tools
        assert len([v for v in report.views if v.kind == "slice"]) >= 3  # the central slices in the secondary modes
    else:
        assert "view" in tools
    explored = [c for c in report.tool_calls if c.tool not in ("note", "conclude")]  # notes are outside the budget
    assert report.usage.images_sent >= 3 and report.budget["spent"]["tool_calls"] == len(explored)
    assert report.case["truth_available"] and report.versions["prompt"] == PROMPT_VERSION
    assert report.prompts["system"].startswith("You are KonfAI Scout")
    summary = report.summary()
    assert summary["verdict"] == report.conclusion.verdict and summary["observations"][0]["defect"]
    data = json.loads((tmp_path / mode / "report.json").read_text())
    assert (
        data["schema_version"] == "1.1"
        and data["case"]["inputs"]["image" if key == "segmentation" else next(iter(data["case"]["inputs"]))]["sha256"]
    )


def test_the_model_is_blind_to_the_method_and_the_scores_unless_told(fixtures, tmp_path):
    case, _ = fixtures["segmentation"]
    prior = {"PRED:TRUTH:Dice:1": 0.912}
    named = InspectionCase(case.task, "methodx_case07", case.inputs, case.labels, prior, notes="by MethodX")
    for blind in (True, False):
        provider = HeuristicProvider()
        report = inspect(named, ScoutConfig(blind=blind, max_px=200), tmp_path / str(blind), provider=provider)
        assert all(
            (secret in provider.messages[1]["content"]) is not blind
            for secret in ("methodx_case07", "MethodX", "0.912")
        )
        assert report.prior_evaluation == prior and report.config["blind"] is blind  # the report's reader sees all


def test_without_truth_nothing_is_confirmed(fixtures, tmp_path):
    case, _ = fixtures["segmentation_no_truth"]
    report = inspect(case, ScoutConfig(provider="mock", max_px=200), tmp_path)
    assert not report.case["truth_available"]
    assert all(o.kind != "confirmed_error" for o in report.observations)
    assert "No reference given" in (tmp_path / "report.md").read_text()


def test_the_budget_ends_an_endless_explorer(fixtures, tmp_path):
    case, _ = fixtures["segmentation"]

    class Endless(ScriptedProvider):
        def _next(self) -> Turn:
            self.calls += 1
            return turn(
                call(
                    "view",
                    self.calls,
                    plane="axial",
                    mode="prediction",
                    position_mm=None,
                    index=None,
                    zoom=None,
                    window=None,
                    label=None,
                )
            )

    provider = Endless([])
    config = ScoutConfig(provider="mock", budget=Budget(max_tool_calls=3), max_px=200)
    report = inspect(case, config, tmp_path, provider=provider)
    assert report.budget["exhausted"] and report.budget["exhausted"].startswith("3 tool calls")
    assert report.conclusion.by == "scout" and report.conclusion.verdict == "insufficient_evidence"
    assert len([c for c in report.tool_calls if c.tool == "view"]) <= 4  # three, plus the one of the final turn
    assert report.error is None

    # a model's context, filled: the same end, before the window overflows
    budget = Budget(max_tool_calls=100, max_context_tokens=1)
    report = inspect(case, ScoutConfig(provider="mock", budget=budget, max_px=200), tmp_path / "context", Endless([]))
    assert report.budget["exhausted"] and "tokens of context" in report.budget["exhausted"]
    assert report.conclusion.by == "scout" and report.error is None


def test_a_retryable_provider_error_is_retried_and_a_fatal_one_recorded(fixtures, tmp_path):
    case, _ = fixtures["segmentation_clean"]
    script = [turn(call("conclude", 1, verdict="acceptable", summary="fine", confidence=0.6))]
    provider = ScriptedProvider(list(script), raise_at={1: ProviderError("overloaded", retryable=True)})
    config = ScoutConfig(provider="mock", retry_wait_seconds=0.0, max_px=200)
    report = inspect(case, config, tmp_path / "retry", provider=provider)
    assert report.error is None and report.conclusion.verdict == "acceptable" and provider.calls == 2
    provider = ScriptedProvider(list(script), raise_at={1: ProviderError("bad key", retryable=False)})
    report = inspect(case, config, tmp_path / "fatal", provider=provider)
    assert report.error == "provider error: bad key" and report.conclusion.by == "scout"
    assert report.conclusion.verdict == "insufficient_evidence" and (tmp_path / "fatal" / "report.json").exists()
    provider = ScriptedProvider(
        list(script), raise_at={1: ProviderError("down", retryable=True), 2: ProviderError("down", retryable=True)}
    )
    config = ScoutConfig(provider="mock", retry_wait_seconds=0.0, provider_retries=1, max_px=200)
    report = inspect(case, config, tmp_path / "exhausted", provider=provider)
    assert report.error == "provider error: down"


def test_a_refusal_and_a_silent_model_are_recorded(fixtures, tmp_path):
    case, _ = fixtures["synthesis"]
    refusing = ScriptedProvider([Turn(text="no", tool_calls=[], stop="refusal", usage=Usage(1, 1))])
    report = inspect(case, ScoutConfig(provider="mock", max_px=200), tmp_path / "refusal", provider=refusing)
    assert report.error and "refused" in report.error
    silent = ScriptedProvider([Turn(text="looks fine", tool_calls=[], stop="end_turn", usage=Usage(1, 1))] * 3)
    report = inspect(case, ScoutConfig(provider="mock", max_px=200), tmp_path / "silent", provider=silent)
    assert report.conclusion.by == "scout" and "without concluding" in report.conclusion.reason
    assert silent.calls == 3  # the first answer, two reminders, then Scout concludes


def test_tool_errors_do_not_end_the_inspection(fixtures, tmp_path):
    case, _ = fixtures["registration_clean"]
    script = [
        turn(
            call(
                "view",
                1,
                plane="axial",
                mode="labels",
                position_mm=None,
                index=None,
                zoom=None,
                window=None,
                label=None,
            )
        ),
        turn(
            call(
                "note",
                2,
                kind="suspected_error",
                defect="over_smoothing",  # a defect that may span the image, so the whole grid is a place
                severity="minor",
                confidence=0.5,
                description="d",
                box_mm=box_to_dict(case.grid.world_box()),
                plane=None,
                views=["v001"],
                measurements=[],
            )
        ),
        turn(call("conclude", 3, verdict="acceptable", summary="s", confidence=0.5)),
    ]
    report = inspect(case, ScoutConfig(provider="mock", max_px=200), tmp_path, provider=ScriptedProvider(script))
    assert [c.ok for c in report.tool_calls] == [False, True, True]
    assert "not available" in report.tool_calls[0].error
    assert report.observations[0].views == ["v001"] and report.conclusion.verdict == "acceptable"


def test_a_case_json_round_trip_and_a_registration_from_a_transform_file(fixtures, tmp_path):
    import SimpleITK as sitk

    case, _ = fixtures["registration_no_ref"]
    case.save(tmp_path / "case.json")
    loaded = InspectionCase.load(tmp_path / "case.json")
    assert loaded.inputs == case.inputs and loaded.task == "registration"
    transform = sitk.TranslationTransform(3, (1.5, -2.0, 0.5))
    sitk.WriteTransform(transform, str(tmp_path / "Transform.tfm"))
    affine = InspectionCase(
        "registration",
        "affine",
        {"fixed": case.inputs["fixed"], "moving": case.inputs["moving"], "transform": tmp_path / "Transform.tfm"},
    )
    report = inspect(
        affine, ScoutConfig(provider="mock", max_px=200), tmp_path / "affine", provider=HeuristicProvider()
    )
    assert report.error is None
    from konfai.utils.dataset import Dataset
    from konfai_scout.case import Volume
    from konfai_scout.planes import same_grid

    # the transform sampled on the fixed grid
    field = Volume(Dataset(tmp_path / "affine" / "work" / "derived" / "Dataset", "mha"), "FIELD", "affine", "field")
    assert field.components == 3 and same_grid(field.grid, affine.grid)
    assert np.allclose(field.region((0, 0, 0), (2, 2, 2)).reshape(3, -1).T, [1.5, -2.0, 0.5], atol=1e-5)


@pytest.mark.parametrize("linked", [False, True])
def test_an_inspection_reads_nothing_an_earlier_one_left_in_its_folder(fixtures, tmp_path, linked):
    import SimpleITK as sitk

    out, inputs = tmp_path / "out", tmp_path / "inputs"
    inputs.mkdir()
    if linked:  # the work folder kept on another disk
        (tmp_path / "scratch").mkdir()
        out.mkdir()
        (out / "work").symlink_to(tmp_path / "scratch", target_is_directory=True)
    registration, segmentation = fixtures["registration_no_ref"][0].inputs, fixtures["segmentation"][0].inputs
    for x in (1.0, 5.0):
        sitk.WriteTransform(sitk.TranslationTransform(3, (x, 0.0, 0.0)), str(inputs / f"{x}.tfm"))
    sitk.WriteImage(sitk.ReadImage(str(segmentation["prediction"])), str(inputs / "a.mha"))
    sitk.WriteImage(sitk.ReadImage(str(segmentation["prediction"])) * 0 + 1, str(inputs / "b.nii.gz"))
    sources = [*inputs.iterdir(), *registration.values(), *segmentation.values()]
    before = [path.read_bytes() for path in sources]

    def corner(task: str, role: str, **given: Path) -> float:
        case = InspectionCase(task, "again", given)
        volume = Inspector(case, ScoutConfig(), out).renderer.volume(role)
        return float(volume.region((0, 0, 0), (1, 1, 1)).flat[0])

    images = {"fixed": registration["fixed"], "moving": registration["moving"]}
    fields = [corner("registration", "field", **images, transform=inputs / f"{x}.tfm") for x in (1.0, 5.0)]
    images = {"image": segmentation["image"]}
    labels = [corner("segmentation", "prediction", **images, prediction=inputs / n) for n in ("a.mha", "b.nii.gz")]
    assert (fields, labels) == ([1.0, 5.0], [0.0, 1.0])
    assert [path.read_bytes() for path in sources] == before  # the links went, not what they point at


def test_an_input_kept_in_the_work_folder_is_refused_not_erased(fixtures, tmp_path):
    images = fixtures["registration"][0].inputs
    left = tmp_path / "work" / "derived" / "field.mha"
    left.parent.mkdir(parents=True)
    left.write_bytes(images["field"].read_bytes())
    case = InspectionCase("registration", "again", {**images, "field": left})
    with pytest.raises(CaseError, match="another output folder"):
        Inspector(case, ScoutConfig(), tmp_path)
    assert left.exists()


def test_a_reader_made_from_the_config_passes_the_privacy_gate(fixtures, tmp_path):
    case, _ = fixtures["segmentation"]
    config = ScoutConfig(provider="anthropic")
    with pytest.raises(ProviderError, match="allow_cloud_images"):
        Inspector(case, config, tmp_path, provider=HeuristicProvider())
    Inspector(case, config, tmp_path, provider=HeuristicProvider(), reader=HeuristicProvider)  # neither is made from it


def test_relative_inputs_are_staged_from_where_they_are(fixtures, tmp_path, monkeypatch):
    case, _ = fixtures["segmentation"]
    monkeypatch.chdir(case.inputs["image"].parent)
    relative = InspectionCase(
        "segmentation", "relative", {"image": Path("image.mha"), "prediction": Path("prediction.mha")}
    )
    assert all(path.is_absolute() for path in relative.inputs.values())
    relative.stage(tmp_path / "stage")  # the staging links from another directory
    assert np.array_equal(relative.volume("prediction").plane(0, 12), case.volume("prediction").plane(0, 12))


def test_the_second_reading_re_reads_each_error_blind(fixtures, tmp_path):
    case, _ = fixtures["segmentation"]
    readers = []

    def reader():
        provider = ScriptedProvider(
            [
                Turn(
                    text="**Not visible** — the cube is drawn.\nIn v005 and v006 the cube is there.",
                    tool_calls=[],
                    stop="end_turn",
                    usage=Usage(3, 2),
                )
            ]
        )
        readers.append(provider)
        return provider

    config = ScoutConfig(provider="mock", max_px=200, second_reading=True)
    report = inspect(case, config, tmp_path / "blind", provider=HeuristicProvider(), reader=reader)
    errors = [o for o in report.observations if o.kind != "measured_property"]
    blind = [lead for lead in report.leads if "blind reading" in lead["reason"]]  # one session per disagreement too
    assert report.error is None and errors and blind and len(readers) == len(errors) + len(blind)
    assert all("could not tell" in lead["reason"] for lead in blind)  # this reader's answer names no contour
    for o in errors:
        assert o.second_reading["answer"] == "not_visible" and o.second_reading["text"].startswith("In v005")
        assert o.second_reading["views"] and all(
            any(v.id == i and v.sent for v in report.views) for i in o.second_reading["views"]
        )
    assert all(o.second_reading is None for o in report.observations if o.kind == "measured_property")
    system, user = readers[-1].messages[0], readers[-1].messages[1]  # the last session: a second reading
    assert system["role"] == "system" and "second reader" in system["content"] and "VISIBLE" in system["content"]
    assert user["images"] == 3 and user["content"].startswith("Claim: ") and "Views attached" in user["content"]
    assert "heuristic" not in user["content"] and "measure" not in user["content"].lower()
    assert report.second_reading["observations"] == len(errors) and report.second_reading["not_visible"] == len(errors)
    assert (tmp_path / "blind" / "second_reading.json").exists()
    assert "Second reading (not_visible" in (tmp_path / "blind" / "report.md").read_text()
    assert report.summary()["observations"][0]["second_reading"] == "not_visible"
    assert report.usage.images_sent >= 3 + 3 * len(errors) and report.usage.requests > readers[0].calls
    # the default reader is a fresh session of the configured provider: the heuristic one cannot see, and says so
    report = inspect(case, config, tmp_path / "default", provider=HeuristicProvider())
    assert [o.second_reading["answer"] for o in report.observations if o.kind != "measured_property"] == ["unsure"]
    assert parse_second_reading("VISIBLE.\nx y") == ("visible", "x y")
    assert parse_second_reading("Hmm, maybe") == ("unparsed", "Hmm, maybe")
    assert parse_second_reading("") == ("unparsed", "")


def test_a_second_reading_that_stops_leaves_the_report(fixtures, tmp_path):
    class Full(HeuristicProvider):
        def start(self, system, tools):
            if "second reader" in system:
                raise OSError("No space left on device")
            super().start(system, tools)

    config = ScoutConfig(provider="mock", max_px=200, second_reading=True)
    report = inspect(fixtures["segmentation"][0], config, tmp_path, provider=HeuristicProvider(), reader=Full)
    assert report.error == "second reading: OSError: No space left on device"
    assert report.conclusion.by == "model" and report.observations and (tmp_path / "report.json").exists()


@pytest.mark.parametrize("key", ["segmentation", "registration", "synthesis"])
def test_the_fixed_mode_says_what_each_view_draws(fixtures, tmp_path, key):
    provider = HeuristicProvider()
    config = ScoutConfig(provider="mock", mode="fixed", max_px=200)
    report = inspect(fixtures[key][0], config, tmp_path, provider=provider, reader=HeuristicProvider)
    lines = {line[2:6]: line for line in provider.messages[1]["content"].splitlines() if line.startswith("- v")}
    slices = [view for view in report.views if view.kind == "slice" and view.sent]
    assert len(slices) >= 3
    for view in slices:
        assert (view.extra.get("legend") or view.extra["scale"]["legend"]) in lines[view.id]


def test_the_blind_arbiter_is_asked_about_the_label_of_the_lead(tmp_path, monkeypatch):
    """Two structures side by side: the contours drawn and the slice chosen are those of the one in question."""
    case, _ = segmentation_case(tmp_path / "two")
    readers, drawn, render = [], [], Renderer.render

    def reader():
        readers.append(HeuristicProvider())
        return readers[-1]

    def recorded(self, plane, mode=None, **options):
        if mode == "contours":
            drawn.append(options.get("label"))
        return render(self, plane, mode, **options)

    monkeypatch.setattr(Renderer, "render", recorded)
    report = inspect(case, ScoutConfig(provider="mock", max_px=200), tmp_path / "out", reader=reader)
    asked = [lead for lead in report.leads if lead["kind"] in ("result_only", "reference_only")]
    assert {lead["label"] for lead in asked} == {1, 2} and len(readers) == len(asked)
    for lead, session in zip(asked, readers, strict=True):
        assert session.messages[1]["content"].startswith(f"Structure: {case.labels[lead['label']]}.")
    assert drawn == [lead["label"] for lead in asked for _ in range(3)]


@pytest.mark.parametrize("task", ["segmentation", "registration", "synthesis"])
def test_a_2d_case_is_inspected_to_its_end(tmp_path, task):
    """One plane of each synthetic case, through its planted defects."""
    import SimpleITK as sitk

    case, _ = MAKERS[task](tmp_path / "volume")
    inputs = {}
    for role, path in case.inputs.items():
        if path.suffix != ".mha":
            continue  # the landmarks lie on other planes
        plane = sitk.ReadImage(str(path))[:, :, 12]
        if role == "field":
            plane = sitk.Compose([sitk.VectorIndexSelectionCast(plane, axis) for axis in (0, 1)])
        inputs[role] = tmp_path / f"{role}.mha"
        sitk.WriteImage(plane, str(inputs[role]))
    flat = InspectionCase(task, "flat", inputs, case.labels)
    report = inspect(flat, ScoutConfig(provider="mock", mode="fixed", max_px=200), tmp_path / "out")
    kind = {"segmentation": "reference_only", "registration": "folding", "synthesis": "error_cluster"}[task]
    assert report.error is None and kind in [lead["kind"] for lead in report.leads]
    assert [call.error for call in report.tool_calls if not call.ok] == []
    assert [note for o in report.observations for note in o.notes if "Scout's check of the box" in note] == []
    if task == "registration":
        assert report.measurements[0].values["FIELD:None:JacobianFolding"] > 0
        sitk.WriteTransform(sitk.TranslationTransform(2, (3.0, 0.0)), str(tmp_path / "shift.tfm"))
        moved = InspectionCase(
            task, "moved", {**{r: inputs[r] for r in ("fixed", "moving")}, "transform": tmp_path / "shift.tfm"}
        )
        field = Inspector(moved, ScoutConfig(), tmp_path / "moved").renderer.volume("field")
        assert field.region((0, 5, 5), (1, 6, 6)).ravel().tolist() == [3.0, 0.0, 0.0]


def test_a_clean_case_is_a_negative_control(tmp_path):
    case, defects = segmentation_case(tmp_path / "clean", clean=True)
    assert defects == {} and json.loads((tmp_path / "clean" / "defects.json").read_text()) == {}
    report = inspect(case, ScoutConfig(provider="mock", max_px=200), tmp_path / "out")
    assert (
        report.error is None and report.leads == [] and report.observations == []
    )  # nothing to point at, nothing invented
    assert report.conclusion is not None and report.conclusion.verdict == "acceptable"
    assert registration_case(tmp_path / "reg", clean=True)[1] == {}
    assert synthesis_case(tmp_path / "syn", clean=True)[1] == {}


def test_a_disagreement_with_the_reference_is_read_blind_before_the_model_looks(fixtures, tmp_path):
    """The reader sees contours A and B and is not told which is the reference: its answer joins the lead, and its
    views are not the model's look at the lead."""
    case, _ = fixtures["segmentation"]

    def reader():
        return ScriptedProvider(
            [Turn(text="A\nA follows the edge.", tool_calls=[], stop="end_turn", usage=Usage(3, 2))]
        )

    report = inspect(
        case, ScoutConfig(provider="mock", max_px=200), tmp_path, provider=HeuristicProvider(), reader=reader
    )
    blind = [lead for lead in report.leads if lead["kind"] in ("result_only", "reference_only")]
    assert blind and all("blind reading" in lead["reason"] for lead in blind)
    judged = {lead["reason"].split("judged the ")[1].split("'s")[0] for lead in blind}
    assert judged <= {"result", "reference"} and judged  # A is the result or the reference, by the lead's draw
    contours = [v for v in report.views if v.mode == "contours"]
    assert len(contours) == 3 * len(blind) and not any(v.sent for v in contours)  # three planes a disagreement
