# SPDX-License-Identifier: Apache-2.0
import json

import pytest
from konfai_scout.case import CaseError, run_roles
from konfai_scout.cli import main


def test_inspect_render_export(fixtures, tmp_path, capsys, monkeypatch):
    case, _ = fixtures["segmentation"]
    out = tmp_path / "active"
    code = main(
        [
            "inspect",
            "--task",
            "segmentation",
            "--name",
            "c1",
            "--input",
            f"image={case.inputs['image']}",
            "--input",
            f"prediction={case.inputs['prediction']}",
            "--input",
            f"truth={case.inputs['truth']}",
            "--labels",
            "1=sphere,2=cube",
            "--out",
            str(out),
            "--provider",
            "mock",
            "--max-tool-calls",
            "12",
            "--second-reading",
            "--json",
        ]
    )
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["case"] == "c1" and summary["verdict"] and (out / "report.md").exists()
    assert summary["second_reading"]["observations"] == 1 and summary["observations"][0]["second_reading"] == "unsure"
    case.save(tmp_path / "case.json")
    code = main(
        [
            "inspect",
            "--case",
            str(tmp_path / "case.json"),
            "--out",
            str(tmp_path / "fixed"),
            "--provider",
            "mock",
            "--mode",
            "fixed",
            "--no-blind",
        ]
    )
    assert code == 0 and "->" in capsys.readouterr().out
    assert json.loads((tmp_path / "fixed" / "report.json").read_text())["config"]["blind"] is False
    assert main(["render", str(out)]) == 0
    assert main(["export", str(out), "--level", "counts", "--out", str(tmp_path / "counts.json")]) == 0
    counts = json.loads((tmp_path / "counts.json").read_text())
    assert set(counts) == {"level", "verdict", "counts"} and counts["verdict"] == summary["verdict"]
    capsys.readouterr()
    assert main(["render", str(tmp_path / "nope")]) == 2
    assert main(["export", str(out), "--level", "counts", "--out", str(tmp_path / "no" / "c.json")]) == 2
    (tmp_path / "other.json").write_text("{}")
    assert main(["render", str(tmp_path / "other.json")]) == 2
    assert capsys.readouterr().err.count("konfai-scout: ") == 3


def test_refusals_before_any_request(fixtures, tmp_path, capsys, monkeypatch):
    case, _ = fixtures["segmentation"]
    assert (
        main(["inspect", "--task", "segmentation", "--input", f"image={case.inputs['image']}", "--out", str(tmp_path)])
        == 2
    )
    assert "needs" in capsys.readouterr().err
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    code = main(["inspect", "--case", str(tmp_path / "nope.json"), "--out", str(tmp_path)])
    assert code == 2
    case.save(tmp_path / "case.json")
    code = main(
        ["inspect", "--case", str(tmp_path / "case.json"), "--out", str(tmp_path / "r"), "--provider", "anthropic"]
    )
    assert code == 2 and "allow-cloud-images" in capsys.readouterr().err
    code = main(["inspect", "--case", str(tmp_path / "case.json"), "--labels", "1=liver", "--out", str(tmp_path / "r")])
    assert code == 2 and "--case holds" in capsys.readouterr().err
    assert not (tmp_path / "r" / "report.json").exists()


def test_a_depth_sets_the_defaults_and_an_explicit_flag_wins():
    from konfai_scout.cli import _config_from_args, _parser
    from konfai_scout.config import ScoutConfig

    def config(*flags):
        return _config_from_args(_parser().parse_args(["inspect", "--out", "o", *flags]))

    quick = config("--depth", "quick", "--max-tool-calls", "20")
    assert (quick.effort, quick.budget.max_tool_calls, quick.second_reading) == ("low", 20, False)
    assert config("--depth", "quick").budget.max_tool_calls == 10
    deep = ScoutConfig(depth="deep", effort="medium")
    assert (deep.effort, deep.budget.max_tool_calls, deep.second_reading) == ("medium", 40, True)
    assert config().budget.max_tool_calls == 25 and config().effort == "high"
    assert ScoutConfig.from_dict(quick.to_dict()).budget.max_tool_calls == 20  # a saved config reads back as it was
    assert ScoutConfig(firm={"registration": 0.5}).firm == {"segmentation": 0.8, "registration": 0.5, "synthesis": 0.65}
    with pytest.raises(ValueError, match="unknown setting 'coverage_slice'; a Scout config holds: provider, model"):
        ScoutConfig.from_dict({"coverage_slice": 5})


def test_a_run_by_position_is_a_case_by_role(tmp_path):
    """What a method read then what it wrote, as konfai-apps and a viewer hold them, and its reference."""
    assert run_roles("segmentation", ["ct", "mask", "seg"], ["ref"]) == {
        "image": "ct",
        "prediction": "seg",
        "truth": "ref",
    }
    assert run_roles("registration", ["f", "m", "u.mha"], ["fl", "ml"]) == {
        "fixed": "f",
        "moving": "m",
        "field": "u.mha",
        "fixed_labels": "fl",
        "moving_labels": "ml",
    }
    assert set(run_roles("registration", ["f", "m", "affine.tfm"])) == {"fixed", "moving", "transform"}
    with_points = run_roles("registration", ["f", "m", "u.mha"], ["fl", "ml", "f.fcsv", "m.fcsv"], "region")
    assert (with_points["fixed_landmarks"], with_points["moving_landmarks"]) == ("f.fcsv", "m.fcsv")
    assert (with_points["fixed_labels"], with_points["fixed_mask"]) == ("fl", "region")
    assert run_roles("segmentation", ["ct", "seg"], mask="body")["mask"] == "body"
    assert run_roles("synthesis", ["mr", "sct"]) == {"source": "mr", "synthetic": "sct"}
    for task, run, reference in (("synthesis", ["mr"], []), ("synthesis", ["mr", "sct"], ["ct", "ct2"])):
        with pytest.raises(CaseError, match="is inspected from"):
            run_roles(task, run, reference)
    with pytest.raises(CaseError, match="unknown task"):
        run_roles("detection", ["a", "b"])
