# SPDX-License-Identifier: Apache-2.0
"""The performance checks: a slower stage is named, noise is not, and evidence that says nothing never passes."""

import importlib.util
import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

PERF = Path(__file__).resolve().parents[2] / "benchmarks" / "perf"


def result():
    return {"benches": {"predict": {"result": {}}}}


def facts(tmp_path, doc):
    path = tmp_path / "run.json"
    path.write_text(json.dumps(doc))
    return subprocess.run([sys.executable, str(PERF / "facts.py"), str(path)], capture_output=True, text=True)


def test_a_violated_fact_fails_whatever_the_machine(tmp_path):
    doc = result()
    doc["benches"]["predict"]["result"]["facts"] = [
        {"name": "differing_voxels_whole_vs_stream", "value": 3.0, "expect": 0.0, "op": "=="},
        {"name": "geometry_identical_whole_vs_stream", "value": 1.0, "expect": 1.0, "op": "=="},
    ]
    completed = facts(tmp_path, doc)
    assert completed.returncode == 1, completed.stdout
    assert "VIOLATED" in completed.stdout and "1 violation(s) over 2" in completed.stdout


def test_facts_that_hold_pass_and_a_failed_bench_is_a_violation(tmp_path):
    doc = result()
    doc["benches"]["predict"]["result"]["facts"] = [{"name": "max_abs_diff", "value": 0.0, "expect": 0.0, "op": "<="}]
    assert facts(tmp_path, doc).returncode == 0
    doc["benches"]["transform"] = {"status": "failed", "returncode": 1}
    assert facts(tmp_path, doc).returncode == 1


def test_a_run_without_facts_cannot_pass(tmp_path):
    assert facts(tmp_path, result()).returncode == 2


def load_harness(monkeypatch):
    """The real harness, under its own name only for this test."""
    spec = importlib.util.spec_from_file_location("harness", PERF / "harness.py")
    harness = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "harness", harness)
    spec.loader.exec_module(harness)
    return harness


def perf_script(monkeypatch, name):
    """The globals of a bench script."""
    load_harness(monkeypatch)
    return runpy.run_path(str(PERF / f"{name}.py"))


def konfai_from(monkeypatch, root):
    """The environment imports konfai from ``root``."""
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.delitem(sys.modules, "konfai", raising=False)


def test_the_gate_refuses_to_time_a_konfai_imported_from_another_tree(monkeypatch, tmp_path):
    harness = load_harness(monkeypatch)
    # os.getloadavg is Unix-only; the Windows lane runs this test too.
    monkeypatch.setattr(harness.os, "getloadavg", lambda: (0.0, 0.0, 0.0), raising=False)
    monkeypatch.setattr(harness, "power_profile", lambda: "performance")
    monkeypatch.setattr(harness, "on_battery", lambda: False)
    monkeypatch.setattr(harness, "gpu_busy", lambda: None)
    monkeypatch.setattr(harness, "cpu_hogs", lambda: [])
    (tmp_path / "konfai").mkdir()
    (tmp_path / "konfai" / "__init__.py").write_text("")
    konfai_from(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="konfai"):
        harness.machine_gate()
    assert any(str(tmp_path) in warning for warning in harness.machine_gate(force=True).warnings)
    konfai_from(monkeypatch, harness.REPO)
    assert harness.machine_gate().quiet


@pytest.fixture
def perf_check(monkeypatch, tmp_path):
    """``perf_check.main`` on takes given in seconds of blend, a series after the other; its exit code."""
    load_harness(monkeypatch)
    spec = importlib.util.spec_from_file_location("perf_check", PERF / "perf_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "machine_gate", lambda force: SimpleNamespace(warnings=[]))
    monkeypatch.setattr(module, "write_result", lambda bench, result: tmp_path / "against.json")
    # the core's CI has no huggingface_hub
    hub = SimpleNamespace(snapshot_download=lambda *args, **kwargs: tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    for side in ("old", "new"):
        (tmp_path / side).mkdir()
        (tmp_path / side / "konfai-apps").touch()

    def check(old, new, hogs=()):
        left = {"old": iter([old[0], *old]), "new": iter(new)}  # the old side warms the disk cache

        def take(argv, side, data, folder):
            blend = next(left[side[0].name])
            if blend is None:
                raise RuntimeError("rc 1")
            return {"wall": 20 + blend, "prediction: forward": 15.0, "prediction: blend": blend}

        monkeypatch.setattr(module, "take", take)
        monkeypatch.setattr(module, "cpu_hogs", lambda: list(hogs))
        argv = ["perf_check", "--against", str(tmp_path / "old"), "--new", str(tmp_path / "new"), "--only", "slabs"]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exit_:
            module.main()
        return exit_.value.code

    check.module = module
    return check


def test_a_slower_stage_is_named(perf_check, capsys):
    assert perf_check([2.0, 2.1, 1.9] * 2, [2.5, 2.4, 2.6] * 2) == 1
    assert capsys.readouterr().out.endswith("[perf] slower: slabs, prediction: blend\n")


def test_noise_is_not_a_regression(perf_check, capsys):
    assert perf_check([2.0, 2.6, 1.9], [2.5, 2.4, 2.0]) == 0  # a higher median, takes that mix
    assert perf_check([2.0, 2.1, 1.9] * 2, [2.5, 2.4, 2.6, 2.0, 1.9, 2.1]) == 0  # the second series denies the first
    assert perf_check([0.2, 0.2, 0.2], [0.3, 0.3, 0.3]) == 0  # the clocks' last digit
    assert "slower: nothing" in capsys.readouterr().out


def test_a_busy_machine_gives_no_verdict(perf_check):
    assert perf_check([2.0] * 3, [2.0] * 3, hogs=["ffmpeg"]) == 2


def test_a_run_that_fails_gives_no_verdict(perf_check):
    assert perf_check([2.0] * 3, [2.0, None, 2.0]) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="a program is a script with a shebang")
def test_a_take_reads_the_clocks_of_every_app_a_run_ran(perf_check, tmp_path):
    program = tmp_path / "old" / "konfai-apps"
    lines = [
        "[KonfAI] prediction 2.0 s = fetch 0.5 + blend 1.5 | writer 0.4 s, waited on 0.0 s",
        "[KonfAI] prediction 9.0 s = fetch 1.0 + blend 8.0 | writer 0.0 s, waited on 0.0 s",
    ]
    program.write_text(f"#!{sys.executable}\nprint({chr(10).join(lines)!r})\n")
    program.chmod(0o755)
    (tmp_path / "Training").mkdir()
    taken = perf_check.module.take(["konfai-apps"], (tmp_path / "old", {}), tmp_path, tmp_path / "take")
    clocks = {"prediction": 11.0, "prediction: fetch": 1.5, "prediction: blend": 9.5}
    assert {name: value for name, value in taken.items() if name.startswith("prediction")} == clocks
    assert taken["wall"] > 0 and "peak memory, host (GiB)" in taken


def importtime_line(self_us, cumulative_us, level, name):
    # CPython's own format: "import time: %9ld | %10ld | %*s%s" with two spaces per import level.
    return f"import time: {self_us:9d} | {cumulative_us:10d} | {'  ' * level}{name}"


def test_import_time_is_split_by_the_top_level_packages_the_import_reaches(monkeypatch):
    lines = [
        "import time: self [us] | cumulative | imported package",
        importtime_line(603, 1128, 0, "_frozen_importlib_external"),
        importtime_line(100, 100, 2, "konfai.utils"),
        importtime_line(3715, 99268, 1, "konfai"),
        importtime_line(1440, 55378, 1, "numpy"),
        importtime_line(323, 323, 2, "ruamel"),
        importtime_line(600, 28749, 1, "ruamel.yaml"),
        importtime_line(50, 50, 2, "torch._C"),
        importtime_line(253562, 1507770, 1, "torch"),
        importtime_line(1183, 170529, 3, "SimpleITK"),
        importtime_line(500, 200000, 2, "konfai.data.dataset"),
        importtime_line(90, 448495, 1, "konfai.data.data_manager"),
        importtime_line(56, 240838, 1, "torch.utils.tensorboard.writer"),
        importtime_line(3005, 2407461, 0, "konfai.trainer"),
    ]
    bench = perf_script(monkeypatch, "bench_startup")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stderr="\n".join(lines)))
    assert bench["importtime"]("konfai.trainer") == {
        "konfai": 2407.5,
        "numpy": 55.4,
        "ruamel": 28.7,
        "torch": 1748.6,
        "SimpleITK": 170.5,
    }


@pytest.mark.parametrize("returncode", [0, 1])
def test_series_fails_if_a_scenario_fails_or_produces_no_result(tmp_path, monkeypatch, returncode):
    # The integration suite also imports a module named harness. Keep this test's hardware stubs
    # local and restore that module afterwards instead of depending on collection order.
    harness = ModuleType("harness")
    monkeypatch.setitem(sys.modules, "harness", harness)
    monkeypatch.setattr(harness, "PERF_DIR", PERF, raising=False)

    fp = {
        "gpu": {"name": "test"},
        "power_profile": "performance",
        "threads": {"OMP_NUM_THREADS": "1"},
        "git": {"sha": "abc", "describe": "test", "dirty": False},
        "host": "test",
        "date": "test",
        "load_avg": [0],
    }
    monkeypatch.setattr(harness, "machine_gate", lambda **kwargs: SimpleNamespace(warnings=[]), raising=False)
    monkeypatch.setattr(harness, "fingerprint", lambda: fp, raising=False)
    monkeypatch.setattr(harness, "results_dir", lambda: tmp_path, raising=False)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=returncode))
    monkeypatch.setattr(sys, "argv", ["run_all.py", "--only", "predict"])
    monkeypatch.delenv("KONFAI_PERF_GATED", raising=False)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(PERF / "run_all.py"), run_name="__main__")
    assert exc.value.code == 1
    written = json.loads(next(tmp_path.glob("*-all.json")).read_text())
    assert written["benches"]["predict"]["status"] == "failed"
