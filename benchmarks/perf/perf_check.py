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

"""Did this version slow down? Public apps run by an old version and a new one, in turn, on this machine.

    pixi run perf-check --against v1.9.1                          # this checkout against a release
    pixi run perf-check --against old/bin --new new/bin           # any programs with the same command line

A side is a git revision, a checkout, or a folder of programs named ``konfai``, ``konfai-apps`` and
``impact-reg-konfai``. A revision and a checkout run in this environment, which holds the engines the registrations need.

The two sides alternate (old, new, new, old, ...), so what drifts on the machine drifts for both. Every stage the
``[KonfAI]`` clocks name is judged, with the run's wall and its peak memory: a regression is a median more than 10 %
higher and every new take above every old one. It is reported only when a second series says so too.
Exit 1 is a regression, 2 a machine or a run that allows no verdict.
"""

from __future__ import annotations

import argparse
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import REPO, cpu_hogs, machine_gate, parse_clock_lines, run_cli, write_result

DATA = ("VBoussot/konfai-demo", "5e66501295b3da97c7c45279513ada04353c0abc")
PAIR = "-f {data}/Segmentation/1PC006/CT.mha -m {data}/Segmentation/1PC032/CT.mha -o out --gpu 0"
#: One public app per path of the code, not one per app.
RUNS = {
    "ensemble": "konfai-apps infer VBoussot/MRSegmentator-KonfAI:MRSegmentator"
    " -i {data}/Synthesis/1HNA001/MR.mha -o out --gpu 0",
    # A pelvis is swept along its rows: every slab lands across the file's.
    "slabs": "konfai-apps infer VBoussot/TotalSegmentator-KonfAI:total"
    " -i {data}/Segmentation/1PC006/CT.mha -o out --gpu 0",
    "synthesis-2d": "konfai-apps infer VBoussot/ImpactSynth:MR -i {data}/Synthesis/1THA001/MR.mha -o out --gpu 0",
    "registration": f"impact-reg-konfai register ConvexAdam {PAIR}",
    "registration-sampled": f"impact-reg-konfai register Elastix {PAIR} --out-of-core sampled",
    "training": "konfai TRAIN -y --gpu 0 -c Config.yml",
}
ENTRY_POINTS = {
    "konfai": "from konfai.main import main",
    "konfai-apps": "from konfai_apps import main_apps as main",
    "impact-reg-konfai": "from impact_reg_konfai.cli import main",
}
TOLERANCE = 0.10
#: Seconds or GiB below which two medians are the same: the clocks print a tenth of a second.
RESOLUTION = 0.15


def programs(side: str, work: Path) -> tuple[Path, dict[str, str]]:
    """The folder of a side's programs, and the environment they run in."""
    path = Path(side).resolve()
    if not path.is_dir():
        path = work / "tree"
        path.mkdir(parents=True)
        archive = subprocess.run(["git", "-C", str(REPO), "archive", side], stdout=subprocess.PIPE, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(path)], input=archive, check=True)
    if not (path / "konfai").is_dir():
        return path, {}
    shims = work / "bin"
    shims.mkdir(parents=True)
    for name, entry in ENTRY_POINTS.items():
        (shims / name).write_text(f"#!{sys.executable}\n{entry}\n\nif __name__ == '__main__':\n    main()\n")
        (shims / name).chmod(0o755)
    roots = [path, path / "konfai-apps", path / "apps" / "impact_reg"]
    return shims, {"PYTHONPATH": os.pathsep.join(map(str, roots)), "KONFAI_APPS_INSTALL_REQUIREMENTS": "0"}


def stages(output: str) -> dict[str, float]:
    """The seconds of every stage a run's clocks name, over its lines: an app that needs another prints two."""
    total: Counter[str] = Counter()
    for line in output.splitlines():
        for clock, phases in parse_clock_lines(line).items():
            for phase, seconds in phases.items():
                if not phase.startswith("after_bar:"):
                    total[clock if phase == "wall" else f"{clock}: {phase}"] += seconds
    return dict(total)


def take(argv: list[str], bin_env: tuple[Path, dict[str, str]], data: Path, folder: Path) -> dict[str, float]:
    """One run: its stages, its wall, its peak memory."""
    program, env = bin_env[0] / argv[0], bin_env[1]
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(data / "Training", folder)  # a training writes beside its config, and rewrites it
    run = run_cli([str(program), *(part.format(data=data) for part in argv[1:])], cwd=folder, env=env)
    if run.returncode:
        raise RuntimeError(f"{program} failed (rc {run.returncode}):\n{run.output[-2000:]}")
    return stages(run.output) | {
        "wall": run.wall_s,
        "peak memory, host (GiB)": run.peak_rss_gib,
        "peak memory, GPU (GiB)": round((run.gpu_peak_mib - run.gpu_baseline_mib) / 1024, 2),
    }


def judge(takes: dict[str, list[dict[str, float]]]) -> dict[str, tuple[float, float, str]]:
    """Each stage's two medians, and what they say: ``slower``, ``faster`` or ``noise``."""
    old, new = takes["old"], takes["new"]
    verdicts = {}
    for stage in dict.fromkeys(name for one in old + new for name in one):
        # A clock is silent below a second: a stage one take does not name has no time to compare.
        if not all(stage in one for one in old + new):
            continue
        a, b = [one[stage] for one in old], [one[stage] for one in new]
        before, after = statistics.median(a), statistics.median(b)
        verdict = "noise"
        if abs(after - before) > RESOLUTION:
            if min(b) > max(a) and after > before * (1 + TOLERANCE):
                verdict = "slower"
            elif max(b) < min(a) and after < before * (1 - TOLERANCE):
                verdict = "faster"
        verdicts[stage] = (before, after, verdict)
    return verdicts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--against", required=True, help="the old side: a git revision, a checkout or a program folder")
    parser.add_argument("--new", default=str(REPO), help="the new side, this checkout by default")
    parser.add_argument("--only", default="", help="comma-separated runs among: " + ", ".join(RUNS))
    parser.add_argument("--force", action="store_true", help="time on a busy machine (a diagnostic, never a verdict)")
    args = parser.parse_args()
    if unknown := set(filter(None, args.only.split(","))) - set(RUNS):
        parser.error(f"unknown runs: {sorted(unknown)}")
    from huggingface_hub import snapshot_download

    refused = list(machine_gate(force=args.force).warnings)
    slower: list[str] = []
    runs: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="konfai-perf-") as scratch:
        work = Path(scratch)
        # Files, not the links of the Hub's cache: 1.9.1 and earlier refuse an image named after its content.
        data = Path(shutil.copytree(snapshot_download(DATA[0], repo_type="dataset", revision=DATA[1]), work / "data"))
        sides = {name: programs(side, work / name) for name, side in (("old", args.against), ("new", args.new))}

        def series(argv: list[str]) -> dict[str, list[dict[str, float]]]:
            takes: dict[str, list[dict[str, float]]] = {"old": [], "new": []}
            for side in ("old", "new", "new", "old", "old", "new"):
                takes[side].append(take(argv, sides[side], data, work / "take"))
            refused.extend(f"{hog} ran beside a series" for hog in cpu_hogs())
            return takes

        print("| run | stage | old | new | change | |\n|---|---|---:|---:|---:|---|", flush=True)
        for name in args.only.split(",") if args.only else RUNS:
            argv = RUNS[name].split()
            if missing := [side for side, (folder, _) in sides.items() if not (folder / argv[0]).exists()]:
                print(f"| {name} | | | | | not compared: no `{argv[0]}` on the {' and '.join(missing)} side |")
                continue
            try:
                take(argv, sides["old"], data, work / "take")  # brings the weights and the images into the disk cache
                runs[name] = [series(argv)]
                verdicts = judge(runs[name][0])
                if any(verdict == "slower" for _, _, verdict in verdicts.values()):
                    runs[name].append(series(argv))
                    again = judge(runs[name][1])
                    for stage, (before, after, verdict) in verdicts.items():
                        if again.get(stage, (0, 0, ""))[2] != verdict:
                            verdicts[stage] = before, after, "noise"
            except RuntimeError as error:
                refused.append(f"{name}: {error}")
                continue
            slower += [f"{name}, {stage}" for stage, (_, _, verdict) in verdicts.items() if verdict == "slower"]
            for stage, (before, after, verdict) in verdicts.items():
                if stage == "wall" or verdict != "noise":
                    change = f"{after / before - 1:+.0%}" if before else ""
                    print(f"| {name} | {stage} | {before:.1f} | {after:.1f} | {change} | {verdict} |", flush=True)
    path = write_result("against", {"old": args.against, "new": args.new, "refused": refused, "runs": runs})
    print(f"[perf] every take is in {path}")
    for reason in refused:
        print(f"[perf] NO VERDICT: {reason}")
    print(f"[perf] slower: {'; '.join(slower) or 'nothing'}")
    raise SystemExit(2 if refused or not runs else 1 if slower else 0)


if __name__ == "__main__":
    main()
