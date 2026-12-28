# SPDX-License-Identifier: Apache-2.0
"""``konfai-scout inspect | render | export``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import inspect, scout_version
from .case import TASKS, CaseError, InspectionCase, label_names
from .config import DEPTHS, MODES, PROVIDERS, ScoutConfig
from .providers import ProviderError
from .report import LEVELS, Report, export, render_markdown


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="konfai-scout",
        description="Visual inspection of segmentation, registration "
        "and synthesis results by a vision-language model, with KonfAI Eval measurements.",
    )
    parser.add_argument(
        "--version", action="version", version=f"konfai-scout {scout_version()} (python {sys.version.split()[0]})"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("inspect", help="Inspect one case and write a report.")
    p.add_argument("--case", type=Path, help="A case JSON (task, name, inputs by role, labels, evaluation, notes).")
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--name", default=None, help="The case's name (default: the first input's stem).")
    p.add_argument("--input", action="append", default=[], metavar="ROLE=PATH", help="An input by role (repeatable).")
    p.add_argument("--labels", default=None, metavar="ID=NAME,...", help="Label names, e.g. 1=liver,2=spleen.")
    p.add_argument(
        "--evaluation", action="append", default=[], type=Path, help="A KonfAI Eval Metric_*.json (repeatable)."
    )
    p.add_argument("--notes", default="", help="What the model should know: modality, dataset, the method inspected.")
    p.add_argument("--out", type=Path, required=True, help="The report directory.")
    p.add_argument("--config", type=Path, help="A ScoutConfig JSON; the flags below override it.")
    p.add_argument("--provider", choices=PROVIDERS)
    p.add_argument("--model")
    p.add_argument("--base-url", help="An OpenAI-compatible server (a local VLM).")
    p.add_argument("--api-key-env", help="The environment variable holding the key.")
    p.add_argument(
        "--depth",
        choices=list(DEPTHS),
        help="quick: a cheap first pass (10 calls, low effort); standard: 25 calls, high effort; deep: 40 calls and "
        "a blind second reading. The flags below override it.",
    )
    p.add_argument(
        "--effort",
        choices=["low", "medium", "high", "xhigh", "max"],
        help="The model's reasoning effort: the anthropic, claude-code and codex providers read it, openai does not.",
    )
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--max-tool-calls", type=int)
    p.add_argument("--max-images", type=int)
    p.add_argument("--max-seconds", type=float)
    p.add_argument("--max-usd", type=float)
    p.add_argument(
        "--max-context-tokens", type=int, help="A local model's window, less room for a last view and the conclusion."
    )
    p.add_argument(
        "--allow-cloud-images", action="store_true", help="Authorise sending images of the case to a cloud API."
    )
    p.add_argument(
        "--no-blind",
        dest="blind",
        action="store_false",
        default=None,
        help="Tell the model the case's name, notes and prior evaluation (blind by default).",
    )
    p.add_argument("--local-provider", action="store_true", help="The base-url is a server on this machine or network.")
    p.add_argument(
        "--second-reading",
        action="store_true",
        help="Have a fresh session of the model re-read every error observation blind, from crops of its box.",
    )
    p.add_argument("--json", action="store_true", help="Print the report's summary as JSON.")

    p = commands.add_parser("render", help="Rewrite report.md from report.json.")
    p.add_argument("report", type=Path, help="A report directory or report.json.")

    p = commands.add_parser(
        "export", help="Write what may be shown of a report at a confidentiality level (docs/report.md)."
    )
    p.add_argument("report", type=Path, help="A report directory or report.json.")
    p.add_argument(
        "--level",
        choices=LEVELS,
        required=True,
        help="full: the report; regions: observations, boxes and measured values, nothing that names or shows the "
        "case; counts: the verdict and the observations counted by kind, defect and severity.",
    )
    p.add_argument("--out", type=Path, required=True, help="The JSON file to write.")
    return parser


def _case_from_args(args: argparse.Namespace) -> InspectionCase:
    if args.case:
        if args.task or args.name or args.input or args.labels or args.evaluation:
            raise CaseError("--case holds the task, name, inputs, labels and evaluation: change them in the file")
        case = InspectionCase.load(args.case)
        if args.notes:
            case.notes = args.notes
        return case
    if not args.task:
        raise CaseError("give --case, or --task with --input ROLE=PATH")
    inputs = {}
    for item in args.input:
        role, _, path = item.partition("=")
        if not path:
            raise CaseError(f"--input takes ROLE=PATH, got {item!r}")
        inputs[role] = Path(path)
    name = args.name or (next(iter(inputs.values())).stem if inputs else "case")
    return InspectionCase(
        task=args.task,
        name=name,
        inputs=inputs,
        labels=label_names(args.labels or ""),
        evaluation=list(args.evaluation) or None,
        notes=args.notes,
    )


def _config_from_args(args: argparse.Namespace) -> ScoutConfig:
    # built once, from the file then the flags: a depth sets only what neither of them did
    data = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
    for key in ("provider", "model", "base_url", "api_key_env", "depth", "effort", "mode"):
        value = getattr(args, key)
        if value is not None:
            data[key] = value
    config = ScoutConfig.from_dict(data)
    for key in ("max_tool_calls", "max_images", "max_seconds", "max_usd", "max_context_tokens"):
        value = getattr(args, key)
        if value is not None:
            setattr(config.budget, key, value)
    config.allow_cloud_images |= args.allow_cloud_images
    config.local_provider |= args.local_provider
    config.second_reading |= args.second_reading
    if args.blind is not None:
        config.blind = args.blind
    return config


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "inspect":
        try:
            case = _case_from_args(args)
            config = _config_from_args(args)
            report = inspect(case, config, args.out)
        except (CaseError, ProviderError, ValueError, OSError) as error:
            print(f"konfai-scout: {error}", file=sys.stderr)
            return 2
        summary = report.summary()
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            verdict = report.conclusion.verdict if report.conclusion else "none"
            print(
                f"{case.name}: {verdict}, {len(report.observations)} observation(s), {len(report.views)} view(s), "
                f"{len(report.measurements)} measurement(s) -> {args.out / 'report.md'}"
            )
            if report.error:
                print(f"error: {report.error}", file=sys.stderr)
        return 1 if report.error else 0
    try:  # render or export: a report that cannot be read, or a path that cannot be written, is said in one line
        report = Report.load(args.report)
        if args.command == "render":
            path = (args.report if args.report.is_dir() else args.report.parent) / "report.md"
            path.write_text(render_markdown(report), encoding="utf-8")
        else:
            path = args.out
            path.write_text(json.dumps(export(report, args.level), indent=2), encoding="utf-8")
    except (ValueError, OSError) as error:
        print(f"konfai-scout: {error}", file=sys.stderr)
        return 2
    print(path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
