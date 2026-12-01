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

"""Command-line wrapper for running IMPACT-Synth through KonfAI Apps.

Exposes the app operations with synthesis vocabulary: ``synthesize`` / ``eval`` / ``uncertainty`` / ``pipeline``.
"""

import argparse

from konfai_apps.cli import build_app_cli

IMPACT_SYNTH_KONFAI_REPO = "VBoussot/ImpactSynth"


def _add_selection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model",
        help="Which synthesis model to use (determines what is predicted). "
        "An unknown name is reported when the app is resolved.",
    )


def _add_infer_knobs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ensemble", type=int, default=0, help="Size of model ensemble.")
    parser.add_argument("--tta", type=int, default=0, help="Number of Test-Time Augmentations.")
    parser.add_argument(
        "--mc", type=int, default=0, help="Monte Carlo dropout: not implemented, any value but 0 is refused."
    )


main = build_app_cli(
    "impact-synth-konfai",
    "ImpactSynth (KonfAI app wrapper): whole-body synthetic CT from MR/CBCT.",
    resolve_app=lambda args: f"{IMPACT_SYNTH_KONFAI_REPO}:{args.model}",
    repo=IMPACT_SYNTH_KONFAI_REPO,
    add_selection=_add_selection,
    add_infer_knobs=_add_infer_knobs,
    resolve_infer=lambda args: {"ensemble": args.ensemble, "ensemble_models": [], "tta": args.tta, "mc": args.mc},
    infer_command="synthesize",
)


if __name__ == "__main__":
    main()
