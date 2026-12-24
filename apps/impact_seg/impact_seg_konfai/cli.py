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

"""Command-line wrapper for running IMPACT-Seg through KonfAI Apps.

Exposes the app operations with segmentation vocabulary: ``segment`` / ``eval`` / ``uncertainty`` / ``pipeline``.
"""

import argparse

from konfai_apps.cli import add_member_counts, build_app_cli, member_counts

IMPACT_SEG_KONFAI_REPO = "HCedric/IMPACTSeg"


def _add_selection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model",
        help="Which published IMPACT-Seg model to use. An unknown name is reported when the app is resolved.",
    )


main = build_app_cli(
    "impact-seg-konfai",
    "IMPACT-Seg (KonfAI app wrapper): multimodal segmentation.",
    resolve_app=lambda args: f"{IMPACT_SEG_KONFAI_REPO}:{args.model}",
    repo=IMPACT_SEG_KONFAI_REPO,
    add_selection=_add_selection,
    add_infer_knobs=add_member_counts,
    resolve_infer=member_counts,
    infer_command="segment",
)


if __name__ == "__main__":
    main()
