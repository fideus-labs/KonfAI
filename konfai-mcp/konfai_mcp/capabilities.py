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

"""Pull-knowledge primitives: what KonfAI can do, and the schema of a workflow config.

These are deliberately *thin* and *generated*, not prose duplicated from the docs:

* ``describe_konfai_capabilities`` is a hub that points the agent at the right tools/resources
  (and at the documentation) instead of re-encoding KonfAI's rules.
* ``describe_config_schema`` returns a block of the JSON Schema ``konfai.config_schema`` builds from the
  constructors, the one a config is validated against.

The intent is the right abstraction level: give the agent capabilities + a schema to reason
about, not a step-by-step workflow to execute.
"""

from __future__ import annotations

from typing import Any

from konfai_mcp.catalog import COMPONENT_KINDS
from konfai_mcp.workflows import WORKFLOW_SPECS


def describe_konfai_capabilities() -> dict[str, Any]:
    """A capability overview that routes the agent to the right primitives (not a workflow script)."""
    return {
        "summary": (
            "KonfAI is a declarative YAML deep-learning framework for medical imaging: every component "
            "(model, data pipeline, losses/metrics, optimizer/schedulers, augmentations, transforms, and the "
            "train/predict/evaluate workflow) is described in YAML and mapped to Python objects by a reflection "
            "engine. You compose a solution; KonfAI instantiates it. The config doubles as a reproducible record."
        ),
        "canonical_reference": "https://konfai.readthedocs.io",
        "workflows": {
            "train": "Config.yml (Trainer:) -> run_train",
            "prediction": "Prediction.yml (Predictor:) -> run_prediction",
            "evaluation": "Evaluation.yml (Evaluator:) -> run_evaluation",
            "transform": "Transform.yml (Transformer:) -> run_transform (dataset preparation: reads, transforms, writes)",
            "schema_tool": "describe_config_schema(workflow)",
        },
        "components": {
            "kinds": list(COMPONENT_KINDS),
            "discover": "list_components(kind)",
            "inspect": "inspect_object_signature(classpath)",
        },
        "extension_model": {
            "principle": "Subclass a base, reference it by classpath in YAML: no core edits.",
            "describe": "describe_extension_points(kind)",
            "external_libraries": "Reference an installed library class directly via `package.module:Class` "
            "(e.g. monai.losses:DiceLoss); vet it first with check_component.",
        },
        "apps": {
            "principle": "When the user wants a RESULT, check published apps FIRST: cheapest fit wins: "
            "use an app as-is, else fine-tune one, else train from scratch.",
            "use_dont_train": "list_apps -> describe_app(parameters=True) -> run_app (action infer or pipeline) "
            "(runs the app as published); fetch_app copies it into the session when it must be MODIFIED first",
            "fine_tune": "fine_tune_app (one call: weights-only warm start on the user's dataset -> runnable "
            "bundle), or fetch_app -> run_resume(weights_only=True) for full control (custom losses, config "
            "surgery)",
            "resume": "run_resume (true RESUME of an interrupted session training: optimizer/epoch restored)",
            "package": "package_app_from_session / fetch_app(path=...) (turn a trained session or tuned app into a bundle)",
        },
        "modeling_modes": "2D / 2.5D (extend_slice>0, patch_size[0]==1) / 3D, set via the Patch block.",
        "advanced": [
            "patch-based learning + overlap-blended reassembly",
            "test-time augmentation (TTA) and model ensembling (Predictor.outputs_dataset / combine)",
            "deep supervision / multi-head / intermediate-feature losses via named module outputs (outputs_criterions)",
            "multi-model setups (GAN, teacher-student): requires a Network subclass, not a black-box wrap",
        ],
        "safe_actions": [
            "inspect_dataset, list_components, describe_config_schema, describe_extension_points",
            "write_workflow_config / write_session_file (authoring)",
            "check_config at level 'review' and check_component without a kind (static, nothing imported)",
            "read_live_metrics, leaderboard, summarize_session without include_validation",
        ],
        "risky_actions_prefer_human_confirmation": [
            "run_train / run_prediction / run_evaluation (commits GPU/compute)",
            "executing agent-authored or downloaded Python: check_component with a kind, check_config past 'review', "
            "inspect_object_signature, describe_model_outputs, describe_app with parameters, summarize_session with "
            "include_validation (each imports or builds workspace or app code in a subprocess, not a sandbox)",
            "adding an external dependency or accepting its license",
            "selecting the final model / preparing a submission",
            "destructive dataset operations (move/overwrite)",
        ],
        "next_actions": [
            "list_apps",
            "inspect_dataset",
            "describe_config_schema",
            "list_components",
            "describe_extension_points",
        ],
    }


def _block(value: dict[str, Any], definitions: dict[str, Any]) -> dict[str, Any]:
    """The block a value's schema describes: its reference followed and its first spelling taken, the others being
    ``None`` and, for a chain, the list form."""
    while "$ref" in value or "anyOf" in value:
        value = definitions[value["$ref"].removeprefix("#/definitions/")] if "$ref" in value else value["anyOf"][0]
    return value


def describe_config_schema(workflow: str, path: str | None = None) -> dict[str, Any]:
    """One block of a workflow config's schema as ``konfai.config_schema`` builds it; ``path`` names the YAML keys
    below the root key."""
    from konfai.config_schema import config_schema

    canonical = workflow.strip().lower()
    if canonical not in WORKFLOW_SPECS:
        raise ValueError(f"Unknown workflow '{workflow}'. Expected one of: {', '.join(WORKFLOW_SPECS)}.")
    spec = WORKFLOW_SPECS[canonical]
    schema = config_schema(spec.config_file)
    yaml_path = [spec.root_key, *(key for key in (path or "").split(".") if key)]
    block = schema
    for depth, key in enumerate(yaml_path):
        keys, other = block.get("properties", {}), block.get("additionalProperties")
        if key not in keys and not isinstance(other, dict):
            raise ValueError(
                f"No key '{key}' under {'.'.join(yaml_path[:depth])}. Keys here: {', '.join(sorted(keys)) or 'none'}."
            )
        # A block that takes other keys holds names its author chooses: a group, a network, a module:Class.
        block = _block(keys.get(key, other), schema["definitions"])
    return {
        "workflow": canonical,
        "yaml_path": yaml_path,
        "schema": block,
        "reference_hint": (
            f"The JSON Schema of {'.'.join(yaml_path)}, the one check_config validates against: 'properties' holds "
            "the literal keys to write, each with its type and default, 'required' those a config cannot leave out. "
            "A '$ref' is a nested block: read it by adding its key to path ('Dataset.Patch'); a name the config "
            "chooses (a group, a network) is a key too."
        ),
        "next_actions": [
            "describe_config_schema",
            "inspect_object_signature",
            "list_components",
            "write_workflow_config",
        ],
    }
