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

"""Where the models a config names are read on the Hugging Face Hub. Without torch: ``konfai-apps show`` reads it."""

#: The Hugging Face repository of the IMPACT feature models and of their registry, ``models.json``.
MODELS_REPO = "VBoussot/impact-torchscript-models"

#: The models and their registry are read at this revision of ``MODELS_REPO``, so a re-export on the Hub cannot change
#: a result silently. A ref names another revision with ``repo@revision:path``.
MODELS_REVISION = "d67725f812b622d345ed83b835fb508f063dee67"


def split_model_ref(ref: str) -> tuple[str, str | None, str]:
    """``repo[@revision]:path`` -> ``(repo, revision, path)``, the revision defaulting to ``MODELS_REVISION`` for
    ``MODELS_REPO`` and to the repository's own default (``None``) for another."""
    repo, filename = ref.split(":", 1)
    repo, _, revision = repo.partition("@")
    return repo, revision or (MODELS_REVISION if repo == MODELS_REPO else None), filename
