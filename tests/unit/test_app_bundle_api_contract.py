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

"""Contract test for the ``konfai`` symbols the published apps import.

Their ``model.py`` lives on Hugging Face, outside this CI: a name moved or renamed here stops the app where a user
runs it. From the ``from konfai... import`` lines of the published repositories; add a name when an app uses one more.
"""

import importlib

import pytest

CONTRACT = {
    "konfai.data.geometry": "Grid",
    "konfai.data.patching": "Fold ModelPatch",
    "konfai.data.reduction": "Vote",
    "konfai.data.transform": "Clip Crop InferenceStack LocalityKind PatchLocality Resample Transform TransformInverse",
    "konfai.data.transform.base": "LocalityKind PatchLocality",
    "konfai.data.transform.prompts": "BOX NEGATIVE POSITIVE centre distance_ball interactions on_grid read_prompts",
    "konfai.data.transform.resample": "_DerivedGrid",
    "konfai.metric.measure.base": "Criterion",
    "konfai.models.python.segmentation._nnunet_common": "as_kernel_list build_unet_decoder conv_block_config",
    "konfai.models.python.segmentation.residualencoderunet": "ResidualEncoderUNet",
    "konfai.network": "blocks network",
    "konfai.network.prompted": "Prompts box boxed fits of_image percentiles slabs stored",
    "konfai.predictor": "OutputDataset",
    "konfai.utils.config": "Choices config",
    "konfai.utils.dataset": "Attribute data_to_image",
    "konfai.utils.dataset.attribute": "Attribute data_to_image image_to_data",
    "konfai.utils.errors": "KonfAIError TransformError",
    "konfai.utils.pretrained": "transfer_weights_by_execution_order",
    "konfai.utils.runtime": "save_weights",
    "konfai.utils.runtime.environment": "save_weights",
}


@pytest.mark.parametrize("module, names", CONTRACT.items(), ids=list(CONTRACT))
def test_a_symbol_the_published_apps_import_is_where_they_read_it(module: str, names: str) -> None:
    imported = importlib.import_module(module)
    assert [name for name in names.split() if not hasattr(imported, name)] == []


def test_the_conv_block_of_the_published_nnunet_apps_takes_its_slope_by_position() -> None:
    from konfai.models.python.segmentation._nnunet_common import conv_block_config

    assert conv_block_config(1, 3, True, 1e-2).activation == "LeakyReLU;0.01"
