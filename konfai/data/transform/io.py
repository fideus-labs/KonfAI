# Copyright (c) 2025-2026 Valentin Boussot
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


"""Writing what passes through a chain to a dataset."""

import torch

from konfai.data.transform.base import LocalityKind, PatchLocality, Transform
from konfai.utils.dataset import Attribute, Dataset
from konfai.utils.errors import TransformError
from konfai.utils.utils import split_path_spec


class Save(Transform):
    """Write the chain's state here, and become a source boundary.

    ``scale_factors`` writes an OME-NGFF pyramid instead of a single level: ``[4]`` adds a level 1 at
    a quarter of the extent per axis, ``[4, 4]`` a level 2 at a sixteenth, ``auto`` halves each entry's grid down to
    about 256 voxels along its longest axis. A pyramid is indexed by
    position (``:omezarr@1`` is the second entry), 0 finest. ``downsample_method`` names how the
    coarse levels are derived, each from the one above it over aligned windows of the factor. Left
    unnamed, a label dtype (uint8, int64, bool) takes the majority of each window, the smallest value
    on a tie, and every other dtype takes the block mean ``DASK_BIN_SHRINK``, not ngff-zarr's own
    ``ITKWASM_GAUSSIAN``.
    """

    working_multiple = 0.0

    alters_values = False

    def __init__(
        self,
        dataset: str | None = None,
        group: str | None = None,
        scale_factors: list[int] | str | None = None,
        downsample_method: str | None = None,
    ) -> None:
        super().__init__()
        self.dataset = dataset
        self.group = group
        if scale_factors != "auto" and scale_factors and any(int(factor) < 2 for factor in scale_factors):
            raise TransformError(
                f"'{type(self).__name__}' was given a scale factor below 2 in {list(scale_factors)}.",
                "A pyramid level shrinks its parent, so each factor is 2 or more: scale_factors: [4]"
                " writes one extra level at a quarter of the extent per axis.",
            )
        self.scale_factors = (
            [int(factor) for factor in scale_factors]
            if scale_factors and scale_factors != "auto"
            else scale_factors or None
        )
        self.downsample_method = downsample_method
        self._destination: Dataset | None = None

    def patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        # WHOLE_VOLUME by declaration, yet the case may still stream: a Save whose cache exists is a
        # source boundary, and an unsatisfied one with a streamable prefix is materialized slab by slab.
        return PatchLocality(LocalityKind.WHOLE_VOLUME, reason="it cannot write its output region by region here")

    @property
    def spec(self) -> tuple[str, str] | None:
        """``(filename, file_format)`` of the dataset this stage names, ``None`` when it names none."""
        if not self.dataset:
            return None
        filename, _flag, file_format = split_path_spec(self.dataset, default_format="mha")
        return filename, file_format

    @property
    def destination(self) -> Dataset | None:
        """The :class:`Dataset` this stage writes into, ``None`` when it names none. Built once."""
        if self._destination is None and (spec := self.spec) is not None:
            self._destination = Dataset(*spec, self.scale_factors, self.downsample_method)
        return self._destination

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        return tensor


class Write(Save):
    """A :class:`Save` that is a deliverable, not a cache.

    Same boundary semantics, with ``dataset`` mandatory: a bare ``Write:`` fails at config time,
    where a bare ``Save:`` falls back to the manager's own dataset. The TRANSFORM workflow plans,
    resumes and reports on its ``Write`` stages; a ``Save`` between them stays an opportunistic
    milestone.
    """

    working_multiple = 0.0

    def __init__(
        self,
        dataset: str,
        group: str | None = None,
        scale_factors: list[int] | str | None = None,
        downsample_method: str | None = None,
    ) -> None:
        if not dataset or not str(dataset).strip():
            raise TransformError(
                "'Write' needs a destination: its 'dataset' is empty.",
                "Declare where the deliverable lands, e.g. Write: {dataset: ./Out:omezarr}. For an"
                " opportunistic cache next to the source, use 'Save' instead.",
            )
        super().__init__(dataset, group, scale_factors, downsample_method)
