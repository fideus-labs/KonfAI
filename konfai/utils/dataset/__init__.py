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


"""Dataset file abstractions and image conversion utilities for KonfAI.

The storage backends live one per module and are public as ``Dataset.<Backend>``."""

from konfai.utils.dataset.abstract import AbstractFile as AbstractFile
from konfai.utils.dataset.attribute import AFFINE_ATTRIBUTE as AFFINE_ATTRIBUTE
from konfai.utils.dataset.attribute import DENSE_TRANSFORMS_ENV as DENSE_TRANSFORMS_ENV
from konfai.utils.dataset.attribute import DISPLACEMENT_FIELD_ATTRIBUTE as DISPLACEMENT_FIELD_ATTRIBUTE
from konfai.utils.dataset.attribute import TRANSFORM_FILE_ATTRIBUTE as TRANSFORM_FILE_ATTRIBUTE
from konfai.utils.dataset.attribute import Attribute as Attribute
from konfai.utils.dataset.attribute import affine_from_attributes as affine_from_attributes
from konfai.utils.dataset.attribute import affine_to_attribute as affine_to_attribute
from konfai.utils.dataset.attribute import as_affine as as_affine
from konfai.utils.dataset.attribute import as_channel_first as as_channel_first
from konfai.utils.dataset.attribute import data_to_image as data_to_image
from konfai.utils.dataset.attribute import data_to_transform as data_to_transform
from konfai.utils.dataset.attribute import drop_native_form as drop_native_form
from konfai.utils.dataset.attribute import get_infos as get_infos
from konfai.utils.dataset.attribute import image_to_data as image_to_data
from konfai.utils.dataset.attribute import is_an_image as is_an_image
from konfai.utils.dataset.attribute import is_displacement_entry as is_displacement_entry
from konfai.utils.dataset.attribute import ome_zarr_attributes as ome_zarr_attributes
from konfai.utils.dataset.backend import BACKENDS as BACKENDS
from konfai.utils.dataset.core import Dataset as Dataset
from konfai.utils.dataset.core import refuse_shared_single_file as refuse_shared_single_file
from konfai.utils.dataset.h5 import release_read_handles as release_read_handles
from konfai.utils.dataset.landmarks import read_landmarks as read_landmarks
from konfai.utils.dataset.landmarks import write_landmarks as write_landmarks
from konfai.utils.dataset.staging import entry_backend as entry_backend
from konfai.utils.dataset.staging import entry_files as entry_files
from konfai.utils.dataset.staging import is_staging_entry as is_staging_entry
from konfai.utils.dataset.staging import link_entry as link_entry
from konfai.utils.dataset.staging import staged_entry as staged_entry
from konfai.utils.dataset.staging import symlink as symlink
from konfai.utils.dataset.staging import transfer_entry as transfer_entry
from konfai.utils.dataset.statistics import chunk_hull_voxels as chunk_hull_voxels
from konfai.utils.dataset.stream import DataStream as DataStream

__all__ = [
    "AFFINE_ATTRIBUTE",
    "BACKENDS",
    "DENSE_TRANSFORMS_ENV",
    "DISPLACEMENT_FIELD_ATTRIBUTE",
    "TRANSFORM_FILE_ATTRIBUTE",
    "Attribute",
    "DataStream",
    "Dataset",
    "affine_from_attributes",
    "affine_to_attribute",
    "as_affine",
    "as_channel_first",
    "chunk_hull_voxels",
    "data_to_image",
    "data_to_transform",
    "drop_native_form",
    "entry_backend",
    "entry_files",
    "get_infos",
    "image_to_data",
    "is_an_image",
    "is_displacement_entry",
    "is_staging_entry",
    "link_entry",
    "ome_zarr_attributes",
    "read_landmarks",
    "refuse_shared_single_file",
    "release_read_handles",
    "staged_entry",
    "symlink",
    "transfer_entry",
    "write_landmarks",
]
