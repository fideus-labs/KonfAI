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

"""The patch/overlap and storage-format grammar shared by every workflow: patch sizing and overlap
resolution, the supported-extension and ``path:spec`` vocabulary, and the classpath importer."""

import difflib
import importlib
import itertools
import os
import pkgutil
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from math import ceil, prod, ulp
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import numpy as np

from konfai.utils import uri
from konfai.utils.errors import ConfigError, DatasetManagerError


def owned_destination(path: Path) -> Path:
    """``path`` as a destination an export or a bundle's update writes: nothing, or a regular file of its own under
    the name asked. A directory, a link, a file shared with another path (a hard link), or one its folder names in
    another case (one file on a file system telling no case apart) would be written into or through: refused by
    name."""
    held = "a link" if path.is_symlink() else "a directory" if path.is_dir() else None
    if held is None and path.exists() and (not path.is_file() or path.stat().st_nlink > 1):
        held = "shared with another path" if path.is_file() else "no regular file"
    if held is None and path.parent.is_dir():
        named = path.name.lower()
        twin = next((entry for entry in os.listdir(path.parent) if entry != path.name and entry.lower() == named), None)
        held = None if twin is None else f"named '{twin}' in another case"
    if held is not None:
        raise ConfigError(
            f"'{path}' is {held}, which the write would go into or through.", "Remove it, then run again."
        )
    return path


def published_checkpoint(name: str) -> str:
    """The file an app publishes its checkpoint ``name`` as, beside its app.json: a run's ``.pt`` as ``.safetensors``
    weights, any other as it is named."""
    return name.removesuffix(".pt") + ".safetensors" if name.endswith(".pt") else name


def env_flag(name: str, default: bool) -> bool:
    """A ``KONFAI_*`` switch: ``0``/``false`` is off, anything else set is on, unset is ``default``."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() not in ("0", "false")


@contextmanager
def environment_variable(name: str, value: str) -> Iterator[None]:
    """The environment variable ``name`` set to ``value`` for the block, then as it was, set or not."""
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


_OCCURRENCE = re.compile(r"#\d+$")


def get_module(classpath: str, default_classpath: str) -> tuple[ModuleType, str]:
    """Import the module a classpath names and return it with the name to take from it.

    A ``:`` separates the module from the name: everything before the last one is the module, so
    ``torch:nn:L1Loss`` and ``torch.nn:L1Loss`` name the same class. Without one the name comes from the
    kind's own package, dots leading into its subpackages (``segmentation.UNet.UNet``)."""
    # A repeated stage is keyed by occurrence (`Clip#2`): the suffix is the stage's identity in the
    # config, not part of the class it names.
    classpath = classpath.rsplit("#", 1)[0] if _OCCURRENCE.search(classpath) else classpath
    if len(classpath.split(":")) > 1:
        module_name = ".".join(classpath.split(":")[:-1])
        name = classpath.split(":")[-1]
    else:
        *submodules, name = classpath.split(".")
        module_name = ".".join([default_classpath, *submodules])
    with environment_variable("KONFAI_CONFIG_MODE", "Import"):
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            # Only the classpath's own module or a package above it: a dependency it imports keeps its own error.
            if error.name is None or not f"{module_name}.".startswith(f"{error.name}."):
                raise
            missing = "which does not exist" if error.name == module_name else f"and there is no package '{error.name}'"
            raise ConfigError(
                f"Classpath '{classpath}' names module '{module_name}', {missing}{_closest_submodules(error.name)}.",
                f"A bare name resolves in '{default_classpath}'; 'module:Class' imports any module on the path.",
            ) from error
    return module, name


def closest(name: str, candidates: list[str]) -> str:
    close = difflib.get_close_matches(name, candidates, n=3)
    return f" (closest: {', '.join(repr(match) for match in close)})" if close else ""


def _closest_submodules(missing: str) -> str:
    """The modules beside ``missing`` in its package closest to its last component; empty at the top level."""
    package_name, _, leaf = missing.rpartition(".")
    package = importlib.import_module(package_name) if package_name else None
    paths = getattr(package, "__path__", None)
    return closest(leaf, [module.name for module in pkgutil.iter_modules(paths)]) if paths else ""


def module_attribute(module: ModuleType, name: str) -> Any:
    """``getattr(module, name)`` for the name a classpath gave: one the module does not hold is a
    ConfigError naming the closest ones."""
    try:
        return getattr(module, name)
    except AttributeError:
        public = [attribute for attribute in dir(module) if not attribute.startswith("_")]
        raise ConfigError(
            f"Module '{module.__name__}' has no '{name}'{closest(name, public)}.",
            "Check the class name the classpath ends with.",
        ) from None


def best_sweep_axis(patch_size: list[int], shape: list[int]) -> int:
    """The axis whose reassembly window is smallest: the window holds ``min(patch, extent)`` rows of the
    swept axis across the whole of every other, costing ``min(patch_d, extent_d) x prod(extent_e != d)``.
    A free axis (patch 0) spans the extent, so it falls out of the min on its own."""

    def window(axis: int) -> int:
        rows = min(patch_size[axis] or shape[axis], shape[axis])
        return rows * prod(extent for dim, extent in enumerate(shape) if dim != axis)

    return min(range(len(shape)), key=window)


def _sweep_first(slices: list[list[slice]], sweep_axis: int) -> list[tuple[slice, ...]]:
    """The patch grid, emitted with ``sweep_axis`` outermost and each tuple back in array order.
    The order is the contract between the read and the write: given different axes, reassembly hands
    out regions that are not final."""
    order = [sweep_axis, *(dim for dim in range(len(slices)) if dim != sweep_axis)]
    back = [order.index(dim) for dim in range(len(slices))]
    return [tuple(chunk[position] for position in back) for chunk in itertools.product(*(slices[d] for d in order))]


#: Default overlap on tiled axes when a free-axis patch does not say otherwise: 20 % of the patch.
DEFAULT_OVERLAP_FRACTION = 0.2

OverlapSpec = int | float | str | list[int | float | str] | None

#: Where the windows of an axis sit (``Patch.placement``): ``pad`` on the stride, the last one cut at the volume's end
#: and padded; ``end`` on the step truncated to a whole pixel, the last one moved back to end on the last pixel;
#: ``spread`` the fewest windows the unrounded step covers the axis with, evenly from the first pixel to the last.
Placement = Literal["pad", "end", "spread"]


def concretize_patch_size(
    patch_size: list[int] | None,
    shape: list[int] | tuple[int, ...],
    multiple: list[int] | None = None,
) -> list[int]:
    """Resolve the per-axis patch convention onto a concrete shape: ``0`` = free axis -> full extent.

    ``[0,0,0]`` (or ``None``) is the whole volume, ``[]`` the whole case whatever its axes; ``[1,0,0]`` is a full 2D
    slice; a positive entry
    passes through, clamped to the extent. ``multiple`` (the model's ``downsampling_factor``) rounds a
    free axis UP to a valid input size (122 -> 128 for a factor 16); the rounded size may exceed the
    extent, where ``pad_to_patch`` fills it and the accumulator crops it back. A factor shorter than the
    patch rank aligns to the TRAILING axes (a 2D model in a ``[1,0,0]`` regime constrains Y and X).
    """
    if patch_size is None:
        return list(shape)
    if not patch_size:
        patch_size = [0] * len(shape)
    if len(shape) != len(patch_size):
        raise DatasetManagerError(
            f"Dimension mismatch: 'patch_size' has {len(patch_size)} dimensions, but 'shape' has {len(shape)}.",
            f"patch_size: {patch_size}",
            f"shape: {shape}",
            "Both must have the same number of dimensions (e.g., 3D patch for 3D volume).",
        )

    def resolve(d: int, p: int) -> int:
        if p != 0:
            return min(int(p), int(shape[d]))
        return free_axis_extent(int(shape[d]), multiple, d, len(patch_size))

    return [resolve(d, p) for d, p in enumerate(patch_size)]


def free_axis_extent(extent: int, multiple: list[int] | None, axis: int, rank: int) -> int:
    """The window of a free axis: ``extent`` rounded up to its :func:`free_axis_rounding`."""
    m = free_axis_rounding(multiple, axis, rank)
    return (extent + m - 1) // m * m


def free_axis_rounding(multiple: list[int] | None, axis: int, rank: int) -> int:
    """The rounding factor a free axis at spatial index ``axis`` (of ``rank`` axes) takes from the model's
    per-axis ``multiple``, trailing-aligned: a 2D ``[fy, fx]`` in a 3-axis patch leaves Z at 1."""
    if multiple is None:
        return 1
    aligned = axis - (rank - len(multiple))
    return int(multiple[aligned]) if 0 <= aligned < len(multiple) else 1


def size_free_axes(
    template: list[int] | None,
    worst: list[int] | None,
    multiple: list[int] | None,
) -> list[int] | None:
    """The up-front concrete patch for a free (``0``) axis config: the worst case with each free axis
    rounded up to the model's ``multiple``, so the first attempt is a valid model input. ``None`` when
    there is nothing to size: no free axis, unknown worst case, or free extents already valid."""
    if template is None or worst is None:
        return None
    sized = concretize_patch_size(template, worst, multiple)
    return sized if sized != concretize_patch_size(template, worst) else None


def resolve_overlap(
    overlap: OverlapSpec, patch_size: list[int], shape: list[int] | tuple[int, ...], step: bool = False
) -> list[Any]:
    """Resolve an overlap spec into per-axis pixels for a CONCRETE ``patch_size``.

    Accepted forms: ``None`` -> ``DEFAULT_OVERLAP_FRACTION`` of the patch per axis; an ``int`` ->
    absolute pixels on every axis; a ``float`` in [0,1[ or a ``"20%"`` string -> that fraction of the
    patch; a per-axis list mixing those forms. An axis that is not tiled resolves to 0. ``step`` returns
    the unrounded step between windows instead, a fraction's ``patch * (1 - fraction)``, which the ``end`` and
    ``spread`` placements walk.
    """

    def one(spec: int | float | str) -> int | float:
        if isinstance(spec, str):
            text = spec.strip()
            if not text.endswith("%"):
                raise ConfigError(f"overlap: '{spec}' is not a percentage; use e.g. '20%', a pixel int or a fraction.")
            try:
                spec = float(text[:-1]) / 100.0
            except ValueError:
                raise ConfigError(f"overlap: '{spec}' is not a numeric percentage; use e.g. '20%'.") from None
        if isinstance(spec, float):
            if not 0.0 <= spec < 1.0:
                raise ConfigError(f"overlap: fraction {spec} must be in [0, 1[.")
            return spec
        if spec < 0:
            raise ConfigError(f"overlap: {spec} must be >= 0 pixels.")
        return int(spec)

    if overlap is None:
        overlap = DEFAULT_OVERLAP_FRACTION
    specs: list[int | float | str] = (
        list(overlap) if isinstance(overlap, list) else [overlap] * len(patch_size)  # scalar broadcast
    )
    if len(specs) != len(patch_size):
        raise ConfigError(f"overlap: {len(specs)} entries for {len(patch_size)} axes; give one per axis or a scalar.")
    resolved: list[Any] = []
    for spec, size, extent in zip(specs, patch_size, shape, strict=True):
        # No overlap on an axis that is not tiled (one patch spans it) nor on a length-1 patch axis.
        fraction = one(spec) if 1 < size < extent else 0
        voxels = int(size * fraction) if isinstance(fraction, float) else fraction
        if voxels >= size:
            raise ConfigError(f"overlap: {voxels} pixels must be smaller than the patch size {size}.")
        if step:
            resolved.append(size * (1 - fraction) if isinstance(fraction, float) else size - voxels)
        else:
            resolved.append(voxels)
    return resolved


#: Fraction of the budget the sized patch may use; the rest absorbs intermediates the estimate misses.
PATCH_BUDGET_SAFETY_FRACTION = 0.8


def resolve_patch(
    patch_size: list[int] | None,
    shape: list[int] | tuple[int, ...],
    channels: int,
    dtype_bytes: int,
    budget_bytes: float | None,
    resident_images: int = 1,
    intermediate_factor: float = 1.0,
    snap: list[int] | None = None,
) -> list[int]:
    """Size the free axes of ``patch_size`` so ONE patch fits ``budget_bytes``; fixed axes never move.

    ``0`` entries are free (their max = the volume's extent); positive entries are pinned by the user.
    A patch's footprint is ``(resident_images + intermediate_factor) * voxels * channels * dtype_bytes``,
    ``resident_images`` counted from the config (output + targets + masks). When everything fits, the free
    axes take their full extent; otherwise they shrink ISOTROPICALLY, optionally snapped down to ``snap``
    multiples. ``budget_bytes=None`` disables sizing, and fixed axes alone exceeding the budget is an error.
    """
    concrete = concretize_patch_size(patch_size, shape)
    free = [d for d, p in enumerate(patch_size) if p == 0] if patch_size is not None else list(range(len(concrete)))
    if budget_bytes is None or not free:
        return concrete

    def snapped(axis: int, value: int) -> int:
        if snap is None or snap[axis] <= 1:
            return max(1, value)
        return max(min(snap[axis], int(shape[axis])), (value // snap[axis]) * snap[axis])

    bytes_per_voxel = (resident_images + intermediate_factor) * channels * dtype_bytes
    fixed_voxels = int(np.prod([concrete[d] for d in range(len(concrete)) if d not in free]))
    cap = (budget_bytes * PATCH_BUDGET_SAFETY_FRACTION) / (bytes_per_voxel * fixed_voxels)
    if cap < 1.0:
        raise DatasetManagerError(
            f"The fixed patch axes alone ({fixed_voxels} pixels x {channels} channels) exceed the memory budget.",
            f"budget: {budget_bytes / 2**30:.2f} GiB | bytes/pixel: {bytes_per_voxel:.0f}",
            "Raise the budget, free an axis (0), or pin smaller sizes.",
        )
    free_extents = [int(shape[d]) for d in free]
    if float(np.prod(free_extents)) <= cap:
        return concrete
    ratio = (cap / float(np.prod(free_extents))) ** (1.0 / len(free))
    for d, extent in zip(free, free_extents, strict=True):
        concrete[d] = snapped(d, int(extent * ratio))
    return concrete


def _spread(extent: int, length: int, stride: float) -> list[int]:
    """The ``spread`` window starts on one axis, its step ``stride``: the fewest windows that step covers ``extent``
    with, ``ceil((extent - length) / stride) + 1``, spread evenly from 0 to ``extent - length``, each start rounded as
    numpy rounds (half to even). One window when the axis is no longer than it; a start that rounds onto its
    predecessor's (a step under a pixel) is placed once."""
    if extent <= length:
        return [0]
    # A fractional stride carries float error (10 * (1 - 0.8) is 1.9999999999999996): a quotient a few ulps off
    # an integer is that integer, no window is added for it.
    quotient = (extent - length) / stride
    nearest = round(quotient)
    count = (nearest if abs(quotient - nearest) <= 8 * ulp(quotient) else ceil(quotient)) + 1
    step = (extent - length) / (count - 1)
    return list(dict.fromkeys(round(step * i) for i in range(count)))


def get_patch_slices_from_shape(
    patch_size: list[int],
    shape: list[int],
    overlap_tmp: OverlapSpec,
    multiple: list[int] | None = None,
    declared_free_axis: bool | None = None,
    sweep_axis: int = 0,
    placement: Placement = "pad",
    mirrored: Sequence[int] = (),
) -> list[tuple[slice, ...]]:
    """The patch grid of ``shape``, ordered with ``sweep_axis`` outermost, its windows placed by ``placement``
    (:data:`Placement`), then mirrored along the ``mirrored`` axes."""

    # A free (``0``) axis concretizes to THIS case's extent, rounded up to the model's ``multiple``.
    template = [0] * len(shape) if patch_size is None else patch_size
    # ``declared_free_axis`` carries the original free-axis intent when a restart has already pinned
    # ``patch_size`` to a concrete size. Derived from the template when the caller does not know.
    if declared_free_axis is None:
        declared_free_axis = any(p == 0 for p in template) and not all(p == 0 for p in template)
    patch_size = concretize_patch_size(template, shape, multiple)
    slices: list[list[slice]] = []
    overlap: np.ndarray | list[int]
    if overlap_tmp is None:
        if declared_free_axis or placement != "pad":
            # DEFAULT_OVERLAP_FRACTION of the patch on tiled axes, 0 on untiled ones.
            overlap = np.array(resolve_overlap(None, patch_size, shape), dtype=np.int_)
        else:
            # Fully-fixed patch with no spec: spread the last patch's remainder evenly across each axis.
            size = [np.ceil(a / b) for a, b in zip(shape, patch_size, strict=False)]
            tmp = np.zeros(len(size), dtype=np.int_)
            for i, s in enumerate(size):
                if s > 1:
                    tmp[i] = np.mod(patch_size[i] - np.mod(shape[i], patch_size[i]), patch_size[i]) // (size[i] - 1)
            overlap = tmp
    else:
        # Pixels, a fraction, a "20%" string, or a per-axis list mixing forms.
        overlap = resolve_overlap(overlap_tmp, patch_size, shape)

    for dim in range(len(shape)):
        if overlap[dim] >= patch_size[dim]:
            raise ConfigError(
                f"Overlap must be less than patch size, got overlap={overlap[dim]}",
                f" ≥ patch_size={patch_size[dim]} at dim={dim}",
            )

    # ``end`` and ``spread`` walk a fraction's unrounded step: ``end`` truncates it, ``spread`` counts windows on it.
    steps = resolve_overlap(overlap_tmp, patch_size, shape, step=True) if placement != "pad" else []
    for dim in range(len(shape)):
        slices.append([])
        if placement == "spread":
            length, extent = patch_size[dim], shape[dim]
            slices[dim] = [slice(start, min(start + length, extent)) for start in _spread(extent, length, steps[dim])]
            continue
        stride = max(int(steps[dim]), 1) if placement == "end" else patch_size[dim] - overlap[dim]
        index = 0
        while True:
            start = stride * index

            end = start + patch_size[dim]
            if end >= shape[dim]:
                if placement == "end":
                    start = max(shape[dim] - patch_size[dim], 0)
                end = shape[dim]
                slices[dim].append(slice(start, end))
                break
            slices[dim].append(slice(start, end))
            index += 1
    for dim in mirrored:
        slices[dim] = [slice(shape[dim] - s.stop, shape[dim] - s.start) for s in reversed(slices[dim])]

    return _sweep_first(slices, sweep_axis)


# Suffixes an entry can carry on disk: probed next to a case, and matched against a path.
SUPPORTED_EXTENSIONS = [
    "mha",
    "mhd",  # MetaImage
    "nii",
    "nii.gz",  # NIfTI
    "nrrd",  # NRRD
    "gipl",
    "gipl.gz",  # GIPL
    "hdr",
    "img",  # Analyze
    "dcm",  # DICOM (if GDCM enabled)
    "dicom",  # DICOM series directory backend
    "omezarr",
    "ome-zarr",
    "ome_zarr",
    "zarr",  # OME-NGFF directory backend and accepted aliases
    "tif",
    "tiff",  # TIFF
    "png",
    "jpg",
    "jpeg",
    "bmp",  # 2D formats
    "h5",
    "itk.txt",
    "fcsv",
    "xml",
    "vtk",
    "npy",
]

# The formats whose compression lives inside the file, where NIfTI and GIPL gzip the file itself: a
# '.gz' on their token (':mha.gz') writes them compressed under their own suffix, `<group>.mha`.
COMPRESSED_IN_FILE = ("mha", "mhd", "nrrd", "tif", "tiff")

# Backend tokens that are not suffixes: an ':itktransform' entry is one ITK transform file written as
# `<group>.h5`, a ':mha.gz' entry as `<group>.mha`. Legal wherever a format is declared and never
# probed on disk.
SUPPORTED_BACKEND_FORMATS = ["itktransform", "memory", *(f"{extension}.gz" for extension in COMPRESSED_IN_FILE)]

# Everything a `path[:flag]:format` spec may name.
SUPPORTED_FORMATS = [*SUPPORTED_EXTENSIONS, *SUPPORTED_BACKEND_FORMATS]

# Every spelling of an OME-Zarr store, plus the compound `.ome.zarr` no single token covers.
# Longest first, so `.ome.zarr` wins over its `.zarr` tail wherever a name is matched or stripped.
STORE_FORMS = (".ome.zarr", ".ome-zarr", ".ome_zarr", ".omezarr", ".zarr")

# Longest first, so a compound extension wins over its tail: `.ome.zarr` over `.zarr`.
_STORAGE_FORMS = sorted(
    {f".{extension}" for extension in SUPPORTED_EXTENSIONS}.union(STORE_FORMS), key=len, reverse=True
)


def is_dicom_file(path: Path) -> bool:
    """Whether a file carries the DICOM Part-10 magic: ``DICM`` at offset 128. A series is commonly
    exported with no extension at all, so the magic is what identifies it."""
    try:
        with open(path, "rb") as file:
            return file.read(132)[128:132] == b"DICM"
    except OSError:
        return False


def storage_form(path: Path) -> str:
    """The extension KonfAI resolves ``path`` under, spelled as the path spells it.

    NOT ``"".join(path.suffixes)``: a dot in the STEM belongs to the name, not to the format, so
    ``patient.v2.mha`` is a MetaImage and ``CT.contrast.nii.gz`` a gzipped NIfTI. Matched from the right,
    longest first. A file whose end matches nothing keeps its last suffix; a directory that carries none
    (a DICOM series) has no form at all.
    """
    name = path.name
    lowered = name.lower()
    for form in _STORAGE_FORMS:
        if lowered.endswith(form):
            return name[len(name) - len(form) :]
    return "" if path.is_dir() else path.suffix


#: The files at the root of a zarr store (v3, then v2): what tells a store from a plain directory.
ZARR_METADATA = ("zarr.json", ".zgroup", ".zattrs")


def is_store_name(name: str) -> bool:
    """Whether ``name`` is spelled as an OME-Zarr store, by its extension alone: no disk is probed."""
    return name.lower().endswith(STORE_FORMS)


def directory_volume_form(path: Path) -> str | None:
    """The form a directory that is ITSELF one volume is read under, or ``None`` for a plain one.

    ``.ome.zarr``/``.zarr`` for an OME-Zarr store, ``""`` for a DICOM series, ``None`` for a
    directory holding separate per-case files.
    """
    if not path.is_dir():
        return None
    form = storage_form(path)
    if form.lower() in STORE_FORMS:
        return form
    with os.scandir(path) as listing:
        return listed_volume_form(list(listing))


def listed_volume_form(entries: list[os.DirEntry], sniffed: int | None = None) -> str | None:
    """:func:`directory_volume_form` of a directory not named as a store, from its listing: every file is
    read for the DICOM magic, or the first ``sniffed`` of them by name."""
    entries = sorted(entries, key=lambda entry: entry.name)
    if {entry.name for entry in entries} & set(ZARR_METADATA):
        return ".ome.zarr"
    # A series holds hundreds of files: they are told apart by the listing, not by a stat or a Path each.
    files = [entry for entry in entries if is_file_entry(entry)]
    suffixes = (entry.name.lower().rpartition(".") for entry in files)
    if any(stem and extension in ("dcm", "dicom") for stem, _, extension in suffixes):
        return ""
    # A non-DICOM file may sort first, so probe more than the first one; hidden files (macOS "._" twins
    # sort before the slices they shadow) are read last.
    sniffed_files = sorted(files, key=lambda entry: entry.name.startswith("."))[:sniffed]
    return "" if any(is_dicom_file(Path(entry.path)) for entry in sniffed_files) else None


def is_dir_entry(entry: os.DirEntry) -> bool:
    """``Path.is_dir`` for a listing entry, read off the listing unless the entry is a link: a link is
    followed, and one that cannot be followed is no directory."""
    try:
        return entry.is_dir()
    except OSError:
        return False


def is_file_entry(entry: os.DirEntry) -> bool:
    """``Path.is_file`` for a listing entry, as :func:`is_dir_entry` answers ``Path.is_dir``."""
    try:
        return entry.is_file()
    except OSError:
        return False


def format_token(form: str, *, directory: bool = False) -> str:
    """The dataset backend token a storage form is read and written through.

    ``directory`` says the entry is a directory volume, where the absence of a form means a DICOM
    series rather than the default file format.
    """
    lowered = form.lower()
    if lowered in STORE_FORMS:
        return "omezarr"
    if not lowered:
        return "dicom" if directory else "mha"
    return lowered.lstrip(".")


def path_format_token(path: Path) -> str:
    """The dataset backend token ``path`` is read and written through, as it sits on disk."""
    if path.is_dir():
        volume = directory_volume_form(path)
        if volume is not None:
            return format_token(volume, directory=True)
    return format_token(storage_form(path))


_WINDOWS_ABSOLUTE_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")


def is_windows_absolute_path(path: str) -> bool:
    """Return whether *path* looks like a Windows absolute path."""
    return bool(_WINDOWS_ABSOLUTE_PATH_RE.match(path))


def split_format_level(file_format: str) -> tuple[str, int]:
    """Split an optional pyramid-level suffix from a format token: ``omezarr@2`` selects OME-Zarr
    pyramid level 2 (coarser). Returns ``(base_format, level)``, level 0 without an ``@<int>`` suffix."""
    base, separator, level = file_format.rpartition("@")
    if separator and level.isdigit():
        return base, int(level)
    return file_format, 0


#: The flags a dataset spec may carry between its path and its format: ``a`` appends the source, ``i``
#: reads it without appending.
DATASET_FLAGS = frozenset({"a", "i"})


def split_path_spec(
    value: str,
    *,
    default_format: str = "mha",
    allowed_flags: set[str] | frozenset[str] | None = None,
    supported_formats: list[str] | None = None,
) -> tuple[str, str | None, str]:
    """Split a KonfAI ``path[:flag]:format`` spec over a path holding colons of its own.

    Accepted spellings: ``./Dataset``, ``./Dataset:mha``, ``./Dataset:a:mha``,
    ``C:\\Data\\Dataset:a:mha``, ``s3://bucket/cohort:omezarr@2``. A URI's scheme comes off before the
    split and goes back on after it, and so does a Windows drive, so neither is read as a flag or as a
    format.
    """
    root, spec = uri.split_scheme(value)
    if not root and is_windows_absolute_path(spec):
        root, spec = spec[:2], spec[2:]
    path, flag, file_format = _split_spec(spec, default_format, allowed_flags, supported_formats)
    return root + path, flag, file_format


def _split_spec(
    value: str,
    default_format: str,
    allowed_flags: set[str] | frozenset[str] | None,
    supported_formats: list[str] | None,
) -> tuple[str, str | None, str]:
    """The spec grammar itself, on a path that carries no scheme nor drive: parsed from the right."""
    formats = SUPPORTED_FORMATS if supported_formats is None else supported_formats
    parts = value.rsplit(":", 2)

    if len(parts) == 1:
        return value, None, default_format

    if len(parts) == 2:
        return parts[0], None, parts[1]

    path, middle, file_format = parts
    if split_format_level(file_format)[0] in formats:
        if allowed_flags is not None and middle in allowed_flags:
            return path, middle, file_format
        return f"{path}:{middle}", None, file_format

    return path, middle, file_format


def get_statistic(values: list[float], direction: str | None = None) -> dict[str, float]:
    """Max, min, std, quartiles, mean and count of the non-NaN ``values``: all NaN when there is none. With the
    metric's ``direction`` (``max``: higher is better), ``worst30`` too: the mean of its worst 30 % of values
    (at least one), the robustness Learn2Reg reports as DSC30 and TRE30: a method that fails some cases shows
    there and not in the mean."""
    array = np.asarray(values, dtype=float)
    count = int(np.count_nonzero(~np.isnan(array)))
    keys = ("max", "min", "std", "25pc", "50pc", "75pc", "mean", *(("worst30",) if direction else ()))
    if count == 0:
        return dict.fromkeys(keys, np.nan) | {"count": 0.0}
    statistics = {
        "max": float(np.nanmax(array)),
        "min": float(np.nanmin(array)),
        "std": float(np.nanstd(array)),
        "25pc": float(np.nanpercentile(array, 25)),
        "50pc": float(np.nanpercentile(array, 50)),
        "75pc": float(np.nanpercentile(array, 75)),
        "mean": float(np.nanmean(array)),
        "count": float(count),
    }
    if direction:
        ordered = np.sort(array[~np.isnan(array)])
        worst = ordered[: ceil(0.3 * count)] if direction == "max" else ordered[-ceil(0.3 * count) :]
        statistics["worst30"] = float(worst.mean())
    return statistics
