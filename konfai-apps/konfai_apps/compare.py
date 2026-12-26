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

"""``konfai-apps compare OUTPUT EXPECTED``: does an app write what the authors' own code writes?

EXPECTED is the output of the method an app ports, run outside KonfAI on the same case, at the same version and
settings. The two files are compared as they were written, on one grid, by what they hold:

- **labels**: the share of pixels apart, and the Dice of every structure over ``LARGE`` pixels: a small share apart can
  hide one structure lost or swapped;
- **instances**: the same, each instance of OUTPUT first renumbered as the one of EXPECTED it overlaps most;
- **image**: the L2 distance relative to EXPECTED;
- **field**: the 99th percentile of the distance between the two vectors, in the field's unit (mm).

A method that does not repeat itself is held to its own spread: ``--again`` gives its output from a second run, and the
limit is the larger of ``LIMITS`` and twice the distance between its two runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .check import _read
from .errors import AppRepositoryError
from .options import absolute_path

#: The largest distance between an output and what it must reproduce: a share of pixels, a relative L2, mm.
LIMITS = {"labels": 1e-3, "instances": 1e-3, "image": 1e-3, "field": 0.1}
LARGE = 1000  #: pixels: a structure this large whose Dice drops is a step that differs, not a tie at a boundary
LEAST_DICE = 0.98


def kind_of(data: np.ndarray) -> str:
    """What an output holds, by its type: integers are labels, floats with one component an axis a field."""
    if np.issubdtype(data.dtype, np.integer):
        return "labels"
    return "field" if data.shape[0] == data.ndim - 1 and data.shape[0] > 1 else "image"


def matched(ours: np.ndarray, theirs: np.ndarray) -> np.ndarray:
    """``ours`` with each instance renumbered as the instance of ``theirs`` it overlaps most (the largest overlaps
    first, each taken once); one that matches none takes a number ``theirs`` does not use."""
    ids, inverse = np.unique(ours, return_inverse=True)
    both = (ours > 0) & (theirs > 0)
    pairs, counts = np.unique(np.stack([ours[both], theirs[both]]), axis=1, return_counts=True)
    renumbered, taken = {0: 0}, set()
    for own, other in pairs[:, np.argsort(-counts, kind="stable")].T.tolist():
        if own not in renumbered and other not in taken:
            renumbered[own] = other
            taken.add(other)
    spare = int(theirs.max(initial=0)) + 1
    numbers = [renumbered.get(own, spare + index) for index, own in enumerate(ids.tolist())]
    return np.array(numbers)[inverse].reshape(ours.shape)


def _sizes(labels: np.ndarray) -> dict[int, int]:
    values, counts = np.unique(labels, return_counts=True)
    return dict(zip(values.tolist(), counts.tolist(), strict=True))


def distance(ours: np.ndarray, theirs: np.ndarray, kind: str) -> tuple[float, str, str]:
    """How far ``ours`` lies from ``theirs`` by the measure of ``kind``, in words, and why they differ whatever that
    distance is, or ""."""
    if kind in ("labels", "instances"):
        a, b = ours.astype(np.int64), theirs.astype(np.int64)
        if not a.any() and not b.any():
            return 0.0, "", "both maps are empty: take a case where the method finds something"
        if kind == "instances":
            a = matched(a, b)
        share = float((a != b).mean())
        size_a, size_b, common = (_sizes(voxels) for voxels in (a, b, a[a == b]))
        dice = {
            label: 2 * common.get(label, 0) / (size_a.get(label, 0) + size_b.get(label, 0))
            for label in size_a.keys() | size_b.keys()
            if label and max(size_a.get(label, 0), size_b.get(label, 0)) >= LARGE
        }
        lost = [f"{label} (Dice {value:.3f})" for label, value in sorted(dice.items()) if value < LEAST_DICE]
        words = f"{share:.3%} of the pixels differ"
        if dice:
            words += f", lowest Dice of a structure over {LARGE} pixels {min(dice.values()):.4f}"
        return share, words, f"structures apart: {', '.join(lost[:10])}" if lost else ""
    difference = ours.astype(np.float64) - theirs.astype(np.float64)
    if kind == "field":
        lengths = np.linalg.norm(difference, axis=0)
        p99 = float(np.percentile(lengths, 99))
        return p99, f"99% of the vectors within {p99:.3g} mm, the furthest {lengths.max():.3g} mm", ""
    relative = float(np.linalg.norm(difference) / (np.linalg.norm(theirs.astype(np.float64)) or 1.0))
    return relative, f"relative L2 {relative:.2g}, largest difference {np.abs(difference).max():.3g}", ""


def compare(output: Path, expected: Path, again: Path | None = None, kind: str | None = None) -> bool:
    """Print how far ``output`` is from ``expected``; whether it is within the limit."""
    from .ensemble import _geometry

    files = [output, expected, *([again] if again else [])]
    for path in files:
        if not path.exists():
            raise AppRepositoryError(f"'{path}' does not exist.")
    (ours, header), (theirs, reference), *second = (_read(absolute_path(path)) for path in files)
    kind = kind or kind_of(ours)
    reference_at = _geometry(reference)
    volumes = [("EXPECTED", theirs, reference), ("OUTPUT", ours, header), *(("--again", *volume) for volume in second)]
    for name, data, attributes in volumes:
        at = _geometry(attributes)
        if data.shape != theirs.shape:
            print(f"FAILED - {name} has the shape {data.shape}, EXPECTED {theirs.shape}")
            return False
        if not np.isfinite(data).all():  # before any distance: a spread measured on them would accept any output
            print(f"FAILED - {name} holds non-finite values")
            return False
        if at is not None and reference_at is not None and not np.allclose(at, reference_at, rtol=1e-4, atol=1e-3):
            print(f"FAILED - {name} and EXPECTED are not on the same grid: origin, spacing or direction differ")
            return False
    apart, words, why = distance(ours, theirs, kind)
    limit = LIMITS[kind]
    if second:
        spread = distance(second[0][0], theirs, kind)[0]
        limit = max(limit, 2 * spread)
        words += f"; the two expected outputs are {spread:.3g} apart"
    passed = apart <= limit < float("inf") and not why  # a spread that overflows accepts nothing
    said = "; ".join(part for part in (f"{kind}: {words}" if words else "", why) if part)
    print(f"{'OK' if passed else 'FAILED'} - {said} (limit {limit:.3g})")
    return passed
