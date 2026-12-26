# SPDX-License-Identifier: Apache-2.0
"""Where to look: a deterministic survey that hands the model leads, each a region and the reason it stands out.
A lead is not a finding; the model looks at it and judges. Segmentation: label boundaries that run where the image
has no edge, a border that lies off the image's edge all round, an outline that steps from slice to slice,
components unlike their label's main one, cavities a label encloses (its shape alone, no anatomy),
and with a reference the clusters of disagreement. Each kind gives its best lead in turn.
Registration: folded voxels, and blocks where the edges of the warped and fixed images disagree. Synthesis: clusters
of error against the target that are more than a seam along an edge. Volumes are read by blocks; a label map whole
only when it is small, as for the label summary. The figures in a reason rank the lead: they are not measurements."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass

import numpy as np
from konfai.utils.ITK import field_jacobian_determinant
from scipy import ndimage

from .case import Volume
from .measure import fits
from .planes import PLANES, box_to_dict, plane_axis
from .views import Renderer

MAX_LEADS = 8
LARGEST = 512**3  # voxels of a region read whole (a label's window, a map compared with its truth)
BLOCK = 64
CELL_MM = 16.0
SHIFT_MM = 32.0  # the side of a cell in which a displacement is estimated: room for an edge and where it went
REACH_MM = 8.0  # the longest displacement looked for
GAIN = 0.02  # what a displaced overlay must gain in correlation over the overlay in place
WEAK = 0.55  # a boundary voxel is edgeless below this fraction of the label's median boundary edge
OFF_MM = 1.0  # a label's border this far from the image's edge, all round, is a lead
SHARP = 1.7  # ... where that edge stands out this much of what lies across the border
SLIP = 1.5  # voxels: an error at a strong edge of the target counts once a slip of that edge this far cannot explain it
STEP_MM = 0.9  # a label's outline shifting this far sideways from slice to slice, one way then the other, is a lead
ALTERNATES = 0.7  # ... when the shift changes side this often
_FULL = np.ones((3, 3, 3), dtype=bool)
_CROSS = ndimage.generate_binary_structure(3, 1)


@dataclass
class Lead:
    id: str
    kind: str
    box_mm: dict[str, list[float]]
    reason: str
    label: int | None = None  # the label a disagreement with the reference is about

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


#: Kind, region (array order), reason, and the label of a disagreement.
Found = tuple[str, tuple[slice, ...], str] | tuple[str, tuple[slice, ...], str, int]


def survey(renderer: Renderer) -> list[Lead]:
    held = {"registration": 10, "synthesis": 20}.get(renderer.case.task, 0)  # a segmentation is read label by label
    if not fits(renderer.grid.size_zyx, held):
        raise SurveySkipped("a map of the whole image takes more memory than there is")
    find = {"segmentation": _segmentation, "registration": _registration, "synthesis": _synthesis}
    found = find[renderer.case.task](renderer)[:MAX_LEADS]
    return [
        Lead(f"l{n:02d}", kind, box_to_dict(renderer.grid.world_box(region)), *why)
        for n, (kind, region, *why) in enumerate(found, start=1)
    ]


class SurveySkipped(Exception):
    """The survey did not run on this case: then no lead is no evidence."""


def leads_text(leads: list[Lead], active: bool) -> str:
    if not leads:
        return "Leads: the survey found nothing that stands out."
    lines = [
        "Leads, from a deterministic survey of the case: where the result, or its reference, is most likely wrong; "
        "not findings."
        + (" Look at each through a slice of its box (a view zoomed on it) before concluding." if active else "")
    ]
    lines += [f"- {lead.id} {lead.kind}, box {json.dumps(lead.box_mm)}: {lead.reason}" for lead in leads]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- helpers


def _blocks(size_zyx: tuple[int, ...], block: tuple[int, int, int], margin: int) -> Iterator[tuple[tuple, tuple]]:
    """Blocks covering the grid: the inner window, and the window read with ``margin`` voxels around it."""
    for z in range(0, size_zyx[0], block[0]):
        for y in range(0, size_zyx[1], block[1]):
            for x in range(0, size_zyx[2], block[2]):
                lo = (z, y, x)
                hi = tuple(min(a + b, n) for a, b, n in zip(lo, block, size_zyx, strict=True))
                olo = tuple(max(a - margin, 0) for a in lo)
                ohi = tuple(min(b + margin, n) for b, n in zip(hi, size_zyx, strict=True))
                yield (lo, hi), (olo, ohi)


def _inner(lo: tuple, hi: tuple, olo: tuple) -> tuple[slice, ...]:
    return tuple(slice(a - o, b - o) for a, b, o in zip(lo, hi, olo, strict=True))


def _edges(image: np.ndarray, spacing_zyx: np.ndarray) -> np.ndarray:
    """Edge strength: the gradient magnitude, per millimetre, of the image smoothed over one voxel."""
    smooth = ndimage.gaussian_filter(image.astype(np.float32), 1.0)
    return np.sqrt(sum(np.gradient(smooth, s, axis=a) ** 2 for a, s in enumerate(spacing_zyx) if smooth.shape[a] > 1))


def _shift(a: np.ndarray, b: np.ndarray, spacing_zyx: np.ndarray) -> tuple[float, float]:
    """How far the edges of ``b`` lie from those of ``a``, in millimetres, and how well they overlay once moved back
    (a correlation): the peak of the cross-correlation of the two edge maps within ``REACH_MM``. Edges, not
    intensities, so that two modalities compare; a low correlation says the two do not show the same edges. A peak
    that beats the correlation in place by less than ``GAIN`` is noise: the edges are where they were."""
    ea, eb = _edges(a, spacing_zyx), _edges(b, spacing_zyx)
    ea, eb = ea - ea.mean(), eb - eb.mean()
    norm = float(np.sqrt((ea**2).sum() * (eb**2).sum()))
    if norm == 0:
        return 0.0, 0.0
    axes = (0, 1, 2)
    cross = np.fft.irfftn(np.fft.rfftn(ea, axes=axes).conj() * np.fft.rfftn(eb, axes=axes), ea.shape, axes)
    reach = [min(int(REACH_MM / s), n // 2 - 1) for s, n in zip(spacing_zyx, ea.shape, strict=True)]
    near = np.fft.fftshift(cross)[
        tuple(slice(n // 2 - k, n // 2 + k + 1) for n, k in zip(ea.shape, reach, strict=True))
    ]
    at = np.asarray(np.unravel_index(int(np.argmax(near)), near.shape)) - reach
    if near.max() - near[tuple(reach)] < GAIN * norm:
        return 0.0, float(near[tuple(reach)] / norm)
    return float(np.linalg.norm(at * spacing_zyx)), float(near.max() / norm)


def _clusters(mask: np.ndarray, minimum: int) -> list[tuple[int, tuple[slice, ...]]]:
    """Connected clusters of at least ``minimum`` voxels, largest first, with their array windows."""
    if not mask.any():
        return []
    labelled, count = ndimage.label(mask, structure=_FULL)
    sizes = np.bincount(labelled[mask])[1:]
    windows = ndimage.find_objects(labelled)
    return sorted(((int(sizes[i]), windows[i]) for i in range(count) if sizes[i] >= minimum), key=lambda c: -c[0])


def _within(structure: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """A neighbourhood without the axes the image is one pixel thick along: nothing lies outside it there."""
    return structure[tuple(slice(1, 2) if n == 1 else slice(None) for n in mask.shape)]


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, structure=_within(_CROSS, mask))


def _zyx(values: object) -> tuple[int, int, int]:
    z, y, x = (int(v) for v in values)  # type: ignore[attr-defined]
    return z, y, x


def _offset(window: tuple[slice, ...], lo: tuple[int, ...]) -> tuple[slice, ...]:
    return tuple(slice(s.start + o, s.stop + o) for s, o in zip(window, lo, strict=True))


# ---------------------------------------------------------------------------------------------- segmentation


def _extents(volume: Volume, size: tuple[int, int, int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Each label's extent (``lo``, ``hi`` in array order), the map read by slabs of up to ``BLOCK`` planes."""
    planes = min(BLOCK, LARGEST // (size[1] * size[2]))
    if planes == 0:
        raise SurveySkipped("a plane of the label map has more than 512^3 voxels")
    lo: dict[int, np.ndarray] = {}
    hi: dict[int, np.ndarray] = {}
    for z in range(0, size[0], planes):
        slab = volume.region((z, 0, 0), (z + planes, size[1], size[2]))[0].astype(np.int32)
        for label, extent in enumerate(ndimage.find_objects(slab), start=1):
            if extent is not None:
                a, b = np.array([[s.start + o, s.stop + o] for s, o in zip(extent, (z, 0, 0), strict=True)]).T
                lo[label], hi[label] = np.minimum(lo.get(label, a), a), np.maximum(hi.get(label, b), b)
    return {label: (lo[label], hi[label]) for label in sorted(lo)}


def _segmentation(r: Renderer) -> list[Found]:
    """Each label read in its own window (the map is never read whole, but to compare it with a truth)."""
    case, grid = r.case, r.grid
    size = _zyx(grid.size_zyx)
    truth = None
    if "truth" in case.inputs and np.prod(size) <= LARGEST:  # a larger map keeps its leads label by label
        truth = r.volume("truth").region((0, 0, 0), size)[0]
    spacing = np.asarray(grid.spacing_xyz, dtype=np.float64)[::-1]
    margin = np.ceil(10.0 / spacing).astype(int)
    kinds: dict[str, list[tuple[float, Found]]] = {
        k: [] for k in ("component", "cavity", "edgeless", "offset", "steps")
    }
    planes = {plane_axis(grid, plane): plane for plane in PLANES}
    extents = _extents(r.volume("prediction"), size)
    whole = tuple(slice(0, n) for n in size)
    reason = "holds no voxel: the prediction leaves the structure out entirely; a note boxes where it should lie"
    empty = [  # a structure asked for and absent leaves no border to survey (a reference's disagreement places it)
        ("empty_label", whole, f"{name} {reason}")
        for label, name in (case.labels or {}).items()
        if int(label) and int(label) not in extents  # 0 is the background, named or not
    ]
    for label, (start, stop) in extents.items():
        name = case.labels.get(label, f"label {label}") if case.labels else f"label {label}"
        lo, hi = _zyx(np.maximum(start - margin, 0)), _zyx(np.minimum(stop + margin, size))
        if np.prod(np.subtract(hi, lo)) > LARGEST:
            raise SurveySkipped(f"{name} spans more than 512^3 voxels")
        labels = r.volume("prediction").region(lo, hi)[0]
        image = r.volume(case.image_role).region(lo, hi)[0].astype(np.float32)
        mask, other = labels == label, (labels != 0) & (labels != label)
        for kind, leads in (
            ("component", _components(image, mask, other, name)),
            ("cavity", _cavities(image, mask, spacing, name)),
            ("edgeless", _edgeless(image, mask, spacing, name)),
            ("offset", _offset_border(image, mask, spacing, name)),
            ("steps", _steps(image, mask, spacing, name, planes)),
        ):
            kinds[kind] += [(score, (k, _offset(w, lo), why)) for score, (k, w, why) in leads]
    ranked = [[f for _, f in sorted(leads, key=lambda c: -c[0])] for leads in kinds.values()]
    if truth is None:
        return (empty + _in_turn(ranked))[:MAX_LEADS]
    # with a reference, its disagreements are where an error lies, of one side or the other: they come first
    prediction = r.volume("prediction").region((0, 0, 0), size)[0]
    found = _disagreement(prediction, truth, case.labels or {}, spacing)[: MAX_LEADS - 2]
    return found + _in_turn(ranked)[: MAX_LEADS - len(found)]


def _in_turn(ranked: list[list[Found]]) -> list[Found]:
    """The best lead of each kind, then the second of each, and so on: no kind takes every place."""
    out: list[Found] = []
    for rank in range(max((len(leads) for leads in ranked), default=0)):
        out += [leads[rank] for leads in ranked if rank < len(leads)]
    return out[:MAX_LEADS]


def _cavities(image: np.ndarray, mask: np.ndarray, spacing_zyx: np.ndarray, name: str) -> list[tuple[float, Found]]:
    """What the label encloses and leaves out, its shape alone. A cavity that holds what the label holds around it
    ranks first: a hole in one tissue; a cavity of another tissue (a vessel, a lesion the label excludes) after."""
    cavity = ndimage.binary_fill_holes(mask) & ~mask
    spread = float(np.subtract(*np.percentile(image, [90, 10]))) or 1.0
    out = []
    for size, window in _clusters(cavity, max(8, int(20.0 / float(np.prod(spacing_zyx)))))[:5]:
        pad = tuple(slice(max(w.start - 2, 0), w.stop + 2) for w in window)  # the label around a box-shaped cavity
        inside = cavity[pad]
        around = ndimage.binary_dilation(inside, iterations=2) & mask[pad]
        if not around.any():
            continue
        unlike = abs(float(np.median(image[pad][inside]) - np.median(image[pad][around]))) / spread
        millilitres = size * float(np.prod(spacing_zyx)) / 1000.0
        out.append(
            (
                1.0 / (1.0 + unlike),
                (
                    "cavity",
                    window,
                    f"a cavity of {millilitres:.2g} mL enclosed by {name} and left out of it; the image inside it "
                    f"differs from the label around it by {unlike:.2f} (in units of the image's 10-90 % spread)",
                ),
            )
        )
    return out


def _components(image: np.ndarray, mask: np.ndarray, other: np.ndarray, name: str) -> list[tuple[float, Found]]:
    """Components whose contrast against their own surroundings is unlike the main component's: a lesion label's
    satellite sitting on tissue that looks like nothing the main lesion sits on."""
    labelled, count = ndimage.label(mask, structure=_FULL)
    if count < 2:
        return []
    sizes = np.bincount(labelled.ravel())[1:]
    windows = ndimage.find_objects(labelled)
    spread = float(np.subtract(*np.percentile(image, [90, 10]))) or 1.0

    def contrast(i: int) -> float:
        pad = tuple(slice(max(s.start - 3, 0), s.stop + 3) for s in windows[i])
        piece = labelled[pad] == i + 1
        shell = ndimage.binary_dilation(piece, iterations=2) & ~mask[pad] & ~other[pad]
        if not shell.any():
            return 0.0
        return float(np.median(image[pad][piece]) - np.median(image[pad][shell])) / spread

    order = list(np.argsort(sizes)[::-1][:20])
    main = contrast(int(order[0]))
    out = []
    for i in order[1:]:
        own = contrast(int(i))
        departure = abs(own - main) / max(abs(main), 0.05)
        if departure > 0.5:
            out.append(
                (
                    departure,
                    (
                        "component",
                        windows[i],
                        f"a separate component of {name} ({int(sizes[i])} voxels) whose contrast against its own "
                        f"surroundings is {own:+.2f}, against {main:+.2f} for the main component (in units of the "
                        "image's 10-90 % spread)",
                    ),
                )
            )
    return out


def _edgeless(image: np.ndarray, mask: np.ndarray, spacing_zyx: np.ndarray, name: str) -> list[tuple[int, Found]]:
    """Stretches of the label's boundary where the image has almost no edge: a cut through a homogeneous lesion, a
    hole, a leak into tissue that does not differ, a component on nothing. Each says how much the label differs from
    what lies just outside it there, against the same along its whole border."""
    surface = _surface(mask)
    if surface.sum() < 30:
        return []
    edges = _edges(image, spacing_zyx)
    reference = float(np.median(edges[surface]))
    if reference <= 0:
        return []
    spread = float(np.subtract(*np.percentile(image, [90, 10]))) or 1.0

    def contrast(where: np.ndarray, inside: np.ndarray, values: np.ndarray) -> float:
        near = ndimage.binary_dilation(where, iterations=2)
        a, b = values[near & inside], values[near & ~inside]
        return float(np.median(a) - np.median(b)) / spread if a.size and b.size else 0.0

    overall = contrast(surface, mask, image)
    weak = surface & (edges < WEAK * reference)
    out = []
    for size, window in _clusters(weak, max(15, int(0.03 * surface.sum())))[:3]:
        local = contrast(weak[window], mask[window], image[window])
        out.append(
            (
                size,
                (
                    "edgeless_boundary",
                    window,
                    f"{size} voxels of the {name} boundary where the image has almost no edge (strength "
                    f"{float(edges[window][weak[window]].mean()):.3g} per mm, median {reference:.3g}); the label "
                    f"differs from just outside it by {local:+.2f} there, {overall:+.2f} along its whole border "
                    "(in units of the image's 10-90 % spread)",
                ),
            )
        )
    return out


def _offset_border(
    image: np.ndarray, mask: np.ndarray, spacing_zyx: np.ndarray, name: str
) -> list[tuple[float, Found]]:
    """A contour too wide or too tight all round stands out against nothing along itself. Across the border, over
    six shells inside and six outside (each a millimetre thick, or a voxel), the image's in-plane edge peaks where
    the structure ends: a lead when that is ``OFF_MM`` off the border. Silent where no edge stands out, or none
    within reach."""
    if _surface(mask).sum() < 30:
        return []
    voxel = float(spacing_zyx[1:].mean())
    width = max(1.0, voxel)
    signed = ndimage.distance_transform_edt(~mask, sampling=spacing_zyx)
    signed -= ndimage.distance_transform_edt(mask, sampling=spacing_zyx)
    signed -= np.where(mask, -0.5, 0.5) * voxel  # from voxel centres to the border between them
    edge = np.sqrt(sum((ndimage.gaussian_filter1d(image, 1.0, axis=a, order=1) / spacing_zyx[a]) ** 2 for a in (1, 2)))
    shell = np.digitize(signed, np.arange(-6, 7) * width) - 1
    near = (shell >= 0) & (shell < 12)
    count = np.bincount(shell[near], minlength=12)
    if count.min() == 0:
        return []
    profile = np.bincount(shell[near], weights=edge[near], minlength=12) / count
    peak = int(np.argmax(profile))
    if peak in (0, 11) or profile[peak] < SHARP * float(np.median(profile)):
        return []
    a, b, c = profile[peak - 1 : peak + 2]
    at = (peak - 5.5 + 0.5 * (a - c) / (a - 2 * b + c)) * width  # mm, negative inside the label
    if abs(at) < OFF_MM:
        return []
    window = ndimage.find_objects(mask.astype(np.uint8))[0]
    side, fault = ("inside", "too wide") if at < 0 else ("outside", "too tight")
    reason = (
        f"across the {name} border the image's edge lies {abs(at):.1f} mm ({abs(at) / voxel:.1f} voxels) {side} it, "
        f"taken all round (the edge stands "
        f"{profile[peak] / float(np.median(profile)):.1f} times above what lies across the border): the contour may be "
        f"{fault} everywhere"
    )
    return [(abs(at), ("offset_border", window, reason))]


def _bend(slices: np.ndarray, along: int, middle: np.ndarray) -> np.ndarray:
    """How far each slice's centre, along one in-plane axis, lies from the middle of its two neighbours' (twice
    that, in voxels): 4 steps where a shift alternates, next to nothing along a smooth shape."""
    profile = slices.sum(2 - along, dtype=np.float64)  # summed along the other in-plane axis
    centre = profile @ np.arange(profile.shape[1]) / np.maximum(profile.sum(1), 1e-6)
    return centre[middle + 1] - 2 * centre[middle] + centre[middle - 1]


def _steps(
    image: np.ndarray, mask: np.ndarray, spacing_zyx: np.ndarray, name: str, planes: dict[int, str]
) -> list[tuple[float, Found]]:
    """An outline that shifts sideways from one slice to the next, one way then the other, over an image that does
    not: a result made slice by slice. Each slice's centre against the middle of its two neighbours', over the slices
    whose area holds from one to the next, for the label and for what the image holds there."""
    best: tuple[float, float, int, int, float] | None = None
    content = np.abs(image - np.median(image))
    for axis in range(3):
        slices = np.moveaxis(mask, axis, 0)
        area = slices.sum((1, 2))
        ratio = area[1:] / np.maximum(area[:-1], 1)
        alike = (area[:-1] >= 20) & (ratio > 0.7) & (ratio < 1.43)
        middle = np.flatnonzero(alike[:-1] & alike[1:]) + 1
        if len(middle) < 6:
            continue
        run = np.diff(middle) == 1
        for along, in_plane in enumerate(a for a in range(3) if a != axis):
            bends = _bend(slices, along, middle) * spacing_zyx[in_plane]
            step = float(np.median(np.abs(bends))) / 4
            if step < STEP_MM or not run.any() or np.mean((bends[:-1] * bends[1:] < 0)[run]) < ALTERNATES:
                continue
            under = _bend(np.moveaxis(content, axis, 0), along, middle) * spacing_zyx[in_plane]
            under = float(np.median(np.abs(under))) / 4
            if under < 0.5 * step and (best is None or step > best[0]):  # an image that steps too explains it
                best = (step, under, axis, len(middle), step / float(spacing_zyx[in_plane]))
    if best is None:
        return []
    step, under, axis, count, voxels = best
    reason = (
        f"from one {planes[axis]} slice to the next the {name} outline shifts sideways by about {step:.1f} mm "
        f"({voxels:.1f} voxels), one way "
        f"then the other (over {count} slices), while what the image holds there shifts by {under:.1f} mm. Slice "
        "thickness makes an outline step the same way over several slices, not back and forth at each: the contour "
        "may be off its structure, one side then the other, on every slice"
    )
    return [(step, ("stepped_outline", ndimage.find_objects(mask.astype(np.uint8))[0], reason))]


def _disagreement(
    prediction: np.ndarray, truth: np.ndarray, names: dict[int, str], spacing_zyx: np.ndarray
) -> list[Found]:
    """Where the result and its reference disagree, deepest first. Two right contours of one structure differ by a
    voxel or so along its border: a sheet with no depth, which an opening removes. What is left, a region several
    voxels deep, is where one of the two is wrong; the sheets come after, largest first."""
    out: list[tuple[int, int, Found]] = []
    least = max(10, int(20.0 / float(np.prod(spacing_zyx))))  # 20 mm^3: a hole in a large organ counts
    differs, opening = prediction != truth, _within(_FULL, truth)
    for kind, own, what in (
        ("result_only", prediction, "in the result and not in the reference"),
        ("reference_only", truth, "in the reference and not in the result"),
    ):
        alone = np.where(differs, own, 0).astype(np.int32)
        for label, extent in enumerate(ndimage.find_objects(alone), start=1):
            if extent is None:
                continue
            name, mask, lo = names.get(label, f"label {label}"), alone[extent] == label, _zyx(s.start for s in extent)
            deep = _clusters(ndimage.binary_opening(mask, structure=opening), least)[:3]
            for size, window in deep:
                why = f"{size} voxels of {name} {what}, several voxels deep: one of the two is wrong there"
                out.append((1, size, (kind, _offset(window, lo), why, label)))
            if not deep:
                for size, window in _clusters(mask, least)[:2]:
                    why = (
                        f"{size} voxels of {name} {what}, a thin sheet along the border: one of the two is wrong there"
                    )
                    out.append((0, size, (kind, _offset(window, lo), why, label)))
    return [f for _, _, f in sorted(out, key=lambda c: (-c[0], -c[1], c[2][3]))]


# ---------------------------------------------------------------------------------------------- registration


def _registration(r: Renderer) -> list[Found]:
    grid = r.grid
    spacing = np.asarray(grid.spacing_xyz, dtype=np.float64)[::-1]
    size = tuple(grid.size_zyx)
    found: list[Found] = []
    field = r.volume("field")
    folded = np.zeros(size, dtype=bool)
    for (lo, hi), (olo, ohi) in _blocks(size, (BLOCK,) * 3, 1):
        det = field_jacobian_determinant(np.asarray(field.region(olo, ohi), np.float64), grid.world_to_index.matrix)
        folded[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))] = det[_inner(lo, hi, olo)] <= 0
    for count, window in _clusters(folded, 1)[:3]:
        found.append(("folding", window, f"{count} voxels where the field folds (the map's determinant is <= 0)"))
    found += _edge_disagreement(r, spacing, size)[: MAX_LEADS - len(found)]
    return found


def _edge_disagreement(r: Renderer, spacing: np.ndarray, size: tuple[int, ...]) -> list[Found]:
    """Cells of about 16 mm where the edges of the warped image correlate with the fixed image's much less than
    elsewhere in the case: the edges, not the intensities, so that two modalities compare."""
    assert r.derived is not None
    fixed, warped = r.volume(r.case.image_role), r.volume("warped")
    cell = tuple(int(max(4, round(CELL_MM / s))) for s in spacing)
    cells: list[tuple[float, float, tuple[int, int, int]]] = []
    for (lo, hi), (olo, ohi) in _blocks(size, tuple(4 * c for c in cell), 3):  # type: ignore[arg-type]
        inner = _inner(lo, hi, olo)
        f, w = fixed.region(olo, ohi)[0], warped.region(olo, ohi)[0]
        ef, ew = _edges(f, spacing)[inner], _edges(w, spacing)[inner]
        # where the warp read outside the moving image it wrote its fill: an edge of coverage, not of alignment
        unread = ((w == r.derived.fill) & (f != r.derived.fill))[inner]
        for z in range(0, ef.shape[0], cell[0]):
            for y in range(0, ef.shape[1], cell[1]):
                for x in range(0, ef.shape[2], cell[2]):
                    part = (slice(z, z + cell[0]), slice(y, y + cell[1]), slice(x, x + cell[2]))
                    a, b = ef[part].ravel(), ew[part].ravel()
                    if a.size < 8 or a.std() == 0 or b.std() == 0 or unread[part].mean() > 0.05:
                        continue
                    index = ((lo[0] + z) // cell[0], (lo[1] + y) // cell[1], (lo[2] + x) // cell[2])
                    cells.append((float(a.mean()), float(np.corrcoef(a, b)[0, 1]), index))
    if len(cells) < 8:
        return []
    structure = np.median([c[0] for c in cells])
    kept = [c for c in cells if c[0] >= structure]  # cells with edges to compare
    scores = np.array([c[1] for c in kept])
    median = float(np.median(scores))
    spread = float(np.median(np.abs(scores - median))) or 0.01
    shape = tuple(-(-n // c) for n, c in zip(size, cell, strict=True))
    low = np.zeros(shape, dtype=bool)
    value = np.full(shape, np.nan)
    for _, ncc, index in kept:
        value[index] = ncc
        low[index] = ncc < median - 3 * spread and ncc < 0.9 * median
    out = []
    for count, window in _clusters(low, 1)[:3]:
        worst = float(np.nanmin(value[window][low[window]]))
        cells_window = tuple(slice(w.start * c, min(w.stop * c, n)) for w, c, n in zip(window, cell, size, strict=True))
        out.append(
            (
                "edge_disagreement",
                cells_window,
                f"{count} cell(s) of about {CELL_MM:.0f} mm where the edges of the warped and fixed images agree "
                f"poorly (edge correlation down to {worst:.2f}, median {median:.2f} over the case)",
            )
        )
    return out


# ---------------------------------------------------------------------------------------------- synthesis


def _synthesis(r: Renderer) -> list[Found]:
    """Clusters where the synthetic departs from the target by several times the case's typical error, smoothed so
    that noise does not count, and off the target's strongest edges where a slight shift or blur is expected, unless
    the error is more than a slip of that edge by ``SLIP`` voxels explains."""
    case, grid = r.case, r.grid
    if "target" not in case.inputs:
        raise SurveySkipped("a synthesis without a target has nothing to compare with")
    synthetic, target = r.volume("synthetic"), r.volume("target")
    mask = r.volume("mask") if "mask" in case.inputs else None
    spacing = np.asarray(grid.spacing_xyz, dtype=np.float64)[::-1]
    size = tuple(grid.size_zyx)

    def error(olo: tuple, ohi: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The error smoothed inside the mask only (a normalised convolution: what lies outside the mask, where the
        synthetic need not be anything, does not bleed in), the target, and the mask."""
        t = target.region(olo, ohi)[0].astype(np.float32)
        inside = mask.region(olo, ohi)[0] > 0 if mask is not None else np.ones(t.shape, bool)
        raw = (synthetic.region(olo, ohi)[0].astype(np.float32) - t) * inside
        weight = ndimage.gaussian_filter(inside.astype(np.float32), 1.5)
        return np.where(inside, ndimage.gaussian_filter(raw, 1.5) / np.maximum(weight, 1e-3), 0.0), t, inside

    errors, edges, values = [], [], []
    blocks = list(_blocks(size, (BLOCK,) * 3, 3))
    for (lo, hi), (olo, ohi) in blocks:  # pass 1: the case's typical error, its intensity range, its strong edges
        inner = _inner(lo, hi, olo)
        e, t, inside = error(olo, ohi)
        e, inside = e[inner], inside[inner]
        errors.append(np.abs(e[inside])[::7])
        edges.append(_edges(t, spacing)[inner][inside][::7])
        values.append(t[inner][inside][::7])
    if not errors or not np.concatenate(errors).size:
        return []
    low, high = np.percentile(np.concatenate(values), [1, 99])
    # several times the typical error, and at least 3 % of the target's range: a quiet case's noise is no lead
    threshold = max(4 * float(np.median(np.concatenate(errors))), 0.03 * float(high - low))
    strong = float(np.percentile(np.concatenate(edges), 90))
    if threshold <= 0:
        return []
    hot = np.zeros(size, dtype=bool)
    signed = np.zeros(size, dtype=np.float16)
    for (lo, hi), (olo, ohi) in blocks:  # pass 2: where the error is several times that, off the strong edges
        inner = _inner(lo, hi, olo)
        window = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
        e, t, inside = error(olo, ohi)
        edge = _edges(t, spacing)
        beyond = np.abs(e) > SLIP * float(spacing[1:].mean()) * edge  # a bone erased lies on the strongest edges
        hot[window] = ((np.abs(e) > threshold) & ((edge < strong) | beyond) & inside)[inner]
        signed[window] = e[inner]
    hot = ndimage.binary_opening(hot, structure=_within(_FULL, hot))  # a seam one voxel thick is not a cluster
    out = _displacements(r, spacing, size)
    for count, window in _clusters(hot, 30)[:5]:
        mean = float(signed[window][hot[window]].astype(np.float32).mean())
        out.append(
            (
                "error_cluster",
                window,
                f"{count} voxels where the synthetic is {'brighter' if mean > 0 else 'darker'} than the target by "
                f"{abs(mean):.3g} on average (smoothed inside the mask), away from the target's strongest edges",
            )
        )
    return out


def _displacements(r: Renderer, spacing: np.ndarray, size: tuple[int, ...]) -> list[Found]:
    """Cells of about 32 mm where the synthetic image and the target, two CTs, lie apart: an edge moved in one of
    them. The target is another acquisition registered to the source and may be the one that is off; the source
    says which, where its edges overlay a CT's well enough to tell."""
    synthetic, target, source = r.volume("synthetic"), r.volume("target"), r.volume("source")
    mask = r.volume("mask") if "mask" in r.case.inputs else None

    def made(lo: tuple[int, ...], hi: tuple[int, ...]) -> np.ndarray:
        """The synthetic image, the target's values outside the mask: it need not be anything there, so no edge."""
        image = synthetic.region(lo, hi)[0]
        return image if mask is None else np.where(mask.region(lo, hi)[0] > 0, image, target.region(lo, hi)[0])

    cell = tuple(int(min(n, max(8, round(SHIFT_MM / s)))) for s, n in zip(spacing, size, strict=True))
    apart = np.zeros(tuple(-(-n // c) for n, c in zip(size, cell, strict=True)), dtype=np.float32)
    for index in np.ndindex(*apart.shape):
        lo = tuple(i * c for i, c in zip(index, cell, strict=True))
        hi = tuple(min(a + c, n) for a, c, n in zip(lo, cell, size, strict=True))
        if min(b - a for a, b in zip(lo, hi, strict=True)) < 4 or (
            mask is not None and (mask.region(lo, hi)[0] > 0).mean() < 0.5
        ):
            continue
        mm, overlay = _shift(target.region(lo, hi)[0], made(lo, hi), spacing)
        if mm > 0 and overlay >= 0.7:  # the same edges, elsewhere: a blur or a change of content overlays less
            apart[index] = mm
    out = []
    for count, window in _clusters(apart > 0, 1)[:3]:
        region = tuple(slice(w.start * c, min(w.stop * c, n)) for w, c, n in zip(window, cell, size, strict=True))
        worst = np.asarray(np.unravel_index(int(np.argmax(apart[window])), apart[window].shape))
        lo = tuple(
            int((w.start + k) * c) for w, k, c in zip(window, worst, cell, strict=True)
        )  # the cell furthest apart
        hi = tuple(min(a + c, n) for a, c, n in zip(lo, cell, size, strict=True))
        seen = source.region(lo, hi)[0]
        moved, overlay = _shift(seen, made(lo, hi), spacing)
        off, fit = _shift(seen, target.region(lo, hi)[0], spacing)
        if min(overlay, fit) < 0.5:
            which = "the source's edges are too unlike a CT's there to say which of the two moved"
        elif abs(moved - off) < 0.5:  # the same place, to less than a voxel
            which = "the source's edges do not say which of the two moved"
        else:
            which = (
                f"from the source's edges the synthetic lies {moved:.1f} mm and the target {off:.1f} mm, which "
                f"points at the {'synthetic' if moved > off else 'target'}"
            )
        out.append(
            (
                "displacement",
                region,
                f"{count} cell(s) of about {SHIFT_MM:.0f} mm where the edges of the synthetic and of the target lie "
                f"{float(apart[window].max()):.1f} mm apart; {which}",
            )
        )
    return out
