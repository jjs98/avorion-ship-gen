"""Which points of a fine raster are inside a mesh (winding numbers along three axes)."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

# offsets in raster steps so that rays do not hit edges and vertices exactly
_JITTER = np.array([1.3e-4, 2.7e-4, 3.1e-4])
# free raster steps around the mesh
_PADDING = 2
# candidate (triangle, ray) pairs handled at once
_CHUNK = 2_000_000
# One-sided parts of a symmetric mesh, all as shares of the longest side (volume: of the mesh).
# What differs from the mirror image in thinner shells than twice _CORE is noise of the AI.
# A part counts if a ball of 4 % of the length fits in it (below that it is hardly more than
# a lattice unit or two of the blocks) and it has a noticeable volume; the cockpits seen had
# radius 0.046 and 0.46 to 3.5 % of the volume.
_CORE, _PART_RADIUS, _PART_VOLUME = 0.012, 0.02, 0.003
# the core is widened again to the whole part
_PART_REACH = 0.022
# steps along the longest side at which parts are searched
_PART_RESOLUTION = 256


@dataclass
class Raster:
    """inside has the values 0, 1, 2 (outside, on one side of the mirror plane only, inside)."""

    inside: np.ndarray
    origin: np.ndarray
    step: float
    symmetric: bool
    mirrored: bool = False  # centred on the given mirror plane
    # one-sided parts of a symmetric raster; inside holds the hull without them
    parts: int = 0
    # their voxels below and above the mirror plane, both as seen from the upper half
    sides: tuple = ()


def rasterise(
    triangles: np.ndarray, resolution: int, symmetry: str, threshold: float,
    mirror: float | None = None,
) -> Raster:
    """Raster with `resolution` steps along the longest side of the bounds.

    With symmetry "auto" the raster is mirrored if the mesh overlaps its mirror image
    (in x) by at least `threshold`. `mirror` is the x of the mirror plane; without it the
    plane lies in the middle of the bounds. A plane more than a quarter of the width off the
    middle is ignored, as the raster would grow up to double in x.
    """
    low = triangles.reshape(-1, 3).min(0)
    high = triangles.reshape(-1, 3).max(0)
    step = float((high - low).max()) / resolution
    if mirror is not None and abs(mirror - (low[0] + high[0]) / 2) > (high[0] - low[0]) / 4:
        mirror = None
    if mirror is not None:
        half = max(mirror - low[0], high[0] - mirror)
        low[0], high[0] = mirror - half, mirror + half
    # even in every axis, so that the middle of the mesh is a raster line
    shape = (np.ceil((high - low) / step / 2 - 1e-6).astype(int) + _PADDING) * 2
    origin = (low + high) / 2 - shape * step / 2
    points = (triangles - origin) / step - 0.5 + _JITTER

    votes = np.zeros(tuple(shape), np.int8)
    with ThreadPoolExecutor(3) as pool:
        for winding in pool.map(lambda axis: _winding_along(points, axis, shape), range(3)):
            votes += winding
    inside = (votes >= 2).view(np.int8)

    symmetric = symmetry == "on"
    if symmetry == "auto":
        mirrored = inside[::-1]
        union = np.count_nonzero(inside | mirrored)
        symmetric = union > 0 and np.count_nonzero(inside & mirrored) / union >= threshold
    parts, sides = 0, ()
    if symmetry == "auto" and symmetric:
        parts, found = _one_sided(inside, resolution)
        if parts:
            middle = len(inside) // 2
            sides = found[:middle][::-1].copy(), found[middle:].copy()
            inside = np.where(found, 0, inside).astype(np.int8)
    doubled = inside + (inside[::-1] if symmetric else inside)
    return Raster(
        doubled, origin, step, bool(symmetric), mirror is not None, parts, sides)


def _one_sided(inside: np.ndarray, resolution: int):
    """(number of parts, their voxels): what a mesh has on one side of the mirror plane only."""
    factor = max(1, round(resolution / _PART_RESOLUTION))
    small = inside > 0
    if factor > 1:
        shape = [n // factor for n in small.shape]
        small = small[tuple(slice(n * factor) for n in shape)]
        blocks = small.reshape([v for n in shape for v in (n, factor)])
        small = blocks.sum((1, 3, 5), dtype=np.uint8) * 2 >= factor**3
    size = resolution / factor
    alone = small & ~small[::-1]
    if not alone.any():
        return 0, None
    volume = np.count_nonzero(small)
    # only the bounds of what differs matter, with free steps around them
    around = _bounds(alone, 2)
    alone = alone[around]
    core = ndimage.distance_transform_edt(alone)
    labels, count = ndimage.label(core > _CORE * size)
    if not count:
        return 0, None
    radius = ndimage.maximum(core, labels, range(1, count + 1))
    reach = _PART_REACH * size
    pad = int(reach) + 1
    found = np.zeros(alone.shape, bool)
    parts = 0
    for number, box in enumerate(ndimage.find_objects(labels)):
        if radius[number] < _PART_RADIUS * size:
            continue
        box = tuple(slice(max(s.start - pad, 0), s.stop + pad) for s in box)
        near = ndimage.distance_transform_edt(labels[box] != number + 1) <= reach
        part = near & alone[box]
        if np.count_nonzero(part) >= _PART_VOLUME * volume:
            found[box] |= part
            parts += 1
    if not parts:
        return 0, None
    start = [s.start for s in around]
    if factor > 1:
        # one step more, so that no rim of the part is left on the hull
        window = _bounds(found, 2)
        start = [(a + w.start) * factor for a, w in zip(start, window)]
        found = ndimage.maximum_filter(found[window], 3)
        for axis in range(3):
            found = found.repeat(factor, axis)
    window = tuple(
        slice(a, min(a + n, m)) for a, n, m in zip(start, found.shape, inside.shape))
    found = found[tuple(slice(s.stop - s.start) for s in window)]
    result = np.zeros(inside.shape, bool)
    result[window] = found & (inside[window] > 0) & (inside[::-1][window] == 0)
    return parts, result


def _bounds(mask: np.ndarray, margin: int) -> tuple:
    """Slices around the set voxels of a mask that has some."""
    result = []
    for axis in range(3):
        used = np.flatnonzero(mask.any(axis=tuple(k for k in range(3) if k != axis)))
        result.append(slice(max(int(used[0]) - margin, 0), int(used[-1]) + 1 + margin))
    return tuple(result)


def _winding_along(points: np.ndarray, axis: int, shape: np.ndarray) -> np.ndarray:
    """Boolean raster: the winding number of the ray along `axis` is not zero."""
    u, v = (axis + 1) % 3, (axis + 2) % 3
    size_u, size_v, size_w = int(shape[u]), int(shape[v]), int(shape[axis])
    a, b, c = points[..., u], points[..., v], points[..., axis]

    first_u = np.maximum(np.ceil(a.min(1)), 0).astype(np.int64)
    first_v = np.maximum(np.ceil(b.min(1)), 0).astype(np.int64)
    count_u = np.minimum(np.floor(a.max(1)), size_u - 1).astype(np.int64) - first_u + 1
    count_v = np.minimum(np.floor(b.max(1)), size_v - 1).astype(np.int64) - first_v + 1
    # twice the signed area of the projected triangle
    area = (a[:, 1] - a[:, 0]) * (b[:, 2] - b[:, 0]) - (a[:, 2] - a[:, 0]) * (b[:, 1] - b[:, 0])
    used = np.flatnonzero((count_u > 0) & (count_v > 0) & (np.abs(area) > 1e-12))
    counts = count_u[used] * count_v[used]

    crossings = np.zeros((size_u, size_v, size_w + 1), np.int16)
    ends = np.cumsum(counts)
    start = 0
    while start < len(used):
        done = ends[start - 1] if start else 0
        stop = max(start + 1, int(np.searchsorted(ends, done + _CHUNK, "right")))
        chunk_counts = counts[start:stop]
        ids = np.repeat(used[start:stop], chunk_counts)
        offset = np.arange(len(ids)) - np.repeat(np.cumsum(chunk_counts) - chunk_counts, chunk_counts)
        ray_u = first_u[ids] + offset // count_v[ids]
        ray_v = first_v[ids] + offset % count_v[ids]

        du, dv = ray_u - a[ids, 0], ray_v - b[ids, 0]
        w1 = (du * (b[ids, 2] - b[ids, 0]) - (a[ids, 2] - a[ids, 0]) * dv) / area[ids]
        w2 = ((a[ids, 1] - a[ids, 0]) * dv - du * (b[ids, 1] - b[ids, 0])) / area[ids]
        hit = (w1 >= 0) & (w2 >= 0) & (w1 + w2 < 1)
        ids, w1, w2 = ids[hit], w1[hit], w2[hit]

        depth = c[ids, 0] + w1 * (c[ids, 1] - c[ids, 0]) + w2 * (c[ids, 2] - c[ids, 0])
        behind = np.clip(np.ceil(depth), 0, size_w).astype(np.int64)
        sign = np.where(area[ids] > 0, 1, -1).astype(np.int16)
        np.add.at(crossings, (ray_u[hit], ray_v[hit], behind), sign)
        start = stop

    np.cumsum(crossings, axis=2, out=crossings)
    return np.moveaxis(crossings[:, :, :-1] != 0, [0, 1, 2], [u, v, axis])
