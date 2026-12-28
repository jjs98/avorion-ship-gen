"""Which points of a fine raster are inside a mesh (winding numbers along three axes)."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

# offsets in raster steps so that rays do not hit edges and vertices exactly
_JITTER = np.array([1.3e-4, 2.7e-4, 3.1e-4])
# free raster steps around the mesh
_PADDING = 2
# candidate (triangle, ray) pairs handled at once
_CHUNK = 2_000_000


@dataclass
class Raster:
    """inside has the values 0, 1, 2 (outside, on one side of the mirror plane only, inside)."""

    inside: np.ndarray
    origin: np.ndarray
    step: float
    symmetric: bool
    mirrored: bool = False  # centred on the given mirror plane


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
    doubled = inside + (inside[::-1] if symmetric else inside)
    return Raster(doubled, origin, step, bool(symmetric), mirror is not None)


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
