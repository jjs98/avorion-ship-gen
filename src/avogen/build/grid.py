"""Cut positions of the block grid, snapped to the flat faces of the mesh."""

import numpy as np

# cosine of the largest angle between a "flat" face and a grid plane
_FLAT = 0.96
# cost of a cut as a share of the whole flat area of an axis
_CUT_COST = 0.002


def face_weights(normals, areas, centres, raster, axis: int) -> np.ndarray:
    """Area of the faces perpendicular to `axis` at each raster line."""
    lines = raster.inside.shape[axis] + 1
    flat = np.abs(normals[:, axis]) > _FLAT
    position = np.round((centres[flat, axis] - raster.origin[axis]) / raster.step)
    position = np.clip(position.astype(int), 0, lines - 1)
    weights = np.bincount(position, areas[flat], lines)
    # blurred, as rounding can be off by a line; the peak weighs more than both neighbours together,
    # so that a face is not put between two cuts
    return np.convolve(weights, [0.2, 0.6, 0.2], "same")


def snapped_cuts(weights: np.ndarray, first: int, last: int, smin: int, smax: int) -> np.ndarray:
    """Cuts from `first` to `last` with spacing smin..smax that collect the most weight.

    A range shorter than smin is a single cell; smax must be at least 2 * smin - 1, so that
    every longer range can be divided.
    """
    if last - first <= smin:
        return np.array([first, last])
    best = np.full(last + 1, -np.inf)
    previous = np.full(last + 1, -1)
    best[first] = 0.0
    cost = weights.sum() * _CUT_COST
    for i in range(first + smin, last + 1):
        low, high = max(first, i - smax), i - smin
        j = low + int(np.argmax(best[low:high + 1]))
        if np.isfinite(best[j]):
            best[i] = best[j] + weights[i] - cost
            previous[i] = j
    positions = [last]
    while positions[-1] != first:
        positions.append(int(previous[positions[-1]]))
    return np.array(positions[::-1])


def snapped_grid(weights: list[np.ndarray], raster, smin: int, smax: int) -> list[np.ndarray]:
    """Cut positions (raster lines) of the three axes around the occupied part of the raster.

    A symmetric grid is mirrored around the middle of x and has a cut there.
    """
    cuts = []
    for axis in range(3):
        other = tuple(k for k in range(3) if k != axis)
        occupied = np.flatnonzero(raster.inside.any(axis=other))
        first, last = int(occupied[0]), int(occupied[-1]) + 1
        if axis == 0 and raster.symmetric:
            middle = raster.inside.shape[0] // 2
            half = weights[0][middle:] + weights[0][middle::-1]
            right = snapped_cuts(half, 0, max(last - middle, middle - first), smin, smax)
            cuts.append(np.concatenate([middle - right[:0:-1], middle + right]))
        else:
            cuts.append(snapped_cuts(weights[axis], first, last, smin, smax))
    return cuts
