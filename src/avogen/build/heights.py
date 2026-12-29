"""Take down what a shape made from a straight view of the ship has made up.

An image from right above says nothing about heights, so the shape made from it may carry
parts that are far too high. A shape made from an oblique image of the same ship knows better.
"""

import math

import numpy as np
import trimesh
from scipy import ndimage

from avogen.build.camera import Camera

_CELLS = 128  # along the longer side of the ship
_SAMPLES = 400_000
# an image looks straight at the ship from this pitch on, and obliquely between the others
_STRAIGHT = 65
_OBLIQUE = 15, 60
_CLOSE = 0.05  # the oblique shape fits the images at most so much worse
# two shapes never match exactly: a height counts for everything this near, with this margin
# on top (shares of the ship's length)
_AROUND, _MARGIN = 0.03, 0.004
_WORTH = 0.02  # a part has to stand out by this much more to be taken down at all
_MOVED = 0.08  # and is only in another place if the other shape is as high this near


def straight(camera: Camera) -> bool:
    """Whether an image shows the ship from right above or below."""
    return abs(camera.pitch) >= _STRAIGHT


def judge(poses: dict[int, dict[int, Camera]], best: int) -> int | None:
    """The shape that knows the heights better than the best one, if any. poses: the cameras
    of the images on every shape, by the image numbers that are also those of the shapes."""
    def fit(n):
        scores = [camera.score for camera in poses[n].values()]
        return (float(np.mean(scores)) + min(scores)) / 2

    better = [
        n for n, cameras in poses.items()
        if n != best and n in cameras and _OBLIQUE[0] <= cameras[n].pitch <= _OBLIQUE[1]
        and fit(n) >= fit(best) - _CLOSE]
    return max(better, key=fit, default=None)


def level(mesh: trimesh.Trimesh, other: trimesh.Trimesh, yaw: float) -> trimesh.Trimesh | None:
    """The mesh without what stands higher or hangs lower than on the other shape, which is
    turned by this many degrees against it; None if nothing does."""
    points = _sample(mesh)
    length = float(np.ptp(points[:, [0, 2]], axis=0).max())
    step = length / _CELLS
    turned = min(
        (_fitted(_sample(other), points, yaw + more) for more in range(-8, 9, 2)),
        key=lambda moved: _misfit(points, moved, step))
    vertices = np.array(mesh.vertices)
    changed = False
    corner = points.min(0) - 2 * step
    shape = tuple(np.ceil((points.max(0) + 2 * step - corner) / step).astype(int)[[0, 2]])
    window = 2 * round(_AROUND * _CELLS) + 1
    for sign in (1, -1):
        own, seen = (_tops(p, sign, corner, step, shape) for p in (points, turned))
        both = np.isfinite(own) & np.isfinite(seen)
        if both.sum() < 0.5 * np.isfinite(own).sum():
            return None
        # most of the two surfaces agrees, whatever the heights they were given
        offset = float(np.median(own[both] - seen[both]))
        # beyond the other shape nothing is known
        seen = np.where(np.isfinite(seen), seen, -np.inf) + offset
        cap = ndimage.maximum_filter(seen, window)
        known = ndimage.binary_erosion(np.isfinite(seen), iterations=2)
        cap = np.where(known, cap + _MARGIN * length, np.inf)
        # whole parts, not only their highest spots
        parts, count = ndimage.label(known & (own > cap + _MARGIN * length), np.ones((3, 3)))
        excess = np.where(parts > 0, own - np.where(np.isfinite(cap), cap, 0), 0)
        for part in range(1, count + 1):
            mine = parts == part
            about = ndimage.binary_dilation(mine, iterations=round(_MOVED * _CELLS))
            if (excess[mine].max() < _WORTH * length
                    or seen[about].max() > np.quantile(own[mine], 0.8) - _MARGIN * length):
                parts[mine] = 0
        cap[parts == 0] = np.inf
        near = ndimage.minimum_filter(cap, 3)
        x, z = _cells(vertices, corner, step, shape)
        height = sign * vertices[:, 1]
        lowered = np.minimum(height, near[x, z])
        changed |= bool((height - lowered > 1e-9).any())
        vertices[:, 1] = sign * lowered
    if not changed:
        return None
    return trimesh.Trimesh(vertices, mesh.faces, process=False)


def between(one: dict[int, Camera], other: dict[int, Camera]) -> float:
    """By how many degrees the other shape is turned about the up axis, from the views of the
    same images on both."""
    turns = [
        (math.radians(one[n].yaw - other[n].yaw), min(one[n].score, other[n].score))
        for n in one if n in other and max(abs(one[n].pitch), abs(other[n].pitch)) < _STRAIGHT]
    if not turns:
        turns = [(math.radians(one[n].yaw - other[n].yaw), 1.0) for n in one if n in other]
    return math.degrees(math.atan2(
        sum(w * math.sin(a) for a, w in turns), sum(w * math.cos(a) for a, w in turns)))


def _sample(mesh) -> np.ndarray:
    return np.asarray(trimesh.sample.sample_surface(mesh, _SAMPLES, seed=0)[0])


def _fitted(points: np.ndarray, like: np.ndarray, yaw: float) -> np.ndarray:
    """The points turned about the up axis and laid over the others."""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    x, z = points[:, 0] * c + points[:, 2] * s, points[:, 2] * c - points[:, 0] * s
    turned = np.c_[x, points[:, 1], z]
    low, high = turned.min(0), turned.max(0)
    want = np.ptp(like, axis=0)[[0, 2]]
    scale = float(np.sqrt(np.prod(want / (high - low)[[0, 2]])))
    turned = (turned - (low + high) / 2) * scale
    middle = (like.min(0) + like.max(0)) / 2
    return turned + (middle[0], 0, middle[2])


def _misfit(one: np.ndarray, other: np.ndarray, step: float) -> float:
    corner = np.minimum(one.min(0), other.min(0)) - step
    shape = tuple(np.ceil((np.maximum(one.max(0), other.max(0)) + step - corner) / step)
                  .astype(int)[[0, 2]])
    filled = []
    for points in (one, other):
        cells = np.zeros(shape, bool)
        cells[_cells(points, corner, step, shape)] = True
        filled.append(cells)
    return 1 - (filled[0] & filled[1]).sum() / (filled[0] | filled[1]).sum()


def _cells(points: np.ndarray, corner, step: float, shape: tuple) -> tuple:
    return tuple(
        np.clip(((points[:, a] - corner[a]) / step).astype(int), 0, n - 1)
        for a, n in zip((0, 2), shape))


def _tops(points: np.ndarray, sign: int, corner, step: float, shape: tuple) -> np.ndarray:
    """Per cell seen from above (sign 1) or below the height of the surface, -inf without."""
    tops = np.full(shape, -np.inf)
    np.maximum.at(tops, _cells(points, corner, step, shape), sign * points[:, 1])
    return tops

