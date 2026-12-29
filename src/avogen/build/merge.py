"""Join cells to large blocks and find which blocks really touch."""

import itertools
from collections import Counter

import numpy as np
from scipy import ndimage

Box = tuple[list[int], list[int]]
Polygon = tuple[tuple[float, float], ...]
# common areas below this share of the smaller face are rounding errors
_NOISE = 1e-6


def merge_cells(
    labels: np.ndarray, colors: np.ndarray, growth: list[tuple[int, ...]]
) -> list[tuple[Box, int, int]]:
    """Cover all cells (labels > 0) with blocks: ((lower, upper), label, colour).

    growth[label] are the axes along which equal cells can be joined: all three for a box,
    the long axis for a wedge. A cell with colour -1 takes any colour.
    """
    counts = Counter(colors[(labels > 0) & (colors >= 0)].tolist())
    order = sorted(counts, key=lambda k: (counts[k], k))
    fallback = order[-1] if order else 0
    blocks = []
    for label in sorted(np.unique(labels[labels > 0]).tolist(), key=lambda t: -len(growth[t])):
        remaining = labels == label
        axes = growth[label]
        # rare colours first; cells of any colour that are left get the most frequent one
        for colour, wanted in [(k, (k,)) for k in order] + [(fallback, (-1,))]:
            allowed = remaining & (np.isin(colors, wanted) | (colors < 0))
            seeds = np.flatnonzero(remaining & np.isin(colors, wanted))
            if len(axes) > 1 and len(seeds):
                # start deep inside, where the largest boxes are
                depth = ndimage.distance_transform_cdt(np.pad(allowed, 1), "chessboard")
                seeds = seeds[np.argsort(-depth[1:-1, 1:-1, 1:-1].ravel()[seeds], kind="stable")]
            for seed in seeds:
                if not allowed.ravel()[seed]:
                    continue
                start = [int(i) for i in np.unravel_index(seed, labels.shape)]
                lower, upper = max(
                    (_grow(start, allowed, way) for way in itertools.permutations(axes)),
                    key=lambda b: np.prod(np.subtract(b[1], b[0])),
                )
                region = tuple(slice(a, b) for a, b in zip(lower, upper))
                allowed[region] = False
                remaining[region] = False
                blocks.append(((lower, upper), label, colour))
    return blocks


def _grow(start: list[int], mask: np.ndarray, axes) -> Box:
    """Largest box around start that grows one layer at a time along the axes in turn."""
    lower, upper = list(start), [i + 1 for i in start]
    grown = True
    while grown:
        grown = False
        for axis in axes:
            for side in (1, -1):
                layer = upper[axis] if side > 0 else lower[axis] - 1
                if not 0 <= layer < mask.shape[axis]:
                    continue
                region = [slice(a, b) for a, b in zip(lower, upper)]
                region[axis] = slice(layer, layer + 1)
                if mask[tuple(region)].all():
                    if side > 0:
                        upper[axis] += 1
                    else:
                        lower[axis] -= 1
                    grown = True
    return lower, upper


def face_polygon(vertices, axis: int, value: float, tolerance: float = 0.0) -> Polygon:
    """Convex face of a block in the plane axis = value, counter-clockwise; () if it has none."""
    keep = [k for k in range(3) if k != axis]
    points = sorted({
        (float(v[keep[0]]), float(v[keep[1]]))
        for v in vertices if abs(v[axis] - value) <= tolerance
    })
    if len(points) < 3:
        return ()
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    return tuple(sorted(points, key=lambda p: np.arctan2(p[1] - cy, p[0] - cx)))


def common_area(first: Polygon, second: Polygon) -> float:
    """Area of the intersection of two convex counter-clockwise polygons."""
    result = list(first)
    for i, (ax, ay) in enumerate(second):
        bx, by = second[(i + 1) % len(second)]
        sides = [(bx - ax) * (y - ay) - (by - ay) * (x - ax) for x, y in result]
        clipped = []
        for j, point in enumerate(result):
            following = (j + 1) % len(result)
            if sides[j] >= 0:
                clipped.append(point)
            if sides[j] * sides[following] < 0:
                t = sides[j] / (sides[j] - sides[following])
                clipped.append(tuple(p + t * (q - p) for p, q in zip(point, result[following])))
        result = clipped
    if len(second) < 3 or len(result) < 3:
        return 0.0
    return abs(sum(
        x * result[(i + 1) % len(result)][1] - result[(i + 1) % len(result)][0] * y
        for i, (x, y) in enumerate(result)
    )) / 2


def touches(first, second, tolerance: float = 0.0) -> bool:
    """Whether two blocks, given as (lower, upper, vertices), have faces with a common area."""
    (low_a, up_a, a), (low_b, up_b, b) = first, second
    for axis in range(3):
        for value_a, value_b in ((up_a[axis], low_b[axis]), (low_a[axis], up_b[axis])):
            if abs(value_a - value_b) <= tolerance:
                face_a = face_polygon(a, axis, value_a, tolerance)
                face_b = face_polygon(b, axis, value_b, tolerance)
                if face_a and face_b:
                    # faces that only share an edge have an area of rounding noise
                    smaller = min(common_area(face_a, face_a), common_area(face_b, face_b))
                    if common_area(face_a, face_b) > _NOISE * smaller:
                        return True
    return False


def spanning_tree(blocks: list) -> list[tuple[int, int]]:
    """(block, parent) pairs breadth first from the largest block in the middle (at x = 0),
    or the largest of all; parents come first.

    Blocks are (lower, upper, vertices). Blocks that do not reach the root are missing.
    """
    lower = np.array([b[0] for b in blocks])
    upper = np.array([b[1] for b in blocks])
    volumes = np.prod(upper - lower, axis=1)
    middle = np.abs(lower[:, 0] + upper[:, 0]) <= 1e-6 * np.abs(upper - lower).max()
    root = int(np.argmax(np.where(middle, volumes, 0) if middle.any() else volumes))
    order = [(root, -1)]
    free = np.ones(len(blocks), bool)
    free[root] = False
    for block, _ in order:
        near = free & (np.minimum(upper, upper[block]) >= np.maximum(lower, lower[block])).all(1)
        for other in np.flatnonzero(near).tolist():
            if touches(blocks[block], blocks[other]):
                free[other] = False
                order.append((other, block))
    return order
