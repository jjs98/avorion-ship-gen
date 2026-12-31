"""Find which blocks really touch, and hang them on each other."""

import numpy as np

Polygon = tuple[tuple[float, float], ...]
# common areas below this share of the smaller face are rounding errors
_NOISE = 1e-6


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
