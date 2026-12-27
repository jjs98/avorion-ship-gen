"""Turn the label image of one plate into rectangles and right triangles on a lattice.

The borders between the labels (-1 is outside) are cut into chains at the points where three
regions meet. Every chain is simplified once, so both neighbours share its edges and the
regions fill the plate without gaps or overlaps. Every slanted edge gets a right triangle
on each of its sides, the rest of a region is rectilinear and split into rectangles.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from avogen.build import merge

# vertices of the plate below that are this close (lattice units) are taken over
_SNAP = 1.5
# an edge whose run across an axis is below this share of its run along it is made straight
_STRAIGHT = 0.09
# slopes that span no more lattice units than this become steps
_TINY = 4
# share of the tolerance that a slanted segment may miss its pixels by
_SLOPE_FIT = 0.6
# factor on the tolerance for borders between two colours
_COLOUR_EPS = 2.0
# edges compared with all others at once
_ROWS = 256


@dataclass
class Shapes:
    # ((u0, v0), (u1, v1), label)
    rects: list
    # ((u0, v0), (u1, v1), (su, sv), label): su, sv say which corner is missing
    triangles: list
    vertices: np.ndarray  # lattice points of the outline, for the next plate


def decompose(labels: np.ndarray, pitch, eps: float, below: np.ndarray | None = None) -> Shapes:
    """labels is a pixel image (u, v); a lattice unit is pitch[0] x pitch[1] pixels."""
    pitch = np.asarray(pitch, float)
    chains = _chains(np.pad(labels, 1, constant_values=-1))
    size = np.round(labels.shape / pitch)
    # small closed loops get less tolerance, so that a small box keeps its corners
    # borders between colours are less exact than the outline: more tolerance, calmer lines
    limits = []
    for nodes, first, second, closed in chains:
        limit = eps * _COLOUR_EPS if first >= 0 and second >= 0 else eps
        if closed:
            limit = min(limit, max(1.5, 0.2 * np.ptp(nodes, axis=0).min()))
        limits.append(limit)
    for attempt in range(4):
        lines = [
            _simplify(chain[0], chain[3], limit) for chain, limit in zip(chains, limits)]
        shapes, failed = _vector(chains, lines, pitch, below if attempt < 2 else None, size)
        if not failed:
            return shapes
        # only the borders that cross get less tolerance
        for n in failed:
            limits[n] = max(1.0, limits[n] / 2)
    return _cells(labels, pitch)


def _chains(image: np.ndarray):
    """Borders between pixels of different labels as (points, label, label, closed)."""
    width = image.shape[1] + 1
    ends, sides = [], []
    i, j = np.nonzero(image[1:] != image[:-1])
    ends.append(np.c_[(i + 1) * width + j, (i + 1) * width + j + 1])
    sides.append(np.c_[image[i, j], image[i + 1, j]])
    i, j = np.nonzero(image[:, 1:] != image[:, :-1])
    ends.append(np.c_[i * width + j + 1, (i + 1) * width + j + 1])
    sides.append(np.c_[image[i, j], image[i, j + 1]])
    ends = np.concatenate(ends).tolist()
    sides = np.concatenate(sides).tolist()

    at: dict[int, list[int]] = {}
    for edge, (a, b) in enumerate(ends):
        at.setdefault(a, []).append(edge)
        at.setdefault(b, []).append(edge)
    used = bytearray(len(ends))

    def walk(start: int, edge: int):
        nodes = [start]
        first = edge
        while True:
            used[edge] = 1
            a, b = ends[edge]
            node = b if a == nodes[-1] else a
            nodes.append(node)
            following = at[node]
            if node == start or len(following) != 2:
                break
            edge = following[1] if following[0] == edge else following[0]
        # the padding shifted the image by one pixel
        points = np.array([divmod(n, width) for n in nodes], float) - 1
        closed = nodes[-1] == start and len(at[start]) == 2
        return points, sides[first][0], sides[first][1], closed

    chains = []
    for node, edges in at.items():
        if len(edges) != 2:
            chains += [walk(node, e) for e in edges if not used[e]]
    for node, edges in at.items():
        if not used[edges[0]]:
            chains.append(walk(node, edges[0]))
    return chains


def _rdp(points: np.ndarray, eps: float) -> np.ndarray:
    keep = np.zeros(len(points), bool)
    keep[[0, -1]] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d = points[b] - points[a]
        length = np.hypot(*d)
        q = points[a + 1:b] - points[a]
        if length > 1e-9:
            error = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / length
        else:
            error = np.hypot(q[:, 0], q[:, 1])
        k = int(error.argmax())
        # slopes must fit better than straight walls, or notches of a box become wedges
        run = np.abs(d)
        slanted = run.min() > _STRAIGHT * run.max()
        if error[k] > (eps * _SLOPE_FIT if slanted else eps):
            k += a + 1
            keep[k] = True
            stack += [(a, k), (k, b)]
    return np.flatnonzero(keep)


def _simplify(nodes: np.ndarray, closed: bool, eps: float) -> np.ndarray:
    """Straight segments fitted to a chain of pixel corners; open chains keep their ends."""
    middle = (nodes[1:] + nodes[:-1]) / 2
    if closed:
        start = int(np.hypot(*(middle - middle.mean(0)).T).argmax())
        middle = np.roll(middle, -start, 0)
        path = np.concatenate([middle, middle[:1]])
        far = int(np.hypot(*(path - path[0]).T).argmax())
        keys = np.unique(np.concatenate(
            [_rdp(path[:far + 1], eps), far + _rdp(path[far:], eps)]))
    else:
        path = np.concatenate([nodes[:1], middle, nodes[-1:]])
        keys = _rdp(path, eps)

    lines = []
    for a, b in zip(keys, keys[1:]):
        trim = max(0, min(2, (b - a) // 6))
        q = path[a + trim:b + 1 - trim]
        centre = q.mean(0)
        x, y = (q - centre).T
        angle = np.arctan2(2 * (x * y).sum(), (x * x).sum() - (y * y).sum()) / 2
        direction = np.array([np.cos(angle), np.sin(angle)])
        run = np.abs(path[b] - path[a])
        for axis in (0, 1):
            if run[axis] < _STRAIGHT * run[1 - axis]:
                direction = np.eye(2)[1 - axis]
                centre = centre.copy()
                centre[axis] = np.median(q[:, axis])
                break
        lines.append((centre, direction))

    def corner(first, second, origin):
        (c, d), (e, g) = first, second
        det = d[0] * g[1] - d[1] * g[0]
        if abs(det) > 0.12:
            t = ((e - c)[0] * g[1] - (e - c)[1] * g[0]) / det
            point = c + t * d
            if np.hypot(*(point - origin)) <= 2 * eps + 2:
                return point
        return origin

    inner = [corner(lines[i - 1], lines[i], path[keys[i]]) for i in range(1, len(lines))]
    if closed:
        first = corner(lines[-1], lines[0], path[0])
        return np.array([first, *inner, first])
    return np.array([path[0], *inner, path[-1]])


def _vector(chains, lines, pitch, below, size):
    """(shapes, []), or (None, chains) if their simplified borders cross, so that the regions
    are not well defined."""
    points, segments, origin = [], [], []
    for n, ((_, first, second, _), fitted_line) in enumerate(zip(chains, lines)):
        # fitted corners can lie a little outside the image
        line = np.clip(np.round(fitted_line / pitch), 0, size).astype(int)
        start = len(points)
        points += line.tolist()
        segments += [(start + k, start + k + 1, first, second) for k in range(len(line) - 1)]
        origin += [n] * (len(line) - 1)
    if not segments:
        return Shapes([], [], np.empty((0, 2), int)), []

    points = np.array(points)
    unique, index = np.unique(points, axis=0, return_inverse=True)
    index = index.ravel()
    segments = [(int(index[a]), int(index[b]), f, s) for a, b, f, s in segments]
    moved = unique.copy()
    if below is not None and len(below):
        distance, nearest = cKDTree(below).query(unique)
        close = distance <= _SNAP
        moved[close] = below[nearest[close]]
    _straighten(moved, segments, below)

    edges = [
        (tuple(moved[a].tolist()), tuple(moved[b].tolist()), f, s, n)
        for (a, b, f, s), n in zip(segments, origin) if not np.array_equal(moved[a], moved[b])
    ]
    if not edges:
        return Shapes([], [], moved), []
    # tiny slopes are noise: a step instead keeps boxes boxes
    for edge in [e for e in edges if _tiny(e)]:
        _step(edges, edge)
    _uncross(edges)
    edges = _node(edges)
    failed = _cross(edges)
    if failed:
        return None, failed
    edges, triangles, failed = _triangles(edges)
    if failed:
        return None, failed

    rects = []
    for label in sorted({l for e in edges for l in e[2:4] if l >= 0}):
        border = []
        for n, (a, b, first, second, _) in enumerate(edges):
            if (first == label) == (second == label):
                continue
            corner = triangles.get((n, label))
            border += [(a, b)] if corner is None else [(a, corner[0]), (corner[0], b)]
        rects += [(low, high, label) for low, high in _rectangles(border)]

    shapes = []
    for (n, label), (_, sign) in triangles.items():
        a, b = edges[n][:2]
        low = (min(a[0], b[0]), min(a[1], b[1]))
        high = (max(a[0], b[0]), max(a[1], b[1]))
        shapes.append((low, high, sign, label))
    # crossing tests miss borders that touch or run along each other
    if not _sound(edges, rects, shapes):
        return None, list(range(len(chains)))
    vertices = np.unique(np.array([p for e in edges for p in e[:2]]), axis=0)
    return Shapes(rects, shapes, vertices), []


def _straighten(points: np.ndarray, segments, below) -> None:
    """Give the ends of nearly axis-parallel edges one coordinate, that of the plate below
    if it has a wall there."""
    for axis in (0, 1):
        parent = list(range(len(points)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b, _, _ in segments:
            run = np.abs(points[b] - points[a])
            if run[axis] <= max(1, _STRAIGHT * run[1 - axis]) and run[1 - axis] > run[axis]:
                parent[find(a)] = find(b)
        groups: dict[int, list[int]] = {}
        for i in range(len(points)):
            groups.setdefault(find(i), []).append(i)
        walls = np.unique(below[:, axis]) if below is not None and len(below) else ()
        for members in groups.values():
            if len(members) < 2:
                continue
            value = int(np.round(np.median(points[members, axis])))
            for wall in walls:
                if abs(wall - value) <= 1:
                    value = int(wall)
                    break
            # the mirror plane stays where it is
            if any(points[i, axis] == 0 for i in members):
                value = 0
            points[members, axis] = value


def _crossing(edges) -> np.ndarray:
    """Pairs (i, j) of edges that cross each other in their inner parts."""
    p = np.array([e[0] for e in edges], np.int64)
    q = np.array([e[1] for e in edges], np.int64)
    d = q - p

    def splits(rows):
        # whether the ends of j lie on both sides of each edge i of the rows
        sides = []
        for point in (p, q):
            r = point[None, :] - p[rows, None]
            sides.append(np.sign(d[rows, None, 0] * r[..., 1] - d[rows, None, 1] * r[..., 0]))
        return sides[0] * sides[1] < 0

    def split_by(rows):
        # whether the ends of each edge i of the rows lie on both sides of j
        sides = []
        for point in (p, q):
            r = point[rows, None] - p[None, :]
            sides.append(np.sign(d[None, :, 0] * r[..., 1] - d[None, :, 1] * r[..., 0]))
        return sides[0] * sides[1] < 0

    # in blocks of rows: all pairs at once take much memory with thousands of edges
    found = [np.empty((0, 2), int)]
    for first in range(0, len(edges), _ROWS):
        rows = np.arange(first, min(first + _ROWS, len(edges)))
        both = np.argwhere(splits(rows) & split_by(rows))
        found.append(both + (first, 0))
    return np.concatenate(found)


def _cross(edges) -> list[int]:
    """Chains of the edges that cross another one in its inner part."""
    return sorted({edges[i][4] for i in np.unique(_crossing(edges)[:, 0])})


def _merged_intervals(intervals) -> list | None:
    """Sorted union of intervals that may touch; None if two of them overlap."""
    result: list = []
    for low, high in sorted(i for i in intervals if i[1] - i[0] > 1e-9):
        if result and low < result[-1][1] - 1e-9:
            return None
        if result and low <= result[-1][1] + 1e-9:
            result[-1] = (result[-1][0], high)
        else:
            result.append((low, high))
    return result


def _sound(edges, rects, triangles) -> bool:
    """Whether the pieces of every label fill exactly the polygon that its edges enclose,
    and no two pieces overlap.

    Compared along two vertical lines in every slab between neighbouring x coordinates: inside
    a slab all borders are straight and must not cross.
    """
    segments = np.array([(*a, *b) for a, b, *_ in edges], float).reshape(-1, 4)
    sides = [(first, second) for _, _, first, second, *_ in edges]
    labels = sorted({l for pair in sides for l in pair if l >= 0})
    boxes = np.array([(*low, *high) for low, high, _ in rects], float).reshape(-1, 4)
    corners = np.array([(*low, *high, *sign) for low, high, sign, _ in triangles], float)
    corners = corners.reshape(-1, 6)
    xs = np.unique(np.concatenate(
        [segments[:, 0], segments[:, 2], boxes[:, 0], boxes[:, 2], corners[:, 0], corners[:, 2]]))
    x0, y0, x1, y1 = segments.T

    for left, right in zip(xs, xs[1:]):
        for x in (left + (right - left) / 3, right - (right - left) / 3):
            spanning = np.flatnonzero((np.minimum(x0, x1) < x) & (x < np.maximum(x0, x1)))
            heights = y0[spanning] + (x - x0[spanning]) / (x1[spanning] - x0[spanning]) * (
                y1[spanning] - y0[spanning])
            crossed = sorted(zip(heights.tolist(), spanning.tolist()))

            pieces = [
                (label, (box[1], box[3]))
                for box, (_, _, label) in zip(boxes, rects) if box[0] < x < box[2]]
            for (ax, ay, bx, by, su, sv), (*_, label) in zip(corners, triangles):
                if ax < x < bx:
                    # share of the height left of the side that carries the right angle
                    share = (x - ax) / (bx - ax)
                    length = (by - ay) * (1 - share if su > 0 else share)
                    pieces.append(
                        (label, (ay, ay + length) if sv > 0 else (by - length, by)))

            everything = _merged_intervals([i for _, i in pieces])
            for label in [*labels, None]:  # None: the outline of the plate
                if label is None:
                    border = [h for h, n in crossed if (sides[n][0] < 0) != (sides[n][1] < 0)]
                    mine = everything
                else:
                    border = [h for h, n in crossed
                              if (sides[n][0] == label) != (sides[n][1] == label)]
                    mine = _merged_intervals([i for l, i in pieces if l == label])
                if len(border) % 2 or mine is None:
                    return False
                wanted = _merged_intervals(zip(border[::2], border[1::2]))
                if wanted is None or len(wanted) != len(mine) or any(
                        abs(u - v) > 1e-6 for a, b in zip(wanted, mine) for u, v in zip(a, b)):
                    return False
    return True


def _inside(point, border: np.ndarray) -> bool:
    x0, y0, x1, y1 = border.T
    crossing = (y0 > point[1]) != (y1 > point[1])
    at = x0[crossing] + (point[1] - y0[crossing]) * (x1[crossing] - x0[crossing]) / (
        y1[crossing] - y0[crossing])
    return bool(np.count_nonzero(at > point[0]) % 2)


def _enters(corners, p: np.ndarray, q: np.ndarray) -> bool:
    """Whether one of the segments p-q runs through the inside of a counter-clockwise triangle."""
    low, high = np.zeros(len(p)), np.ones(len(p))
    out = np.zeros(len(p), bool)
    for k in range(3):
        (ax, ay), (bx, by) = corners[k], corners[(k + 1) % 3]
        # positive outside
        f = (by - ay) * (p[:, 0] - ax) - (bx - ax) * (p[:, 1] - ay)
        g = (by - ay) * (q[:, 0] - ax) - (bx - ax) * (q[:, 1] - ay)
        out |= (f >= 0) & (g >= 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = f / (f - g)
        low = np.where((f >= 0) & (g < 0), np.maximum(low, t), low)
        high = np.where((g >= 0) & (f < 0), np.minimum(high, t), high)
    return bool((~out & (high - low > 1e-9)).any())


def _triangles(edges):
    """(edges, {(edge, label): (right corner, missing signs)}, []) with triangles that fit, or
    the chains that could not be fitted.

    A slanted edge whose triangle would leave its region is split, down to a step.
    """
    edges = list(edges)
    for _ in range(12):
        p = np.array([e[0] for e in edges])
        q = np.array([e[1] for e in edges])
        borders = {}
        for label in {l for e in edges for l in e[2:4] if l >= 0}:
            borders[label] = np.array(
                [(*a, *b) for a, b, f, s, _ in edges if (f == label) != (s == label)], float)
        found, accepted, bad = {}, [], set()
        for n, (a, b, first, second, _) in enumerate(edges):
            if a[0] == b[0] or a[1] == b[1]:
                continue
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            for label in (first, second):
                if label < 0 or first == second:
                    continue
                for c in ((a[0], b[1]), (b[0], a[1])):
                    # a point just off the edge, towards the corner; not on a lattice line
                    probe = (mid[0] + (c[0] - mid[0]) * 1.13e-3, mid[1] + (c[1] - mid[1]) * 0.97e-3)
                    if _inside(probe, borders[label]):
                        break
                else:
                    # the region is thinner than the triangle; coincident edges cancel out
                    if sum({e[0], e[1]} == {a, b} for e in edges) == 1:
                        bad.add(n)
                    continue
                corners = (a, b, c)
                if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0:
                    corners = (b, a, c)
                low = (min(a[0], b[0]), min(a[1], b[1]))
                high = (max(a[0], b[0]), max(a[1], b[1]))
                if _enters(corners, p, q) or any(
                    l[0] < high[0] and low[0] < h[0] and l[1] < high[1] and low[1] < h[1]
                    and merge.common_area(corners, other) > 1e-6
                    for l, h, other in accepted
                ):
                    bad.add(n)
                    continue
                accepted.append((low, high, corners))
                sign = tuple(1 if c[k] == low[k] else -1 for k in (0, 1))
                found[n, label] = c, sign
        if not bad:
            return edges, found, []
        failed = sorted({edges[n][4] for n in bad})
        for edge in [edges[n] for n in sorted(bad)]:
            _split(edges, edge)
    return edges, {}, failed


def _split(edges: list, edge) -> None:
    """Replace a slanted edge by two that cross nothing: at a lattice point near its middle,
    or as a step."""
    a, b = edge[:2]
    points = [
        (x, y)
        for x in ((a[0] + b[0]) // 2, (a[0] + b[0] + 1) // 2)
        for y in ((a[1] + b[1]) // 2, (a[1] + b[1] + 1) // 2)
    ]
    if max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= 3:
        points = []
    at = edges.index(edge)
    for m in [*points, (a[0], b[1]), (b[0], a[1])]:
        halves = [(p, q, *edge[2:]) for p, q in ((a, m), (m, b)) if p != q]
        others = edges[:at] + edges[at + 1:]
        if not _cross_with(halves, others):
            edges[at:at + 1] = halves
            return


def _uncross(edges: list) -> None:
    """Where two edges cross, lead the longer one through the nearer end of the other one."""
    for _ in range(20):
        pairs = _crossing(edges)
        if not len(pairs):
            return

        def length(n):
            return math.dist(*edges[n][:2])

        long, short = sorted(pairs[0].tolist(), key=lambda n: -length(n))
        a, b = edges[long][:2]
        m = min(edges[short][:2], key=lambda e: abs(
            (b[0] - a[0]) * (e[1] - a[1]) - (b[1] - a[1]) * (e[0] - a[0])))
        edges[long:long + 1] = [(a, m, *edges[long][2:]), (m, b, *edges[long][2:])]


def _node(edges: list) -> list:
    """Split the edges at vertices that lie on them; edges that then coincide become one.

    Borders that were rounded onto each other leave a region without width between them.
    """
    points = np.unique(np.array([p for e in edges for p in e[:2]]), axis=0)
    together: dict = {}
    for a, b, first, second, chain in edges:
        r = points - a
        dx, dy = b[0] - a[0], b[1] - a[1]
        along = r[:, 0] * dx + r[:, 1] * dy
        on = (r[:, 0] * dy == r[:, 1] * dx) & (along > 0) & (along < dx * dx + dy * dy)
        inner = points[on][np.argsort(along[on])]
        path = [a, *map(tuple, inner.tolist()), b]
        for p, q in zip(path, path[1:]):
            # a label has this edge on its border if it is on an odd number of sides
            labels = {first} ^ {second}
            entry = together.setdefault(frozenset((p, q)), [p, q, set(), chain])
            entry[2] ^= labels
    result = []
    for p, q, labels, chain in together.values():
        pairs = sorted(labels)
        result += [(p, q, *pairs[i:i + 2], chain) for i in range(0, len(pairs), 2)]
    return result


def _tiny(edge) -> bool:
    across = abs(edge[0][0] - edge[1][0]), abs(edge[0][1] - edge[1][1])
    return min(across) > 0 and max(across) <= _TINY


def _step(edges: list, edge) -> None:
    a, b = edge[:2]
    at = edges.index(edge)

    def straight_on(m):
        # how many neighbouring edges the step continues without a corner
        count = 0
        for end, other in ((a, b), (b, a)):
            axis = 0 if m[0] == end[0] else 1
            count += any(
                e is not edge and end in e[:2] and e[0][axis] == e[1][axis] for e in edges)
        return count

    for m in sorted(((a[0], b[1]), (b[0], a[1])), key=straight_on, reverse=True):
        halves = [(a, m, *edge[2:]), (m, b, *edge[2:])]
        if not _cross_with(halves, edges[:at] + edges[at + 1:]):
            edges[at:at + 1] = halves
            return


def _cross_with(new, edges) -> bool:
    p = np.array([e[0] for e in edges], np.int64).reshape(-1, 2)
    q = np.array([e[1] for e in edges], np.int64).reshape(-1, 2)
    for first, second, *_ in new:
        a, b = np.array(first), np.array(second)
        d, e = b - a, q - p
        side_p = np.sign(d[0] * (p - a)[:, 1] - d[1] * (p - a)[:, 0])
        side_q = np.sign(d[0] * (q - a)[:, 1] - d[1] * (q - a)[:, 0])
        side_a = np.sign(e[:, 0] * (a - p)[:, 1] - e[:, 1] * (a - p)[:, 0])
        side_b = np.sign(e[:, 0] * (b - p)[:, 1] - e[:, 1] * (b - p)[:, 0])
        if ((side_p * side_q < 0) & (side_a * side_b < 0)).any():
            return True
    return False


def _rectangles(border):
    """Rectangles that fill a rectilinear region, given by the segments of its border."""
    vertical = [(a[0], min(a[1], b[1]), max(a[1], b[1])) for a, b in border
                if a[0] == b[0] and a[1] != b[1]]
    if not vertical:
        return []
    xs = np.unique([v[0] for v in vertical])
    ys = np.unique([y for v in vertical for y in v[1:]])
    mask = np.zeros((len(xs), len(ys) - 1), bool)
    for x, y0, y1 in vertical:
        mask[np.searchsorted(xs, x), np.searchsorted(ys, y0):np.searchsorted(ys, y1)] ^= True
    mask = np.logical_xor.accumulate(mask, 0)[:-1]
    return [
        ((int(xs[i0]), int(ys[j0])), (int(xs[i1]), int(ys[j1])))
        for i0, i1, j0, j1 in cover(mask)
    ]


def cover(mask: np.ndarray):
    """Split a 2D mask into rectangles (i0, i1, j0, j1): runs, joined where they repeat.

    The direction with fewer rectangles is taken.
    """
    best = None
    for swap in (False, True):
        grid = mask.T if swap else mask
        padded = np.zeros((grid.shape[0], grid.shape[1] + 2), np.int8)
        padded[:, 1:-1] = grid
        step = np.diff(padded, axis=1)
        rows, starts = np.nonzero(step == 1)
        stops = np.nonzero(step == -1)[1]
        open_: dict[tuple[int, int], list[int]] = {}
        found = []
        for row, start, stop in zip(rows.tolist(), starts.tolist(), stops.tolist()):
            run = open_.get((start, stop))
            if run is not None and run[1] == row:
                run[1] = row + 1
            else:
                run = open_[start, stop] = [row, row + 1]
                found.append((run, start, stop))
        result = [
            (start, stop, run[0], run[1]) if swap else (run[0], run[1], start, stop)
            for run, start, stop in found
        ]
        if best is None or len(result) < len(best):
            best = result
    return best


def _cells(labels: np.ndarray, pitch) -> Shapes:
    """Rectangles from the lattice cells, without any slanted edge."""
    cells = [max(1, int(np.ceil(n / p - 0.5))) for n, p in zip(labels.shape, pitch)]
    u, v = (
        np.clip(((np.arange(c)[:, None] + (np.arange(3) + 0.5) / 3) * p).astype(int), 0, n - 1)
        for c, p, n in zip(cells, pitch, labels.shape))
    samples = labels[u[:, None, :, None], v[None, :, None, :]].reshape(*cells, 9)
    present = sorted(set(labels[labels >= 0].tolist()))
    if not present:
        return Shapes([], [], np.empty((0, 2), int))
    votes = np.stack([(samples == k).sum(-1) for k in present], -1)
    value = np.where(votes.sum(-1) >= 4, np.array(present)[votes.argmax(-1)], -1)
    rects = [
        ((i0, j0), (i1, j1), label)
        for label in present for i0, i1, j0, j1 in cover(value == label)
    ]
    corners = [p for low, high, _ in rects for p in (low, high)]
    return Shapes(rects, [], np.unique(np.array(corners), axis=0) if corners else np.empty((0, 2), int))
