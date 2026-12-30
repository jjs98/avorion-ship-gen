"""Large flat sides in two colours, such as the wings of a fighter, with straight borders.

Colour fields (see decals.py) are rectangles, so slanted struts become stairs. If a picture shows
a flat side of the ship from the front, and one colour lies on it in simple shapes, the side gets
the other colour and those shapes as thin prisms. The back of a thin wing, which no picture
shows, looks the same.
"""

from dataclasses import replace

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from avogen.blockshapes import block_vertices
from avogen.build import colors
from avogen.build.solver import HULL_TYPES
from avogen.shipfile import Block

# cells of the raster of a side along the longest side of the ship
_CELLS = 160
# a side covers at least this share of what the ship shows from there
_LARGE = 0.3
# a sample belongs to a face this close to it (share of the length) that it faces this much
_CLOSE, _FACING = 0.03, 0.9
_SEEN = 0.5  # share of the cells of a side that the pictures show
# the two colours differ by this much brightness (CIELAB), and each has this share of the side
_APART, _SHARE = 25.0, 0.12
_BLUR = 0.7  # of the samples, in cells
# smallest shape, as a share of the side; a shape is this much like its convex hull, and all of
# them together like what is seen
_SMALL, _CONVEX, _ALIKE = 0.004, 0.88, 0.85
_SIMPLER = 0.02  # share of its area that a shape may change for one corner less
_THIN = 0.12  # a wing is at most this thick, as a share of the length of the ship
_BACK = 0.5  # and its back has at least this share of the size of its front
_HALVED = 3  # how often its slopes are halved
_FILLED = 0.93  # a wing that fills this much of its convex outline gets straight edges
# shades of the paint differ by less than this in hue (CIELAB a, b); those much darker are
# shadows if they cover at most this share
_HUE, _SHADOW = 12.0, 0.4
_HELD = 0.6  # share of a part of a shape that must lie on the side
_SAME = 6.0  # a colour of the ship this close (CIELAB) is meant
_FINEST = 1 / 400  # share of the ship: smaller parts of a shape are left out


def prisms(outlines: list, least: float) -> list[tuple]:
    """(u0, u1, v0, v1, corner) of right triangles and rectangles that make up a polygon with
    these outlines (inner ones are holes); corner: signs of the corner a triangle lacks, None
    of a rectangle. Of the two ways to cut the one with fewer pieces; none is lower than least."""
    ways = []
    for swap in (False, True):
        edges = [(a[::-1], b[::-1]) if swap else (a, b) for line in outlines
                 for a, b in zip(line, np.roll(line, -1, 0))]
        edges = [(a, b) if a[1] < b[1] else (b, a) for a, b in edges if a[1] != b[1]]
        levels = sorted({float(p[1]) for edge in edges for p in edge})
        found: list[tuple] = []
        for low, high in zip(levels, levels[1:]):
            if high - low < least / 4:
                continue

            def at(edge, level):
                (u0, v0), (u1, v1) = edge
                return u0 + (u1 - u0) * (level - v0) / (v1 - v0)

            here = sorted(((at(e, low), at(e, high)) for e in edges
                           if e[0][1] <= low and e[1][1] >= high), key=sum)
            for left, right in zip(here[::2], here[1::2]):
                _slab(low, high, *left, *right, least, found)
        ways.append([(c, d, a, b, corner and corner[::-1]) for a, b, c, d, corner in found]
                    if swap else found)
    return min(ways, key=len)


def _slab(low, high, a0, a1, b0, b1, least, found) -> None:
    """A trapezoid from the edge a to the edge b; 0 is at low, 1 at high."""
    left, right = max(a0, a1), min(b0, b1)
    if right < left - 1e-9:  # both edges lean the same way: lower parts have room between them
        if high - low >= 2 * least:
            middle, a, b = (low + high) / 2, (a0 + a1) / 2, (b0 + b1) / 2
            _slab(low, middle, a0, a, b0, b, least, found)
            _slab(middle, high, a, a1, b, b1, least, found)
        elif (b0 + b1 - a0 - a1) / 2 > least / 2:
            found.append(((a0 + a1) / 2, (b0 + b1) / 2, low, high, None))
        return
    if right - left > least / 10:
        found.append((left, right, low, high, None))
    if left - min(a0, a1) > least / 10:
        found.append((min(a0, a1), left, low, high, (-1, 1 if a0 < a1 else -1)))
    if max(b0, b1) - right > least / 10:
        found.append((right, max(b0, b1), low, high, (1, 1 if b0 > b1 else -1)))


def roomy(shape: list, times: int) -> list[tuple]:
    """The same prisms with each triangle halved so often along its slope: the rectangles that
    this leaves behind the slope have room for functional blocks."""
    for _ in range(times):
        result = []
        for piece in shape:
            u0, u1, v0, v1, corner = piece
            if corner is None:
                result.append(piece)
                continue
            us, vs = (u0, (u0 + u1) / 2, u1), (v0, (v0 + v1) / 2, v1)
            for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
                near = (i == (corner[0] > 0)) + (j == (corner[1] > 0))
                if near < 2:
                    result.append((*us[i:i + 2], *vs[j:j + 2], corner if near else None))
        shape = result
    return shape


def extruded(shape: list, axis: int, low: float, high: float, types: dict, colour: str) -> list:
    """Blocks with these prisms (in the two other axes, in order) from low to high."""
    from avogen.build.plates import _orientations  # it imports this module

    result = []
    for u0, u1, v0, v1, corner in shape:
        look, up = _orientations()[(axis, *corner)] if corner else (1, 3)
        lower, upper = [u0, v0], [u1, v1]
        lower.insert(axis, low)
        upper.insert(axis, high)
        result.append(Block(
            id=0, parent=-1, lower=tuple(map(float, lower)), upper=tuple(map(float, upper)),
            type=types["Edge" if corner else "Box"], material=0, look=look, up=up, color=colour))
    return result


def build(blocks: list[Block], fields: int, dense, thickness: float) -> tuple:
    """(blocks, how many of the last ones are thin fields) with such shapes on the left and
    right sides of a symmetric ship. dense: (points in ship coordinates, normals, colours,
    weights) of its surface."""
    firm, thin = blocks[:len(blocks) - fields], blocks[len(blocks) - fields:]
    low = np.min([b.lower for b in firm], 0)[1:]
    high = np.max([b.upper for b in firm], 0)[1:]
    length = float((high - low).max())
    cell = length / _CELLS
    count = np.maximum(np.ceil((high - low) / cell - 1e-6).astype(int), 1)

    def cells(block):
        """The cells whose centre the block covers."""
        a, b = (np.maximum(np.round((np.array(v[1:]) - low) / cell).astype(int), 0)
                for v in (block.lower, block.upper))
        return slice(a[0], b[0]), slice(a[1], b[1])

    outer = _plane(firm, cells, count, length)
    if outer is None:
        return blocks, fields
    face = _face(firm, outer, 1, cells, count)[0]
    seen = _seen(dense, outer, low, cell, count, length)
    found = _shapes(seen, face, cell)
    if found is None:
        return blocks, fields
    base, colour, polygons = found
    polygons = [p * cell + low for p in polygons]

    base = _known(base, firm)
    # exactly there: things that do not touch do not hold
    outer = next(b.upper[0] for b in firm if abs(b.upper[0] - outer) < 1e-6)
    # the back of a wing: the largest flat side behind, if there is one
    backs = {}
    for b in firm:
        if 0 < b.lower[0] < outer and outer - b.lower[0] <= _THIN * length:
            backs.setdefault(round(b.lower[0], 6), b.lower[0])
    inner = max(backs.values(), default=None,
                key=lambda plane: _face(firm, plane, -1, cells, count)[0].sum())
    if inner is not None and _face(firm, inner, -1, cells, count)[0].sum() < _BACK * face.sum():
        inner = None

    def panel(block):
        """Whether the block is a part of the wing, not of what is fixed to it."""
        a, b = sorted((abs(block.lower[0]), abs(block.upper[0])))
        if block.lower[0] < 0 < block.upper[0] or b > outer + 1e-6:
            return False
        return abs(b - outer) < 1e-6 if inner is None else a >= inner - 1e-6

    def on(block, plane):
        return min(abs(abs(v) - plane) for v in (block.lower[0], block.upper[0])) < 1e-6

    wing = [b for b in firm if panel(b)]
    rest = [b for b in firm if not panel(b)]
    if inner is not None:
        wing = _smooth(wing, rest, inner, outer, length) or wing
    planes = [(outer, 1)] + ([(inner, -1)] if inner is not None else [])
    thin = [b for b in thin if not any(
        on(b, plane) and b.size[0] <= 1.5 * thickness for plane, _ in planes)]
    rest, thin = _without_shadows(rest, thin, base)
    firm = [replace(b, color=base) for b in wing] + rest
    added = []
    for plane, way in planes:
        ends = sorted((plane, plane + way * thickness))
        free, _ = _face(firm, plane, way, cells, count)
        obstacles = [(b.lower[1], b.upper[1], b.lower[2], b.upper[2]) for b in firm + thin
                     if b.lower[0] < ends[1] - 1e-6 and b.upper[0] > ends[0] + 1e-6]
        # the same plane on the other side, which may differ in the last digits
        other = min((v for b in firm for v in (b.lower[0], b.upper[0])),
                    key=lambda v: abs(v + plane))
        for shape in polygons:
            fitted = [part for piece in prisms([shape], length * _FINEST)
                      for part in _fitted(piece, obstacles, free, low, cell)]
            kept = extruded(fitted, 0, *ends, HULL_TYPES, colour)
            added += kept + [_mirrored(b, plane, other) for b in kept]
    return firm + thin + added, len(thin) + len(added)


def _smooth(wing, rest, inner: float, outer: float, length: float) -> list[Block] | None:
    """The wings on both sides with straight edges, None if they have another shape."""
    own = [b for b in wing if b.lower[0] > 0]
    if any(b.lower[0] < outer - 1e-6 and b.upper[0] > inner + 1e-6 for b in rest):
        return None  # something goes into the wing
    points = np.concatenate([block_vertices(b) for b in own])[:, 1:]
    around = ConvexHull(points)
    volume = sum(float(np.prod(b.size)) / (1 if b.type == HULL_TYPES["Box"] else 2) for b in own)
    if volume < _FILLED * around.volume * (outer - inner):
        return None
    corners = _simpler(around.points[around.vertices], around.volume)
    shape = roomy(prisms([corners], length * _FINEST), _HALVED)
    made = extruded(shape, 0, inner, outer, HULL_TYPES, "")
    ends = [min((v for b in wing for v in (b.lower[0], b.upper[0])), key=lambda v: abs(v + at))
            for at in (outer, inner)]
    return made + [replace(b, lower=(ends[0], *b.lower[1:]), upper=(ends[1], *b.upper[1:]))
                   for b in made]


def _without_shadows(blocks, thin, base: str) -> tuple:
    """(blocks, fields) of the rest of the ship in the paint of the frame of the wings: darker
    shades of it are shadows in the pictures, unless they cover a large part."""
    def lab(colour):
        return colors._lab(np.array([[int(colour[k:k + 2], 16) for k in (2, 4, 6)]], float))[0]

    paint = lab(base)
    shades = {c for c in {b.color for b in (*blocks, *thin)}
              if (lab(c)[0] < paint[0] - _SAME) and np.hypot(*(lab(c) - paint)[1:]) < _HUE}

    def size(block):
        return float(np.prod(sorted(block.size)[1:]))

    plain = [b for b in blocks if b.type in HULL_TYPES.values()]
    black = sum(size(b) for b in (*plain, *thin)
                if b.color in shades and lab(b.color)[0] < paint[0] - _APART)
    if black > _SHADOW * sum(map(size, plain)):
        return blocks, thin
    return ([replace(b, color=base) if b in plain and b.color in shades else b for b in blocks],
            [b for b in thin if b.color not in shades])


def _plane(firm, cells, count, length) -> float | None:
    """x of the outermost large flat side."""
    sizes: dict[float, float] = {}
    shown = np.zeros(count, bool)
    for b in firm:
        if b.upper[0] > 0:
            shown[cells(b)] = True
            sizes[round(b.upper[0], 6)] = 0
    for plane in sorted(sizes, reverse=True):
        if _face(firm, plane, 1, cells, count)[0].sum() >= _LARGE * shown.sum():
            return plane
    return None


def _face(firm, plane: float, way: int, cells, count) -> tuple:
    """(the cells of the side at x = plane that nothing covers, those that something covers)."""
    face, over = np.zeros(count, bool), np.zeros(count, bool)
    for b in firm:
        near, far = (b.upper[0], b.lower[0]) if way > 0 else (b.lower[0], b.upper[0])
        if abs(near - plane) < 1e-5:
            face[cells(b)] = True
        elif (near - plane) * way > 1e-5 and (far - plane) * way < 1e-5:
            over[cells(b)] = True
    return face & ~over, over


def _seen(dense, plane, low, cell, count, length) -> tuple:
    """(brightness of the cells, their colours, weights) that the pictures show at the side."""
    points, normals, rgb, weights = dense
    # both sides look alike
    here = (normals[:, 0] * np.sign(points[:, 0]) >= _FACING) & (
        np.abs(np.abs(points[:, 0]) - plane) <= _CLOSE * length)
    index = np.floor((points[here][:, 1:] - low) / cell).astype(int)
    inside = ((index >= 0) & (index < count)).all(1)
    index, rgb, weights = index[inside], rgb[here][inside], weights[here][inside]
    sums = np.zeros((4, *count))
    for k, values in enumerate((*rgb.T, np.ones(len(rgb)))):
        np.add.at(sums[k], tuple(index.T), values * weights)
    sums = np.stack([ndimage.gaussian_filter(s, _BLUR) for s in sums])
    return sums[:3] / np.maximum(sums[3], 1e-9), sums[3]


def _shapes(seen, face, cell) -> tuple | None:
    """(colour of the side, colour of the shapes, their corners in cells), None if the side
    does not look like that."""
    rgb, weights = seen
    known = weights > 0.02 * max(weights.max(), 1e-9)
    if not face.any() or known[face].mean() < _SEEN:
        return None
    near = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    rgb = rgb[(slice(None), *near)]
    light = colors._lab(rgb.reshape(3, -1).T)[:, 0].reshape(face.shape)
    # two groups by brightness
    border = float(np.mean(np.percentile(light[face], (5, 95))))
    for _ in range(20):
        dark, bright = light[face & (light < border)], light[face & (light >= border)]
        if not len(dark) or not len(bright):
            return None
        border = float(np.median(dark) + np.median(bright)) / 2
    if np.median(bright) - np.median(dark) < _APART:
        return None
    if min(len(dark), len(bright)) < _SHARE * face.sum():
        return None
    best = None
    for own in (light < border, light >= border):
        own = own & face
        labels, number = ndimage.label(ndimage.binary_opening(own, np.ones((2, 2))))
        shapes, drawn = [], np.zeros(face.shape, bool)
        for k in range(1, number + 1):
            part = labels == k
            if part.sum() < _SMALL * face.sum():
                continue
            part = ndimage.binary_fill_holes(part)
            polygon = _polygon(part)
            if polygon is None:
                break
            inside = _inside(polygon, face.shape)
            if (inside & part).sum() < _CONVEX * (inside | part).sum():
                break
            shapes.append(polygon)
            drawn |= inside
        else:
            alike = (drawn & own).sum() / max((drawn & face | own).sum(), 1)
            if shapes and alike >= _ALIKE and (best is None or alike > best[0]):
                best = alike, own, shapes
    if best is None:
        return None
    _, own, shapes = best
    core = ndimage.binary_erosion(own, iterations=2)
    rest = ndimage.binary_erosion(face & ~own)
    if not core.any() or not rest.any():
        return None
    base, colour = ("ff%02x%02x%02x" % tuple(
        int(round(v)) for v in np.median(rgb[:, where], 1)) for where in (rest, core))
    return base, colour, shapes


def _polygon(part: np.ndarray) -> np.ndarray | None:
    """Corners of the convex hull of these cells, as few as show it well."""
    at = np.argwhere(part)
    try:
        # the corners of the cells, drawn in a little: the hull runs over the tips of stairs
        hull = ConvexHull(np.concatenate([at + d for d in ((.2, .2), (.2, .8), (.8, .2), (.8, .8))]))
    except QhullError:
        return None
    corners = hull.points[hull.vertices]
    return _simpler(corners, hull.volume)


def _simpler(corners: np.ndarray, area: float) -> np.ndarray:
    """A convex polygon with as few corners as show it well."""
    while len(corners) > 3:
        ways = []
        for k in range(len(corners)):
            a, b, c, d = (corners[(k + i) % len(corners)] for i in range(-1, 3))
            # without the corner b, or without the edge from b to c
            ways.append((_area(a, b, c), k, None))
            u, w = b - a, c - d
            cross = u[0] * w[1] - u[1] * w[0]
            if abs(cross) > 1e-9 and len(corners) > 4:
                t = ((d - a)[0] * w[1] - (d - a)[1] * w[0]) / cross
                tip = a + t * u
                if t > 1 and (tip - d) @ w > w @ w:
                    ways.append((_area(b, tip, c), k, tip))
        cost, k, tip = min(ways, key=lambda way: way[0])
        if cost > _SIMPLER * area:
            break
        corners = corners.copy()
        if tip is not None:
            corners[(k + 1) % len(corners)] = tip
        corners = np.delete(corners, k, 0)
    return corners


def _area(a, b, c) -> float:
    return abs(float((b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0])) / 2


def _inside(corners: np.ndarray, shape) -> np.ndarray:
    """The cells whose centre lies in this convex polygon (counterclockwise)."""
    u, v = np.ogrid[:shape[0], :shape[1]]
    result = np.ones(shape, bool)
    for (a, b), (c, d) in zip(corners, np.roll(corners, -1, 0)):
        result &= (c - a) * (v + 0.5 - b) - (d - b) * (u + 0.5 - a) >= 0
    return result


def _known(colour: str, firm) -> str:
    """The nearest of the colours of the ship if it is about the same."""
    names = sorted({b.color for b in firm})
    values = colors._lab(np.array([[int(c[k:k + 2], 16) for k in (2, 4, 6)]
                                   for c in (colour, *names)], float))
    far = np.linalg.norm(values[1:] - values[0], axis=1)
    return names[far.argmin()] if far.min() <= _SAME else colour


def _fitted(piece: tuple, obstacles: list, free, low, cell, depth: int = 4) -> list[tuple]:
    """The parts of a prism that lie on the side, beside these rectangles (u0, u1, v0, v1)."""
    u0, u1, v0, v1, corner = piece
    if min(u1 - u0, v1 - v0) < cell / 8:
        return []
    near = [o for o in obstacles
            if min(u1, o[1]) - max(u0, o[0]) > 1e-6 and min(v1, o[3]) - max(v0, o[2]) > 1e-6]
    if corner:
        def beyond(o):
            """Whether the corner of the rectangle that is nearest to the full one is outside."""
            u = (o[0] - u0 if corner[0] > 0 else u1 - o[1]) / (u1 - u0)
            v = (o[2] - v0 if corner[1] > 0 else v1 - o[3]) / (v1 - v0)
            return max(u, 0) + max(v, 0) >= 1

        near = [o for o in near if not beyond(o)]
        if near:
            if not depth:
                return []
            # half as large: a rectangle at the full corner and two triangles
            u, v = (u0 + u1) / 2, (v0 + v1) / 2
            us, vs = ((u0, u), (u, u1))[::corner[0]], ((v0, v), (v, v1))[::corner[1]]
            parts = [(*us[0], *vs[0], None), (*us[1], *vs[0], corner), (*us[0], *vs[1], corner)]
            return [rest for part in parts
                    for rest in _fitted(part, near, free, low, cell, depth - 1)]
    elif near:
        a, b, c, d = near[0]
        parts = [(u0, min(a, u1), v0, v1), (max(b, u0), u1, v0, v1),
                 (max(a, u0), min(b, u1), v0, min(c, v1)), (max(a, u0), min(b, u1), max(d, v0), v1)]
        return [rest for part in parts if part[0] < part[1] and part[2] < part[3]
                for rest in _fitted((*part, None), near[1:], free, low, cell, depth)]
    a, b = (np.maximum(np.round((np.array(at) - low) / cell).astype(int), 0)
            for at in ((u0, v0), (u1, v1)))
    here = free[a[0]:b[0], a[1]:b[1]]
    inside = np.ones(here.shape, bool)
    if corner and here.size:
        u, v = ((np.arange(n) + 0.5) / n * sign for n, sign in zip(here.shape, corner))
        inside = (u + (corner[0] < 0))[:, None] + (v + (corner[1] < 0))[None] <= 1
    return [piece] if not inside.any() or here[inside].mean() >= _HELD else []


def _mirrored(block: Block, plane: float, other: float) -> Block:
    """On the other side, where that plane is at x = other: a prism along x has the same cross
    section there."""
    ends = [other if v == plane else -v for v in (block.upper[0], block.lower[0])]
    return replace(block, lower=(ends[0], *block.lower[1:]), upper=(ends[1], *block.upper[1:]))
