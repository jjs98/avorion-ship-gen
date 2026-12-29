"""Slopes over the steps between the plates, so that terraces read as one surface.

Works on the pieces of plates.py. A ramp is a wedge that leans on the side of a plate and ends
at the edge of the one below. Where ramps meet, and where the outline of a plate runs diagonally
over a step, blocks with a pointed corner close the gap. Such a piece has instead of a wedge
(name of the shape, its corners as signs per axis).
"""

import functools
import itertools
from collections import defaultdict

import numpy as np

from avogen.blockshapes import block_vertices
from avogen.build import solver
from avogen.shipfile import Block

# a ramp is at most this many times as long as high; on longer steps it is a short bevel
_RATIO, _BEVEL = 9, 2
# and at most this many times as high as long
_STEEP = 9
_LEAST = 2  # shortest ramp, in lattice units
# a ramp over more cells than this has to follow the ship: this share of its cells is inside
_LARGE, _INSIDE = 6, 0.08
# and it buries at most so much free room, as a share of the ship's length: no filled gaps
_BURIED = 0.02
# ramps in a groove are hardly seen: they come after the others
_GROOVE = 0.2
_FREE = 3  # empty cells around the ship


def is_corner(wedge) -> bool:
    return bool(wedge) and isinstance(wedge[0], str)


@functools.cache
def orientation(wedge) -> tuple[int, int]:
    """(look, up) of a piece with a pointed corner."""
    name, corners = wedge
    for look in range(6):
        for up in range(6):
            if look // 2 == up // 2:
                continue
            block = Block(0, -1, (-1,) * 3, (1,) * 3, solver.HULL_TYPES[name], 0, look, up, "")
            if tuple(sorted(tuple(int(v) for v in p) for p in block_vertices(block))) == corners:
                return look, up
    raise ValueError(f"{name}: {corners}")


def flipped(wedge):
    """The shape mirrored in x."""
    if is_corner(wedge):
        return wedge[0], tuple(sorted((-x, y, z) for x, y, z in wedge[1]))
    return (wedge[0], -wedge[1], wedge[2]) if wedge and wedge[0] != 0 else wedge


_CUBE = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]


def _inner(missing) -> tuple:
    """A box without one corner."""
    return "InnerCorner", tuple(sorted(c for c in _CUBE if c != tuple(missing)))


def _outer(axis: int, foot: int, apex) -> tuple:
    """A pyramid on the side `foot` of the axis with its tip over the corner `apex`."""
    return "OuterCorner", tuple(sorted(
        [c for c in _CUBE if c[axis] == foot] + [tuple(apex)]))


def _tip(foot) -> tuple:
    """The corner `foot` of a box with its three neighbours."""
    return "Corner", tuple(sorted(
        c for c in _CUBE if sum(a != b for a, b in zip(c, foot)) <= 1))


def smooth(pieces: list, symmetric: bool, most: int, hull=None, inside=None) -> tuple[list, dict]:
    """(new pieces, at most `most`; pieces of the hull that change -> what they become).

    hull: the pieces that may get ramps, all others are only in the way; those of a symmetric
    ship are exactly mirrored, and so is the result. inside: share of every lattice cell that is
    inside the ship, from x = 0 on.
    """
    hull = pieces if hull is None else [p for p in pieces if p in hull]
    if not hull or most <= 0:
        return [], {}
    low = np.min([p[0] for p in pieces], 0) - _FREE
    high = np.max([p[1] for p in pieces], 0) + _FREE
    if symmetric:
        high[0] = max(high[0], -low[0])
        low[0] = -high[0]
    solid = np.zeros(high - low, bool)  # boxes of the hull, which can carry a ramp
    count = np.zeros(solid.shape, np.uint8)  # pieces in a cell
    colour = np.zeros(solid.shape, np.int16)
    for piece in pieces:
        region = _region(piece, low)
        count[region] += 1
        colour[region] = piece[3]
    ground = np.zeros(solid.shape, bool)  # cells with their centre in the hull
    for piece in hull:
        region = _region(piece, low)
        if not piece[2]:
            solid[region] = ground[region] = True
        else:
            ground[region] |= _below(*(b - a for a, b in zip(*piece[:2])), wedge=piece[2])
    busy = count > 0
    if symmetric:
        busy |= busy[::-1]

    changed = _diagonals(hull, solid, count, low)
    # most ramps are found twice, from the wall and from the ledge
    found = {}
    for long, axis, side in itertools.permutations(range(3)):
        for up in (1, -1):
            for out in (1, -1):
                for ramp in _ramps(long, axis, side, up, out, solid, busy, colour, inside, low):
                    key = *ramp["lower"], *ramp["upper"], _wedge(ramp)
                    found.setdefault(key, ramp)
    ramps = list(found.values())
    for ramp in ramps:  # a corner may stand on another ramp
        size = np.subtract(ramp["upper"], ramp["lower"])
        region = tuple(slice(a, b) for a, b in zip(ramp["lower"], ramp["upper"]))
        ground[region] |= _below(*size, wedge=_wedge(ramp))
    slants = [slant for piece in changed.values() for slant in _slants(piece, low)]
    return _chosen(ramps, slants, solid, ground, busy, low, symmetric, most), changed


def _below(*size, wedge) -> np.ndarray:
    """Cells of a box whose centre is in its half without the edge of the wedge."""
    shares = [0, 0, 0]
    for k, sign in zip((k for k in range(3) if k != wedge[0]), wedge[1:]):
        t = (np.arange(size[k]) + 0.5) / size[k]
        shares[k] = (t if sign > 0 else t[::-1]).reshape([-1 if i == k else 1 for i in range(3)])
    return np.broadcast_to(shares[0] + shares[1] + shares[2] <= 1 + 1e-9, size)


def _region(piece, low) -> tuple:
    return tuple(slice(int(a - o), int(b - o)) for a, b, o in zip(piece[0], piece[1], low))


def _diagonals(hull: list, solid, count, low) -> dict:
    """Wedges in the outline of a plate that stand on the plate below: their free half slopes
    down to it as well."""
    changed = {}
    for piece in hull:
        lower, upper, wedge, colour = piece
        if not wedge:
            continue
        axis = wedge[0]
        region = _region(piece, low)
        if (count[region] > 1).any():  # the other half is another block
            continue
        first, last = (list(region) for _ in range(2))
        first[axis] = slice(region[axis].start - 1, region[axis].start)
        last[axis] = slice(region[axis].stop, region[axis].stop + 1)
        stands = [solid[tuple(side)].all() for side in (first, last)]
        if stands[0] == stands[1] or count[tuple(last if stands[0] else first)].all():
            continue
        missing = [0, 0, 0]
        missing[axis] = 1 if stands[0] else -1
        others = [k for k in range(3) if k != axis]
        for k, sign in zip(others, wedge[1:]):
            missing[k] = sign
        changed[piece] = (lower, upper, _inner(missing), colour)
    return changed


def _slants(piece, low) -> list:
    """The two sides of a box without a corner on which it ends like a ramp."""
    lower, upper, (_, corners), colour = piece
    missing = next(c for c in _CUBE if c not in corners)
    # any axis: ramps of its neighbours may rise along each
    return [{
        "lower": [int(a - o) for a, o in zip(lower, low)],
        "upper": [int(b - o) for b, o in zip(upper, low)],
        "long": long, "axis": axis, "side": 3 - long - axis, "up": missing[axis],
        "out": missing[3 - long - axis], "colour": colour, "fixed": True,
    } for long, axis in ((0, 1), (1, 2), (2, 0))]


def _ramps(long: int, axis: int, side: int, up: int, out: int, solid, busy, colour, inside, low) -> list:
    """All ramps with this long axis that rise against `up` and lead away along `out`:
    dicts with the bounds on the grid."""

    def view(grid):
        return np.moveaxis(grid, (long, axis, side), (0, 1, 2))[:, ::up, ::out]

    box, taken, paint = view(solid), view(busy), view(colour)
    corner = ~taken
    corner[:, 1:, 1:] &= box[:, :-1, 1:] & box[:, 1:, :-1]
    corner[:, 0] = corner[:, :, 0] = False
    # free cells with the plate below, counted outwards; and with the wall behind, upwards
    ledge = np.zeros(box.shape, bool)
    ledge[:, 1:] = ~taken[:, 1:] & box[:, :-1]
    wall = np.zeros(box.shape, bool)
    wall[:, :, 1:] = ~taken[:, :, 1:] & box[:, :, :-1]
    runs: dict = {}
    for i, a, b in zip(*(x.tolist() for x in np.nonzero(corner))):
        depth = _length(ledge[i, a, b:])
        height = _length(wall[i, a:, b])
        above = a + height < box.shape[1] and taken[i, a + height, b]
        if above:  # a groove: the other half is for the ramp under the overhang
            if height < 2:
                continue
            height //= 2
        if b + depth < box.shape[2] and taken[i, a, b + depth]:
            depth = max(depth // 2, 1)  # room for the ramp on the other side of the valley
        if depth > _RATIO * height:
            depth = _BEVEL * height
        while depth and taken[i, a:a + height, b:b + depth].any():
            depth -= 1
        if depth and height <= _STEEP * depth:
            # the colour of the lower of the two faces: that is the step
            shade = paint[i, a, b - 1] if depth >= height else paint[i, a - 1, b]
            runs.setdefault((a, b, height, depth, int(shade), bool(above)), []).append(i)
    result = []
    def bounds(start, stop, a, b, height, depth):
        lower, upper = [0] * 3, [0] * 3
        lower[long], upper[long] = start, stop
        for k, sign, at, size in ((axis, up, a, height), (side, out, b, depth)):
            n = solid.shape[k]
            lower[k], upper[k] = (at, at + size) if sign > 0 else (n - at - size, n - at)
        return lower, upper

    for (a, b, height, depth, shade, groove), places in runs.items():
        for start, stop in _spans(places):
            lower, upper = bounds(start, stop, a, b, height, depth)
            if height * depth > _LARGE and inside is not None:
                cells = _seen(inside, lower, upper, low)
                if cells is not None and (cells.mean() < _INSIDE or _buried(
                        cells, long, height, depth, _signs(axis, up, side, out))
                        > _BURIED * (max(solid.shape) - 2 * _FREE)):
                    # far from the ship: only break the edge, if the wall is low
                    if not height <= min(depth, _LARGE // 2):
                        continue
                    lower, upper = bounds(start, stop, a, b, height, _LARGE // height)
            result.append({
                "lower": lower, "upper": upper, "long": long, "axis": axis, "side": side,
                "up": up, "out": out, "colour": shade,
                "weight": _GROOVE if groove else 1.0})
    return result


def _buried(cells, long: int, height: int, depth: int, signs: tuple) -> float:
    """How thick the part of a ramp is that lies outside the ship, at its thickest place."""
    wedge = _below(*cells.shape, wedge=(long, *signs))
    return height * depth / np.hypot(height, depth) * (1 - float(cells[wedge].mean()))


def _signs(axis: int, up: int, side: int, out: int) -> tuple:
    signs = {axis: up, side: out}
    return tuple(signs[k] for k in sorted(signs))


def _wedge(ramp: dict) -> tuple:
    return ramp["long"], *_signs(ramp["axis"], ramp["up"], ramp["side"], ramp["out"])


def _length(row: np.ndarray) -> int:
    """Number of true values at the start."""
    ends = np.flatnonzero(~row)
    return int(ends[0]) if len(ends) else len(row)


def _spans(places: list[int]) -> list[tuple[int, int]]:
    spans, start = [], places[0]
    for a, b in zip(places, [*places[1:], None]):
        if b != a + 1:
            spans.append((start, a + 1))
            start = b
    return spans


def _seen(inside, lower, upper, low):
    """The part of `inside` in these bounds; None outside of its range."""
    region = []
    for k in range(3):
        a, b = lower[k] + int(low[k]), upper[k] + int(low[k])
        if k == 0 and b <= 0:
            a, b = -b, -a
        a = max(a, 0)
        if a >= min(b, inside.shape[k]):
            return None
        region.append(slice(a, min(b, inside.shape[k])))
    return inside[tuple(region)]


def _corners(ramps: list, slants: list, solid, ground, busy) -> list:
    """Pointed blocks where two ramps meet; those in an inner corner shorten both ramps."""
    found = []
    # both ramps stand on the same plate and are equally high
    levels = defaultdict(list)
    for ramp in ramps + slants:
        # either of its two sides may be the common plate
        for axis, up, out in ((ramp["axis"], ramp["up"], ramp["out"]),
                              (ramp["side"], ramp["out"], ramp["up"])):
            levels[axis, up, ramp["lower"][axis], ramp["upper"][axis]].append((ramp, out))
    for (axis, up, bottom, top), group in levels.items():
        u, v = (k for k in range(3) if k != axis)
        for one, at_v in (r for r in group if r[0]["long"] == u):
            for two, at_u in (r for r in group if r[0]["long"] == v):
                fixed = "fixed" in one, "fixed" in two
                if all(fixed):
                    continue
                # one leads away along v, two along u
                lower, upper = [0] * 3, [0] * 3
                lower[axis], upper[axis] = bottom, top
                lower[u], upper[u] = two["lower"][u], two["upper"][u]
                lower[v], upper[v] = one["lower"][v], one["upper"][v]
                region = tuple(slice(a, b) for a, b in zip(lower, upper))
                # the end of the ramp that is at the other one's wall
                end_one = one["upper"][u] if at_u > 0 else one["lower"][u]
                near_u = lower[u] if at_u > 0 else upper[u]
                end_two = two["upper"][v] if at_v > 0 else two["lower"][v]
                near_v = lower[v] if at_v > 0 else upper[v]
                base = list(region)
                k = bottom - 1 if up > 0 else top
                base[axis] = slice(k, k + 1)
                sign = [0, 0, 0]
                sign[axis] = up
                if end_one == near_u and end_two == near_v:
                    if busy[region].any():
                        continue
                    sign[u], sign[v] = -at_u, -at_v  # the tip leans on the edge of the plate
                    if solid[tuple(base)].all():
                        shape = _outer(axis, -up, sign)
                    else:
                        # the plate below has a cut corner: a triangle on it is enough
                        size = [upper[k] - lower[k] if k != axis else 1 for k in range(3)]
                        if not ground[tuple(base)][_below(*size, wedge=(axis, at_u, at_v))].all():
                            continue
                        sign[axis] = -up
                        shape = _tip(sign)
                elif any(fixed):
                    continue
                else:
                    start_one = one["lower"][u] if at_u > 0 else one["upper"][u]
                    start_two = two["lower"][v] if at_v > 0 else two["upper"][v]
                    if start_one != near_u or start_two != near_v or any(
                            r["upper"][k] - r["lower"][k] < upper[k] - lower[k]
                            for r, k in ((one, u), (two, v))):
                        continue
                    sign[u], sign[v] = at_u, at_v
                    shape = _inner(sign)
                    for ramp, k, direction in ((one, u, at_u), (two, v, at_v)):
                        key = "lower" if direction > 0 else "upper"
                        ramp[key] = list(ramp[key])
                        ramp[key][k] = upper[k] if direction > 0 else lower[k]
                found.append({
                    "lower": lower, "upper": upper, "shape": shape, "colour": one["colour"],
                    "between": [id(r) for r in (one, two) if "fixed" not in r]})
    return found


def _chosen(ramps: list, slants: list, solid, ground, busy, low, symmetric: bool, most: int) -> list:
    """The largest ramps, none in the way of another, as pieces."""
    waiting = defaultdict(list)  # corners at a ramp
    for corner in _corners(ramps, slants, solid, ground, busy):
        for ramp in corner["between"]:
            waiting[ramp].append(corner)
    items = []
    stands = set()
    for ramp in ramps:
        size = np.subtract(ramp["upper"], ramp["lower"])
        if size.min() <= 0:
            stands.add(id(ramp))  # its two corners take all of its length
            continue
        if size[ramp["long"]] < _LEAST:
            continue
        area = size[ramp["long"]] * np.hypot(size[ramp["axis"]], size[ramp["side"]])
        items.append((float(area * ramp["weight"]), ramp))
    items.sort(key=lambda i: (-i[0], i[1]["lower"]))

    taken = busy.copy()
    result = []

    def place(item, shape) -> bool:
        lower = [int(a + o) for a, o in zip(item["lower"], low)]
        upper = [int(b + o) for b, o in zip(item["upper"], low)]
        if symmetric:
            if upper[0] <= 0:
                return False
            if lower[0] < 0:
                if flipped(shape) != shape or is_corner(shape):
                    return False  # it leans over the middle
                lower[0] = -upper[0] if -lower[0] == upper[0] else 0
        piece = (tuple(lower), tuple(upper), shape, item["colour"])
        new = [piece]
        if symmetric and lower[0] >= 0:
            new.append(_image(piece))
        regions = [_region(p, low) for p in new]
        if len(result) + len(new) > most or any(taken[r].any() for r in regions):
            return False
        for region in regions:
            taken[region] = True
        result.extend(new)
        return True

    left = []
    for _, ramp in items:
        if not place(ramp, _wedge(ramp)):
            continue
        stands.add(id(ramp))
        # a corner only closes the gap between two ramps that are both there
        for corner in waiting[id(ramp)]:
            if stands.issuperset(corner["between"]):
                place(corner, corner["shape"])
            else:
                left.append(corner)
    for corner in left:  # better than a hole at the end of a ramp
        place(corner, corner["shape"])
    return _tapered(result, ground, busy, taken, low, symmetric, most)


def _tapered(result: list, ground, busy, taken, low, symmetric: bool, most: int) -> list:
    """Where a short ramp goes on as a longer one, three pointed blocks instead of the short one
    lead from one foot to the other."""
    ramps = {piece for piece in result if not is_corner(piece[2])}
    number = len(result)
    replaced = {}
    for piece in [p for p in result if p in ramps]:
        lower, upper, wedge, colour = piece
        if symmetric and lower[0] < 0:
            continue  # done as the mirror image, or across the middle
        long = wedge[0]
        signs = dict(zip((k for k in range(3) if k != long), wedge[1:]))
        for up_axis, out_axis in itertools.permutations(signs):
            new = next((n for other in ramps if (n := _taper(
                piece, other, up_axis, out_axis, signs, ground, busy, taken, low))), None)
            if not new:
                continue
            both = 2 if symmetric else 1
            if number + 2 * both > most:
                break
            number += 2 * both
            for old, blocks in [(piece, new)] + ([(_image(piece), [*map(_image, new)])]
                                                 if symmetric else []):
                replaced[old] = blocks
                for block in blocks:
                    taken[_region(block, low)] = True
            break
    return [block for piece in result for block in replaced.get(piece, [piece])]


def _image(piece) -> tuple:
    """The piece mirrored in x."""
    lower, upper, wedge, colour = piece
    return (-upper[0], *lower[1:]), (-lower[0], *upper[1:]), flipped(wedge), colour


def _taper(piece, other, p: int, q: int, signs: dict, ground, busy, taken, low):
    """Three blocks for the ramp `piece` that end like `other`, a longer one (along q) behind
    it on the same wall; None if they do not fit."""
    (lower, upper, wedge, colour), (low2, high2, wedge2, _) = piece, other
    if wedge != wedge2 or (lower[p], upper[p]) != (low2[p], high2[p]):
        return None
    long, up, out = wedge[0], signs[p], signs[q]
    if low2[long] == upper[long]:
        ahead = -1  # direction to the thin end
    elif high2[long] == lower[long]:
        ahead = 1
    else:
        return None
    wall, wall2 = (lower[q], low2[q]) if out > 0 else (upper[q], high2[q])
    depth, depth2 = upper[q] - lower[q], high2[q] - low2[q]
    height = upper[p] - lower[p]
    if wall != wall2 or depth2 <= depth or height * (depth2 - depth) % depth2:
        return None
    cut = height * (depth2 - depth) // depth2  # height of the long ramp over the short foot

    def part(start: int, stop: int, a: int, b: int, shape):
        """Bounds from the wall and from the floor."""
        first, last = list(lower), list(upper)
        first[q], last[q] = (wall + start, wall + stop) if out > 0 else (wall - stop, wall - start)
        first[p], last[p] = ((lower[p] + a, lower[p] + b) if up > 0
                             else (upper[p] - b, upper[p] - a))
        return tuple(first), tuple(last), shape, colour

    def corner(at_p: int, at_q: int, at_long: int) -> tuple:
        sign = [0, 0, 0]
        sign[p], sign[q], sign[long] = at_p, at_q, at_long
        return tuple(sign)

    # the thin end must not go on as another ramp
    end = list(_region(piece, low))
    k = end[long].stop if ahead > 0 else end[long].start - 1
    end[long] = slice(k, k + 1)
    if (taken[tuple(end)] & ~busy[tuple(end)]).any():
        return None
    outside = part(depth, depth2, 0, cut, _tip(corner(-up, -out, -ahead)))
    region = _region(outside, low)
    if taken[region].any():
        return None
    base = list(region)
    k = region[p].start - 1 if up > 0 else region[p].stop
    base[p] = slice(k, k + 1)
    size = [s.stop - s.start for s in base]
    under = {q: out, long: ahead}
    if not ground[tuple(base)][_below(*size, wedge=(p, *(under[k] for k in sorted(under))))].all():
        return None
    return [part(0, depth, cut, height, _outer(q, -out, corner(-up, out, -ahead))),
            part(0, depth, 0, cut, _inner(corner(up, out, ahead))),
            outside]
