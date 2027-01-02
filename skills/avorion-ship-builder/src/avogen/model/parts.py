"""Basic shapes that become blocks: boxes, prisms, tubes, balls, colours, cuts, turret bases.

Ship frame: bow +z, up +y, port +x; any unit, the finished ship is stretched to its length.
What was added first stays; a later part only fills what is still free, so parts may reach into
each other. All blocks touch exactly and never overlap.

A piece is a box, or a box cut off by one slanted plane: a wedge (it has the same profile along
one axis), a corner (a quarter of a pyramid) or a box without a corner.
"""

import functools
import itertools
import math
from dataclasses import dataclass, replace

import numpy as np

from avogen.build import merge
from avogen.build.blocks import (
    GLASS_TYPES, GLOW_TYPES, HULL_TYPES, TURRET_BASE, BuildError, link, orientation,
    wedge_orientations,
)
from avogen.blockshapes import block_vertices
from avogen.shipfile import Block, Ship

AXES = {"x": 0, "y": 1, "z": 2}
_TYPES = {"hull": HULL_TYPES, "glow": GLOW_TYPES, "glass": GLASS_TYPES}
# where a ball with twelve sides has its corners, in radii
_MARKS = np.array([-1, -0.732, -0.268, 0.268, 0.732, 1])
_ON = 1.09
_CUBE = tuple(itertools.product((-1, 1), repeat=3))
_FINEST = 3  # how often a piece is halved where its rest is no basic shape
_SMALL = 1e-7
# where slants cross, needles are left that are thinner than this share of the ship; the interior
# cannot tell them from their neighbours, and nobody sees them
_NEEDLE = 2e-5
_CRUMB = 1e-4  # loose parts up to this share of the volume are left out


@dataclass(frozen=True)
class Piece:
    lower: tuple
    upper: tuple
    color: str
    kind: str = "hull"  # hull, glow, glass, base
    shape: str = "Box"  # Box, Edge, Corner, InnerCorner
    # the empty side of the slanted plane, per axis -1 or 1; 0 along a wedge
    empty: tuple = (0, 0, 0)

    @functools.cached_property
    def plane(self):
        """(normal, offset): filled where normal · point <= offset; None for a box."""
        if self.shape == "Box":
            return None
        low, high = np.array(self.lower), np.array(self.upper)
        signs = np.array(self.empty, float)
        # counted from the filled corner, in shares of the size
        normal = signs / (high - low)
        corner = np.where(signs > 0, low, high)
        level = 2.0 if self.shape == "InnerCorner" else 1.0
        return normal, float(normal @ np.where(signs == 0, 0, corner)) + level


def _meet(one: Piece, other: Piece) -> bool:
    """Whether two pieces share volume."""
    low = np.maximum(one.lower, other.lower)
    high = np.minimum(one.upper, other.upper)
    size = high - low
    if (size <= _SMALL).any():
        return False
    points = np.array([np.where(np.array(c) > 0, high, low) for c in _CUBE])
    planes = [p.plane for p in (one, other) if p.plane]
    for n, (normal, offset) in enumerate(planes):
        value = points @ normal - offset
        if value.min() >= -1e-6:
            return False
        if n + 1 < len(planes):  # the corners of what the first plane leaves
            cut = [points[value <= 0]]
            for a, b in itertools.combinations(range(len(points)), 2):
                if value[a] * value[b] < 0:
                    share = value[a] / (value[a] - value[b])
                    cut.append((points[a] + share * (points[b] - points[a]))[None])
            points = np.concatenate(cut)
    return True


def _part(piece: Piece, axis: int, low: float, high: float) -> Piece:
    lower, upper = list(piece.lower), list(piece.upper)
    lower[axis], upper[axis] = float(low), float(high)
    return replace(piece, lower=tuple(lower), upper=tuple(upper))


def _split(piece: Piece, axis: int, at: float) -> list[Piece]:
    """A box or wedge cut in two at a plane; the parts are boxes and wedges again."""
    low, high = piece.lower[axis], piece.upper[axis]
    if piece.shape == "Box" or piece.empty[axis] == 0:
        return [_part(piece, axis, low, at), _part(piece, axis, at, high)]
    other = next(a for a in range(3) if a != axis and piece.empty[a])
    share = (at - low) / (high - low)
    out = piece.empty[axis] > 0
    if not out:
        share = 1 - share  # of the way from the filled side
    o_low, o_high = piece.lower[other], piece.upper[other]
    up = piece.empty[other] > 0
    level = o_low + (1 - share) * (o_high - o_low) if up else o_high - (1 - share) * (o_high - o_low)
    near = (low, at) if out else (at, high)
    far = (at, high) if out else (low, at)
    filled = (o_low, level) if up else (level, o_high)
    rest = (level, o_high) if up else (o_low, level)
    box = replace(piece, shape="Box", empty=(0, 0, 0))
    return [_part(_part(box, axis, *near), other, *filled),
            _part(_part(piece, axis, *near), other, *rest),
            _part(_part(piece, axis, *far), other, *filled)]


def _halved(piece: Piece) -> list[Piece]:
    if piece.shape in ("Box", "Edge"):
        axis = int(np.argmax(np.subtract(piece.upper, piece.lower)))
        return _split(piece, axis, (piece.lower[axis] + piece.upper[axis]) / 2)
    result = []
    least = 1 if piece.shape == "InnerCorner" else 0
    for far in itertools.product((0, 1), repeat=3):  # halves away from the filled corner
        part = piece
        for axis, half in enumerate(far):
            low, high = piece.lower[axis], piece.upper[axis]
            middle = (low + high) / 2
            upper = (half == 1) == (piece.empty[axis] > 0)
            part = _part(part, axis, *((middle, high) if upper else (low, middle)))
        level = (4 if least else 2) - sum(far)  # of the slanted plane, in halves
        if level >= 3:
            result.append(replace(part, shape="Box", empty=(0, 0, 0)))
        elif level == 2:
            result.append(replace(part, shape="InnerCorner"))
        elif level == 1:
            result.append(replace(part, shape="Corner"))
    return result


def _inside(value: float, low: float, high: float) -> bool:
    small = max(_SMALL, 1e-5 * (high - low))
    return low + small < value < high - small


def _without(piece: Piece, others: list[Piece], finest: float = 1e-4,
             depth: int = 0) -> list[Piece]:
    """What is left of a piece outside of the others. Where slants cross, it would be cut without
    end: needles thinner than `finest` that still meet another piece are given up."""
    others = [o for o in others if _meet(piece, o)]
    if not others:
        return [piece]
    if sorted(np.subtract(piece.upper, piece.lower))[1] < finest:
        return []
    first = others[0]
    cut = None
    if piece.shape in ("Box", "Edge"):
        for axis in sorted(range(3), key=lambda a: -(piece.upper[a] - piece.lower[a])):
            for at in (first.lower[axis], first.upper[axis]):
                if _inside(at, piece.lower[axis], piece.upper[axis]):
                    cut = axis, at
                    break
            if cut:
                break
        if cut is None and first.shape == "Box":
            return []
        if cut is None and first.shape == "Edge" and (
                piece.shape == "Box" or piece.empty.index(0) == first.empty.index(0)):
            normal, offset = first.plane
            u, v = (a for a in range(3) if first.empty[a])
            for a, b in ((u, v), (v, u)):
                for end in (piece.lower[b], piece.upper[b]):
                    at = (offset - normal[b] * end) / normal[a]
                    if _inside(at, piece.lower[a], piece.upper[a]):
                        cut = a, at
            if cut is None and piece.shape == "Box":
                # the slanted plane goes from corner to corner: the other half is left
                rest = replace(piece, shape="Edge", empty=tuple(-e for e in first.empty))
                return _without(rest, others[1:], finest, depth) if not _meet(rest, first) else []
    if cut:
        return [r for p in _split(piece, *cut) for r in _without(p, others, finest, depth)]
    if depth >= _FINEST:
        return []
    return [r for p in _halved(piece) for r in _without(p, others, finest, depth + 1)]


def _joined(pieces: list[Piece]) -> list[Piece]:
    """Equal pieces side by side become one."""
    changed = True
    while changed:
        changed = False
        for axis in range(3):
            groups: dict = {}
            for p in pieces:
                if p.empty[axis] or p.shape in ("Corner", "InnerCorner") or p.kind == "base":
                    key = id(p)
                else:
                    key = (p.shape, p.empty, p.color, p.kind, *(
                        round(v, 5) for a in range(3) if a != axis
                        for v in (p.lower[a], p.upper[a])))
                groups.setdefault(key, []).append(p)
            pieces = []
            for group in groups.values():
                group.sort(key=lambda p: p.lower[axis])
                last = group[0]
                for p in group[1:]:
                    if abs(p.lower[axis] - last.upper[axis]) < 1e-6:
                        last, changed = _part(last, axis, last.lower[axis], p.upper[axis]), True
                    else:
                        pieces.append(last)
                        last = p
                pieces.append(last)
    return pieces


def circle(cx: float, cy: float, rx: float, ry: float | None = None, sides: int = 12) -> list:
    """Corners of an ellipse with flat sides at the top, bottom, left and right."""
    ry = rx if ry is None else ry
    grow = 1 / math.cos(math.pi / sides)
    return [(cx + rx * grow * math.cos(a), cy + ry * grow * math.sin(a))
            for a in (2 * math.pi * (k + 0.5) / sides for k in range(sides))]


def rounded(outline, radius, steps: int = 2) -> list:
    """The outline with its corners rounded. radius: how far before and behind a corner the curve
    starts, at most half a side; one number or one for each corner (0: stays sharp). steps:
    edges per curve."""
    points = [np.array(p, float) for p in outline]
    radii = np.broadcast_to(np.array(radius, float), len(points))
    result = []
    for before, corner, after, r in zip(points[-1:] + points, points, points[1:] + points[:1], radii):
        if r <= 0:
            result.append(tuple(map(float, corner)))
            continue
        start, end = (corner + (p - corner) * min(r / max(np.linalg.norm(p - corner), 1e-9), 0.5)
                      for p in (before, after))
        for t in np.linspace(0, 1, steps + 1):
            point = (1 - t) ** 2 * start + 2 * t * (1 - t) * corner + t ** 2 * end
            result.append(tuple(map(float, point)))
    return result


def _flat(polygon, turned: bool, snap=float) -> list[tuple]:
    """(u0, u1, v0, v1, sign of u, sign of v) of right triangles and boxes (signs 0) that fill
    a polygon; turned: in slices along the other axis. snap: puts a coordinate on the raster."""
    points = [(snap(q), snap(p)) if turned else (snap(p), snap(q)) for p, q in polygon]
    size = max(max(abs(a), abs(b)) for a, b in points) or 1.0
    small = 1e-6 * size
    levels = []
    for v in sorted(q for _, q in points):
        if not levels or v - levels[-1] > small:
            levels.append(v)
    sides = list(zip(points, points[1:] + points[:1]))
    result = []

    def slab(left, right, v0, v1, depth=0):
        (l0, l1), (r0, r1) = left, right
        if max(r0 - l0, r1 - l1) <= small:
            return
        a, b = max(l0, l1), min(r0, r1)
        if b - a < -small:  # it leans more than it is wide
            if depth < 6:
                lm, rm, vm = snap((l0 + l1) / 2), snap((r0 + r1) / 2), snap((v0 + v1) / 2)
                if not v0 < vm < v1:
                    return
                slab((l0, lm), (r0, rm), v0, vm, depth + 1)
                slab((lm, l1), (rm, r1), vm, v1, depth + 1)
            return
        b = max(a, b)
        if a - min(l0, l1) > small:
            result.append((min(l0, l1), a, v0, v1, -1, 1 if l1 > l0 else -1))
        if b - a > small:
            result.append((a, b, v0, v1, 0, 0))
        if max(r0, r1) - b > small:
            result.append((b, max(r0, r1), v0, v1, 1, 1 if r1 < r0 else -1))

    for v0, v1 in zip(levels, levels[1:]):
        middle = (v0 + v1) / 2
        lines = []
        for (p0, q0), (p1, q1) in sides:
            if min(q0, q1) < middle < max(q0, q1):
                at = [snap(p0 + (p1 - p0) * (v - q0) / (q1 - q0)) for v in (v0, v1)]
                lines.append(at)
        lines.sort(key=sum)
        for left, right in zip(lines[::2], lines[1::2]):
            slab(left, right, v0, v1)
    if turned:
        result = [(c, d, a, b, t, s) for a, b, c, d, s, t in result]
    return result


class Model:
    """raster: all edges lie on multiples of it. About a four hundredth to a five hundredth of
    the length is good: the interior takes long if edges lie everywhere."""

    def __init__(self, color: str = "b8b8b8", raster: float = 0.0):
        self.color = color
        self.raster = raster
        self.pieces: list[Piece] = []

    # shapes -------------------------------------------------------------------------------

    def add(self, pieces: list[Piece], mirror: bool = False) -> None:
        if mirror:
            # what is left on one side fits on the other as well, unless that looks different
            pieces = self._free(pieces, [])
            self.pieces += _joined(self._free([_reflected(p) for p in pieces], pieces))
            self.pieces += _joined(pieces)
        else:
            self.pieces += _joined(self._free(pieces, []))

    def _free(self, pieces: list[Piece], also: list[Piece]) -> list[Piece]:
        """What is left of the pieces of a part outside of all there is, and of the others."""
        low = np.array([p.lower for p in self.pieces]).reshape(-1, 3)
        high = np.array([p.upper for p in self.pieces]).reshape(-1, 3)
        result: list[Piece] = []
        for piece in pieces:
            near = ((low < np.array(piece.upper) - _SMALL)
                    & (high > np.array(piece.lower) + _SMALL)).all(1)
            result += _without(piece, [self.pieces[k] for k in np.flatnonzero(near)] + also,
                               self._finest)
        return result

    def box(self, x, y, z, color=None, kind="hull", mirror=False, round=0, flat="") -> None:
        """Each of x, y, z: (from, to). round: radius of the edges and corners, one number or one
        per axis: how far the curve reaches along it. flat: sides that stay whole up to their
        edges, such as "-z -y"."""
        lower, upper = zip(*(sorted(map(self._snap, v)) for v in (x, y, z)))
        if not np.any(round):
            self.add([Piece(lower, upper, self._paint(color), kind)], mirror)
            return
        lines = []
        for axis, radius in enumerate(np.broadcast_to(np.array(round, float), 3)):
            low, high = lower[axis], upper[axis]
            steps = min(float(radius), (high - low) / 2) * (1 + _MARKS[:3])
            sides = flat.split()
            name = "xyz"[axis]
            lines.append([low if f"-{name}" in sides else self._snap(low + s) for s in steps]
                         + [high if f"+{name}" in sides else self._snap(high - s)
                            for s in steps[::-1]])
        self.add(_joined(self._round(lines, self._paint(color), kind)), mirror)

    def prism(self, axis: str, outline, start: float, end: float, color=None, kind="hull",
              mirror=False) -> None:
        """An outline pulled along an axis. outline: corners in the other two axes, in the
        order x, y, z (along y: (x, z), along x: (y, z)). Curves: circle()."""
        self.add(self._prism(AXES[axis], outline, start, end, self._paint(color), kind), mirror)

    def _prism(self, axis: int, outline, start, end, color, kind) -> list[Piece]:
        u, v = (a for a in range(3) if a != axis)
        start, end = sorted((self._snap(start), self._snap(end)))
        if start == end:
            return []
        found = min((_flat(outline, turned, self._snap) for turned in (False, True)), key=len)
        result = []
        for u0, u1, v0, v1, su, sv in found:
            lower, upper, empty = [0.0] * 3, [0.0] * 3, [0] * 3
            lower[axis], upper[axis] = start, end
            lower[u], upper[u], lower[v], upper[v] = u0, u1, v0, v1
            empty[u], empty[v] = su, sv
            result.append(Piece(tuple(lower), tuple(upper), color, kind,
                                "Edge" if su else "Box", tuple(empty)))
        return result

    def tube(self, axis: str, stations, color=None, kind="hull", *, sides: int = 12,
             step: float | None = None, mirror=False) -> None:
        """A round body along an axis. stations: (place along it, centre, centre, radius[,
        other radius]); in between it changes in steps, each at most `step` in radius."""
        stations = [tuple(map(float, (*s, s[3]) if len(s) == 4 else s)) for s in stations]
        step = step or 0.05 * max(max(s[3:]) for s in stations)
        pieces = []
        for one, other in zip(stations, stations[1:]):
            if abs(one[0] - other[0]) < _SMALL:
                continue
            change = max(abs(a - b) for a, b in zip(one[1:], other[1:]))
            count = max(math.ceil(change / step - 1e-6), 1)
            for k in range(count):
                ends = [one[0] + (other[0] - one[0]) * j / count for j in (k, k + 1)]
                cu, cv, ru, rv = (a + (b - a) * (k + 0.5) / count
                                  for a, b in zip(one[1:], other[1:]))
                pieces += self._prism(AXES[axis], circle(cu, cv, ru, rv, sides), *ends,
                                      self._paint(color), kind)
        self.add(pieces, mirror)

    def _round(self, lines: list, color: str, kind: str) -> list[Piece]:
        """The pieces of a ball whose _MARKS lie at these six coordinates per axis."""
        pieces = []
        for cell in itertools.product(range(5), repeat=3):
            lower = tuple(float(lines[a][c]) for a, c in enumerate(cell))
            upper = tuple(float(lines[a][c + 1]) for a, c in enumerate(cell))
            missing = [s for s in _CUBE if np.linalg.norm(
                _MARKS[[c + (k > 0) for c, k in zip(cell, s)]]) > _ON]
            if any(a >= b for a, b in zip(lower, upper)):
                continue
            piece = Piece(lower, upper, color, kind)
            if not missing:
                pieces.append(piece)
            elif len(missing) == 1:
                pieces.append(replace(piece, shape="InnerCorner", empty=missing[0]))
            elif len(missing) == 2:
                empty = tuple(a if a == b else 0 for a, b in zip(*missing))
                pieces.append(replace(piece, shape="Edge", empty=empty))
            elif len(missing) == 4 and any(
                    len({m[a] for m in missing}) == 2 for a in range(3)):
                full = next((s for s in _CUBE if s not in missing and sum(
                    sum(a != b for a, b in zip(s, t)) == 1
                    for t in _CUBE if t not in missing) == 3), None)
                if full:
                    pieces.append(replace(piece, shape="Corner", empty=tuple(-v for v in full)))
        return pieces

    def ball(self, centre, radii, color=None, kind="hull", mirror=False, keep=None) -> None:
        """A ball or ellipsoid with slanted faces. radii: one or three numbers. keep: only the
        half on this side of the centre, such as "+z"."""
        centre = np.array(centre, float)
        radii = np.broadcast_to(np.array(radii, float), 3)
        lines = [[self._snap(v) for v in centre[a] + _MARKS * radii[a]] for a in range(3)]
        pieces = self._round(lines, self._paint(color), kind)
        if keep:
            axis, up = AXES[keep[1]], keep[0] == "+"
            at = self._snap(centre[axis])
            result = []
            for p in pieces:
                if p.lower[axis] < at - _SMALL and p.upper[axis] > at + _SMALL:
                    p = _part(p, axis, *((at, p.upper[axis]) if up else (p.lower[axis], at)))
                elif (p.lower[axis] < at - _SMALL) == up:
                    continue
                result.append(p)
            pieces = result
        self.add(_joined(pieces), mirror)

    # changes ------------------------------------------------------------------------------

    def cut(self, x, y, z, mirror=False) -> None:
        """Empty a region of what is there so far."""
        lower, upper = zip(*(sorted(map(self._snap, v)) for v in (x, y, z)))
        self._cut([Piece(lower, upper, "")], mirror)

    def cut_prism(self, axis: str, outline, start: float, end: float, mirror=False) -> None:
        self._cut(self._prism(AXES[axis], outline, start, end, "", "hull"), mirror)

    def _cut(self, holes: list[Piece], mirror: bool) -> None:
        if mirror:
            holes = holes + [_reflected(p) for p in holes]
        self.pieces = _joined([r for p in self.pieces for r in _without(p, holes, self._finest)])

    def paint(self, x, y, z, color=None, kind=None, mirror=False) -> None:
        """Colour (and kind: hull, glow, glass) of what is there in a region."""
        lower, upper = zip(*(sorted(map(self._snap, v)) for v in (x, y, z)))
        regions = [Piece(lower, upper, "")]
        if mirror:
            regions.append(_reflected(regions[0]))
        for region in regions:
            result = []
            for piece in self.pieces:
                if piece.kind == "base" or not _meet(piece, region):
                    result.append(piece)
                    continue
                parts = [piece]
                if piece.shape in ("Box", "Edge"):
                    for axis in range(3):
                        for at in (region.lower[axis], region.upper[axis]):
                            parts = [q for p in parts for q in (
                                _split(p, axis, at)
                                if _inside(at, p.lower[axis], p.upper[axis]) else [p])]
                for p in parts:
                    middle = np.add(p.lower, p.upper) / 2
                    if ((middle > region.lower) & (middle < region.upper)).all():
                        p = replace(p, color=self._paint(color) if color else p.color,
                                    kind=kind or p.kind)
                    result.append(p)
            self.pieces = _joined(result)

    def turret(self, x: float, y: float, z: float, size: float = 1.0, side: str = "+y",
               mirror=False) -> None:
        """A turret base whose upper face is centred here, let into the hull. side: where it
        looks to. Nothing of the hull stays in front of it. The final size is a turret's."""
        axis, out = AXES[side[1]], 1 if side[0] == "+" else -1
        for at in ((x, y, z), (-x, y, z)) if mirror else ((x, y, z),):
            low, high = np.array(at, float) - size / 2, np.array(at, float) + size / 2
            deep = 0.3 * size
            low[axis], high[axis] = sorted((at[axis], at[axis] - out * deep))
            space = [low.copy(), high.copy()]
            (space[1] if out > 0 else space[0])[axis] += out * 0.6 * size
            self._cut([Piece(tuple(map(float, space[0])), tuple(map(float, space[1])), "")], False)
            self.pieces.append(Piece(tuple(map(float, low)), tuple(map(float, high)),
                                     self.color, "base"))

    @property
    def _finest(self) -> float:
        return max(self.raster / 4, 1e-4)

    def _snap(self, value: float) -> float:
        return round(round(value / self.raster) * self.raster, 9) if self.raster else float(value)

    def _paint(self, color: str | None) -> str:
        return (color or self.color).lstrip("#").lower()

    # result -------------------------------------------------------------------------------

    def ship(self, length: float | None = None) -> Ship:
        """The hull as a ship around its middle; raises BuildError if parts are loose."""
        if not self.pieces:
            raise ValueError("The model is empty.")
        low = np.min([p.lower for p in self.pieces], 0)
        high = np.max([p.upper for p in self.pieces], 0)
        middle = (low + high) / 2
        if abs(middle[0]) < 1e-3 * (high[0] - low[0]):
            middle[0] = 0.0
        factor = length / (high[2] - low[2]) if length else 1.0

        def placed(corner):
            # rounded, so that faces that belong together stay so
            return tuple(round(float(v), 5) for v in (np.array(corner) - middle) * factor)

        needle = max(_NEEDLE * float((high - low).max()) * factor, 1e-4)
        blocks = []
        for piece in self.pieces:
            lower, upper = placed(piece.lower), placed(piece.upper)
            thin, middling, _ = sorted(b - a for a, b in zip(lower, upper))
            if thin < 1e-4 or middling < needle:
                continue
            look, up = _way(piece.shape, piece.empty)
            blocks.append(Block(
                id=0, parent=-1, lower=lower, upper=upper, material=0, look=look, up=up,
                type=TURRET_BASE if piece.kind == "base" else _TYPES[piece.kind][piece.shape],
                color="ff" + piece.color))
        shapes = [(b.lower, b.upper, block_vertices(b)) for b in blocks]
        return link(*self._whole(blocks, shapes, factor, middle))

    def _whole(self, blocks: list[Block], shapes: list, factor: float, middle) -> tuple:
        """The blocks without crumbs that touch nothing; larger loose parts are an error."""
        left, groups = list(range(len(blocks))), []
        while left:
            tree = merge.spanning_tree([shapes[k] for k in left])
            group = {left[k] for k, _ in tree}
            groups.append(sorted(group))
            left = [k for k in left if k not in group]
        sizes = [sum(math.prod(blocks[k].size) for k in g) for g in groups]
        main = int(np.argmax(sizes))
        for n, (group, size) in enumerate(zip(groups, sizes)):
            if n != main and size > _CRUMB * sizes[main]:
                low = np.min([blocks[k].lower for k in group], 0) / factor + middle
                high = np.max([blocks[k].upper for k in group], 0) / factor + middle
                raise BuildError(
                    f"A part is loose: {len(group)} blocks from {np.round(low, 2).tolist()} "
                    f"to {np.round(high, 2).tolist()} (in units of the model).")
        return [blocks[k] for k in groups[main]], [shapes[k] for k in groups[main]]


def _reflected(piece: Piece) -> Piece:
    return replace(
        piece, lower=(-piece.upper[0], *piece.lower[1:]), upper=(-piece.lower[0], *piece.upper[1:]),
        empty=(-piece.empty[0], *piece.empty[1:]))


@functools.cache
def _way(shape: str, empty: tuple) -> tuple[int, int]:
    """(look, up) of a piece."""
    if shape == "Box":
        return 1, 3
    if shape == "Edge":
        axis = empty.index(0)
        return wedge_orientations()[(axis, *(e for a, e in enumerate(empty) if a != axis))]
    if shape == "InnerCorner":
        corners = [c for c in _CUBE if c != empty]
    else:
        corners = [c for c in _CUBE if sum(a == b for a, b in zip(c, empty)) <= 1]
    return orientation((shape, tuple(sorted(corners))))
