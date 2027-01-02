"""Turret bases in the sizes of turrets, and more of them for point defence and lasers.

It works on a hull in its final size: a turret has a fixed size in the game, so a base that is
scaled with the ship would fit none. Turrets above and below each other get equal bases.
"""

import itertools
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from avogen.blockshapes import block_vertices
from avogen.build.blocks import (
    BOXES as _BOXES, TURRET_BASE, BuildError, link, meet as _meet, without as _without,
)
from avogen.shipfile import Block, Ship

SIZES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
DEFENCE, LASER = "defence", "laser"
_WEDGES = (100, 151)  # those with the same profile all along
_DEPTH = 0.3  # of a base, as a share of its edge
_LEVEL = 0.06  # steps up to this share of the edge still are flush
_CLEAR = 1.2  # edges above a base that are kept free
_REACH = 0.75  # edges that a base may move to a better place
_TWINS = 0.15  # share of the length within which bases above and below belong together
# what an additional base may cost the hull (see rate) and what may stand out beside its middle,
# as a share of its edge: on flat hull, and on a low pedestal if there is none
_FREE = (0.1, 0.06), (0.4, 0.3)
_SLIVER = 1e-3  # thinner rests of a block are dropped
_SPACE = 1.4  # edges between the centres of two turrets
_LONG = 45.0  # from this length on lasers get the larger base
# a turret fires to the bow: hull ahead of it may reach this share of its edge above the base,
# and this much more per metre of distance; else the place costs as much as this
_MUZZLE, _RISE, _BLIND = 0.25, 0.1, 1.5
# height of a turret above its base, as a share of its edge: the highest design (turrets.py, the
# heavy cannon), as the kind is not known yet when the bases are placed
_TALL = 0.65
_GIANT = 0.02  # largest turret of a giant ship, as a share of its length


@dataclass
class _Place:
    centre: list  # its middle, on the outer face
    size: float
    axis: int
    direction: int
    cost: float = 0.0

    def mirrored(self) -> "_Place":
        x, y, z = self.centre
        return replace(self, centre=[-x, y, z],
                       direction=-self.direction if self.axis == 0 else self.direction)

    def region(self, down: float, up: float) -> tuple[list, list]:
        """The box over its foot, from `down` below the outer face to `up` above it."""
        lower = [c - self.size / 2 for c in self.centre]
        upper = [c + self.size / 2 for c in self.centre]
        face, out = self.centre[self.axis], self.direction
        lower[self.axis], upper[self.axis] = sorted((face - out * down, face + out * up))
        return lower, upper


def _in_sight(size: float, level: float, off, width, gap, starts, ends):
    """Whether something ahead reaches into the line of fire of a turret of this size with its
    base at this level. off: between the middles across the line of fire, width: of what is ahead,
    gap: distance to it, starts and ends: how far it reaches out. Also for arrays."""
    rise = _MUZZLE * size + _RISE * np.maximum(gap, 0)
    return (2 * off < width + 0.98 * size) & (ends > level + rise) & (starts < level + size + rise)


def _shadows(back: _Place, front: _Place) -> bool:
    """Whether the turret on `front` stands in the line of fire of the one on `back`."""
    if (back.axis, back.direction) != (front.axis, front.direction):
        return False
    size, side = back.size, 1 - back.axis
    if front.centre[2] <= back.centre[2] + 0.02 * size:
        return False
    level = front.direction * front.centre[front.axis]
    gap = front.centre[2] - front.size / 2 - (back.centre[2] + size / 2)
    return bool(_in_sight(
        size, back.direction * back.centre[back.axis], abs(front.centre[side] - back.centre[side]),
        front.size, gap, level, level + _TALL * front.size))


class _Hull:
    """The faces of all blocks, for the search, and the turrets that have their place."""

    def __init__(self, blocks: list[Block], seats: list[_Place] = ()):
        self.blocks = blocks
        self.seats = seats
        self.low = np.array([b.lower for b in blocks])
        self.high = np.array([b.upper for b in blocks])
        types = np.array([b.type for b in blocks])
        self.boxes = np.isin(types, _BOXES)
        # windows, engines and turret bases are not built over
        self.fixed = ~self.boxes & ~((types >= 100) & (types < 110) | (types == 151))
        self.volume = np.prod(self.high - self.low, 1)

    def outward(self, axis: int, direction: int) -> tuple[np.ndarray, np.ndarray]:
        """Inner and outer end of every block, seen along this direction."""
        ends = direction * self.low[:, axis], direction * self.high[:, axis]
        return ends if direction > 0 else ends[::-1]

    def blind(self, place: _Place, level: float) -> bool:
        """Whether hull stands in the line of fire of a turret with its base at this level."""
        size, side = place.size, 1 - place.axis  # the axis across the line of fire
        front = place.centre[2] + size / 2
        starts, ends = self.outward(place.axis, place.direction)
        return bool(((self.high[:, 2] > front + 0.02 * size) & _in_sight(
            size, level, np.abs(self.low[:, side] + self.high[:, side] - 2 * place.centre[side]) / 2,
            self.high[:, side] - self.low[:, side], self.low[:, 2] - front, starts, ends)).any())

    def crowds(self, place: _Place, level: float) -> bool:
        """Whether a turret there would stand behind one of the others or in front of it."""
        at = list(place.centre)
        at[place.axis] = place.direction * level
        here = replace(place, centre=at)
        return any(_shadows(here, seat) or _shadows(seat, here) for seat in self.seats)

    def rate(self, place: _Place, reach: float) -> _Place | None:
        """The best height for a base there, with what it costs the hull."""
        size, axis = place.size, place.axis
        others = [a for a in range(3) if a != axis]
        centre = np.array(place.centre)[others]
        wide = (np.minimum(self.high[:, others], centre + size / 2)
                - np.maximum(self.low[:, others], centre - size / 2))
        over = np.flatnonzero((wide > 1e-6 * size).all(1))
        if not len(over):
            return None
        area = wide[over].prod(1) / size**2
        starts, ends = (v[over] for v in self.outward(axis, place.direction))
        boxes, fixed = self.boxes[over], self.fixed[over]
        full = (self.high[over][:, others] - self.low[over][:, others]).prod(1) / size**2
        wanted = place.direction * place.centre[axis]
        best = None
        for level in np.unique(ends[boxes]):
            if abs(level - wanted) > reach:
                continue
            floor = level - _DEPTH * size
            touched = (ends > floor + 1e-6) & (starts < level + _CLEAR * size)
            if (touched & fixed).any():
                continue
            flat = area[boxes & (np.abs(ends - level) <= _LEVEL * size)].sum()
            above = (area * np.clip(ends - np.maximum(starts, level), 0, size) / size)[
                ends > level + _LEVEL * size].sum()
            wedges = touched & ~boxes
            lost = ((full - area) * (ends - starts) / size)[wedges].sum() / 2
            held = area[boxes & (starts < floor - 1e-6) & (ends > floor - 1e-6)].sum()
            cost = max(1 - flat, 0) + above + 0.7 * lost + 0.5 * max(1 - held, 0)
            if best is not None and cost >= best.cost:
                continue
            cost += _BLIND * (self.blind(place, float(level)) or self.crowds(place, float(level)))
            if best is None or cost < best.cost:
                at = list(place.centre)
                at[axis] = place.direction * float(level)
                best = replace(place, centre=at, cost=float(cost))
        return best

    def best(self, place: _Place, both: bool) -> _Place | None:
        """The best place close by. both: the hull on the other side has to suit as well."""
        others = [a for a in range(3) if a != place.axis]
        spans = []
        for a in others:
            if a == 0 and both and abs(place.centre[0]) < 1e-6:
                spans.append([0.0])
                continue
            at, reach = place.centre[a], _REACH * place.size
            faces = np.unique(np.concatenate([self.low[:, a], self.high[:, a]]))
            shifts = np.concatenate([
                np.linspace(-reach, reach, 7), faces - place.size / 2 - at,
                faces + place.size / 2 - at])
            shifts = np.unique(shifts[np.abs(shifts) <= reach])
            shifts = shifts[np.argsort(np.abs(shifts), kind="stable")][:24]
            spans.append([at + float(s) for s in shifts])
        found = None
        for values in itertools.product(*spans):
            at = list(place.centre)
            for a, v in zip(others, values):
                at[a] = v
            moved = 0.7 * float(np.linalg.norm(np.subtract(at, place.centre))) / place.size
            if found and moved >= found.cost:
                continue
            rated = self.rate(replace(place, centre=at), 0.75 * place.size)
            if rated and both and abs(at[0]) > 1e-6:
                if abs(at[0]) < place.size / 2:
                    continue  # it would meet its own mirror image
                other = self.rate(rated.mirrored(), 1e-3)
                rated = other and replace(rated, cost=max(rated.cost, other.cost))
            if rated and (found is None or rated.cost + moved < found.cost):
                found = replace(rated, cost=rated.cost + moved)
        return found


def fit(ship: Ship, extra: bool = True, giant: bool = False) -> Ship:
    """The ship with its turret bases in the sizes of turrets. extra: also with small ones for
    point defence and with places for lasers, as far as there is flat hull. giant: the ship is
    meant to be so big that turrets look small on it."""
    own = [b for b in ship.blocks if b.type == TURRET_BASE]
    if not own and not extra or not ship.blocks:
        return ship
    blocks = [replace(b, type=1, look=1, up=3) if b.type == TURRET_BASE else b
              for b in ship.blocks]
    both = _is_mirrored(blocks)
    length = max(b.upper[2] for b in blocks) - min(b.lower[2] for b in blocks)
    largest = max([s for s in SIZES if s <= _GIANT * length + 1e-6], default=SIZES[0]) if (
        giant) else SIZES[-1]
    seats: list[_Place] = []
    for place in _wanted(own, ship.blocks, both, length):
        for size in [s for s in reversed(SIZES) if s <= min(place.size, largest)]:
            found = _Hull(blocks, seats).best(replace(place, size=size), both)
            built = found and _add(blocks, found, both, seats, "")
            if built:
                blocks = built
                break
    if extra:
        laser = min(2.0 if length >= _LONG else 1.0, largest)
        for role, size, up, along in (
                (LASER, laser, 1, 0.15), (DEFENCE, 0.5, 1, -0.25), (DEFENCE, 0.5, -1, 0.2)):
            built = next(filter(None, (
                _add(blocks, place, both, seats, role) for cost, step in _FREE
                for place in _free(blocks, size, up, along, both, seats, cost, step))), None)
            blocks = built or blocks
    return replace(ship, blocks=blocks) if seats else ship


def blind(ship: Ship) -> list[tuple]:
    """The centres of the turret bases that have hull in their line of fire."""
    hull, found = None, []
    for block in ship.blocks:
        if block.type != TURRET_BASE:
            continue
        hull = hull or _Hull(ship.blocks)
        place = _place_of(block, ship.blocks)
        if hull.blind(place, place.direction * place.centre[place.axis]):
            found.append(tuple(place.centre))
    return found


def shadowed(ship: Ship) -> list[tuple]:
    """The centres of the turret bases that have another turret in their line of fire."""
    places = [_place_of(b, ship.blocks) for b in ship.blocks if b.type == TURRET_BASE]
    return [tuple(one.centre) for one in places if any(_shadows(one, other) for other in places)]


def _place_of(block: Block, blocks: list[Block]) -> _Place:
    """The place that a turret base takes, in the size it has."""
    from avogen.build.turrets import open_side

    axis, direction = open_side(block, blocks)
    centre = [(l + u) / 2 for l, u in zip(block.lower, block.upper)]
    centre[axis] = (block.upper if direction > 0 else block.lower)[axis]
    return _Place(centre, max(s for a, s in enumerate(block.size) if a != axis), axis, direction)


def _is_mirrored(blocks: list[Block]) -> bool:
    def key(low, high, b):
        return tuple(round(v, 3) + 0.0 for v in (low, high, *b.lower[1:], *b.upper[1:]))

    places = {key(b.lower[0], b.upper[0], b) for b in blocks}
    return sum(key(-b.upper[0], -b.lower[0], b) in places for b in blocks) >= 0.6 * len(blocks)


def _wanted(own: list[Block], blocks: list[Block], both: bool, length: float) -> list[_Place]:
    """The bases to build, one for each mirrored pair, in the size nearest to what they had."""
    places = []
    for block in own:
        place = _place_of(block, blocks)
        centre, axis, edge = place.centre, place.axis, place.size
        if both and centre[0] < -0.1 * edge:
            continue  # the image of the one on the other side
        if both and axis != 0 and abs(centre[0]) <= 0.1 * edge:
            centre[0] = 0.0
        # the larger one in the middle between two sizes
        size = min(reversed(SIZES), key=lambda s: round(abs(s - edge), 2))
        places.append(replace(place, size=size))
    for one, other in itertools.combinations(places, 2):
        if (one.axis == other.axis == 1 and one.direction != other.direction
                and abs(one.centre[0] - other.centre[0]) < max(one.size, other.size) / 2
                and abs(one.centre[2] - other.centre[2]) < _TWINS * length):
            one.size = other.size = max(one.size, other.size)
    return sorted(places, key=lambda p: -p.size)


def _add(blocks: list[Block], place: _Place, both: bool, seats: list[_Place],
         role: str) -> list[Block] | None:
    """The blocks with this base and its mirror image, or None if they do not fit."""
    pair = [place]
    if both and abs(place.centre[0]) > 1e-6:
        pair.append(place.mirrored())
    if not _apart(pair, seats):
        return None
    for one in pair:
        blocks = _seated(blocks, one, role)
    try:
        linked = link(blocks, [(b.lower, b.upper, block_vertices(b)) for b in blocks])
    except BuildError:  # something hung on what was cut away
        return None
    seats += pair
    return linked.blocks


def _apart(pair: list[_Place], seats: list[_Place]) -> bool:
    return all(
        np.abs(np.subtract(one.centre, other.centre)).max() >= _SPACE * (one.size + other.size) / 2
        for one in pair for other in seats)


def _seated(blocks: list[Block], place: _Place, role: str) -> list[Block]:
    deep = _DEPTH * place.size
    # faces that meet have to be equal to the last digit
    faces = [np.unique([v for b in blocks for v in (b.lower[a], b.upper[a])]) for a in range(3)]

    def region(down: float, up: float) -> list[list]:
        return [[min((float(f) for f in face if abs(f - v) < 1e-6), default=v)
                 for face, v in zip(faces, side)] for side in place.region(down, up)]

    base = region(deep, 0)
    clear = region(deep, _CLEAR * place.size)
    around = [b for b in blocks if b.type in _BOXES and _meet(b, *place.region(place.size, 0))]
    color = max(around, key=lambda b: _shared(b, *place.region(place.size, 0))).color
    result = [rest for b in blocks for rest in _cut(b, *clear)]
    # hull below it where there is none
    foot = _gap(result, place, deep)
    if foot > 0:
        lower, upper = region(deep + foot, -deep)
        result = [rest for b in result for rest in _cut(b, lower, upper)]
        result.append(Block(0, -1, tuple(lower), tuple(upper), 1, 0, 1, 3, color))
    result.append(Block(0, -1, tuple(base[0]), tuple(base[1]), TURRET_BASE, 0, 1, 3, color,
                        mount=role))
    return result


def _shared(block: Block, lower, upper) -> float:
    return float(np.prod([min(p, q) - max(r, s) for p, q, r, s in zip(
        block.upper, upper, block.lower, lower)]))


def _gap(blocks: list[Block], place: _Place, deep: float) -> float:
    """How far the hull lies below the base at its lowest, at most one edge."""
    axis, out, size = place.axis, place.direction, place.size
    others = [a for a in range(3) if a != axis]
    level = out * place.centre[axis] - deep
    near = [b for b in blocks if b.type in _BOXES and _meet(b, *place.region(deep + size, 0))]
    steps = (np.arange(8) + 0.5) / 8 * size - size / 2
    deepest = 0.0
    for p, q in itertools.product(steps, steps):
        at = place.centre[others[0]] + p, place.centre[others[1]] + q
        tops = [max(out * b.lower[axis], out * b.upper[axis]) for b in near
                if all(b.lower[a] <= v <= b.upper[a] for a, v in zip(others, at))]
        tops = [t for t in tops if t <= level + 1e-6]
        deepest = max(deepest, min(level - max(tops), size) if tops else size)
    return deepest if deepest > 1e-3 * size else 0.0


def _cut(block: Block, lower, upper) -> list[Block]:
    """What is left of a block; of a wedge only what lies before and behind the region."""
    if not _meet(block, lower, upper):
        return [block]
    if block.type in _BOXES:
        return [b for b in _without(block, lower, upper)
                if min(b.size) > min(_SLIVER, 0.9 * min(block.size))]
    if block.type not in _WEDGES:
        return []
    corners = block_vertices(block)
    for axis in range(3):
        ends = [{tuple(round(float(v), 6) for a, v in enumerate(c) if a != axis)
                 for c in corners if abs(c[axis] - end[axis]) < 1e-6}
                for end in (block.lower, block.upper)]
        if ends[0] == ends[1]:
            break
    else:
        return []
    small, result = 0.02 * block.size[axis], []
    for low, high in ((block.lower[axis], lower[axis]), (upper[axis], block.upper[axis])):
        if high - low > small:
            ends = list(block.lower), list(block.upper)
            ends[0][axis], ends[1][axis] = low, high
            result.append(replace(block, lower=tuple(ends[0]), upper=tuple(ends[1])))
    return result


def _free(blocks: list[Block], size: float, up: int, along: float, both: bool,
          seats: list[_Place], cost: float, step: float) -> list[_Place]:
    """Places on flat hull above or below, the best ones first: near `along` (share of the
    length from the middle to the bow), far from the middle, in the main colour, with a free
    view. Not in the middle in another colour, which often is a canopy."""
    ship = _Hull(blocks, seats)
    low, high = ship.low.min(0), ship.high.max(0)
    _, ends = ship.outward(1, up)
    outer = ship.boxes & (np.minimum(ship.high - ship.low, size)[:, (0, 2)].min(1) > 0.4 * size)
    target = (low[2] + high[2]) / 2 + along * (high[2] - low[2])
    colors = Counter()
    for block, (x, _, z) in zip(blocks, ship.high - ship.low):
        colors[block.color] += x * z
    main = colors.most_common(1)[0][0]
    seen, found = set(), []
    for k in np.flatnonzero(outer):
        spans = []
        for a in (0, 2):
            first, last = ship.low[k, a] + size / 2, ship.high[k, a] - size / 2
            middle = (first + last) / 2
            spans.append([float(v) for v in (
                [first, middle, last] if last > first else [middle])])
        for x, z in itertools.product(*spans):
            x = abs(x) if both else x
            if both and x < 0.8 * size:
                x = 0.0
            if x == 0 and blocks[k].color != main:
                continue
            key = round(x, 2), round(z, 2), round(float(ends[k]), 2)
            if key in seen:
                continue
            seen.add(key)
            width = max(high[0], -low[0])
            rank = 3 * abs(z - target) / (high[2] - low[2]) + 0.6 * (1 - abs(x) / width) + (
                0.9 if x == 0 else 0) + (0 if blocks[k].color == main else 0.5)
            found.append((rank, _Place([x, up * float(ends[k]), z], size, 1, up)))
    result = []
    for rank, place in sorted(found, key=lambda f: (f[0], f[1].centre)):
        pair = [place, place.mirrored()] if both and place.centre[0] else [place]
        if not _apart(pair, seats):
            continue
        rated = [ship.rate(one, 1e-3) for one in pair]
        if all(r and r.cost <= cost for r in rated) and all(
                _open(ship, one, ends, step) for one in pair):
            result.append(place)
            if len(result) == 5:
                break
    return result


def _open(ship: _Hull, place: _Place, ends, step: float) -> bool:
    """Whether a turret there is outside and can turn: nothing over it, no wall beside it."""
    level = place.direction * place.centre[1]
    x, _, z = place.centre
    for wide, high in ((0.5, step), (1.0, 0.4)):
        half = wide * place.size
        over = ((ship.low[:, 0] < x + half - 1e-6) & (ship.high[:, 0] > x - half + 1e-6)
                & (ship.low[:, 2] < z + half - 1e-6) & (ship.high[:, 2] > z - half + 1e-6))
        if (over & (ends > level + high * place.size)).any():
            return False
    return True
