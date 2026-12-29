"""Turret bases in place of the guns that the pictures show.

A gun cannot be built from hull blocks so that it looks like one, and it would be in the way
of a real turret: its shape is taken off the raster, and a turret base is let into the hull there.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from avogen.shipfile import Block

TURRET_BASE = 20
_BOXES = (1, 150)  # hull and glowing blocks
# least score of all pictures together: in the middle, and off it on a symmetric ship, where
# the gun must also be seen on both sides (a dish or a cockpit is not)
_SURE, _SURE_PAIR = 0.4, 0.5
_MOST = 12
# edge of a base as a share of the length of the ship
_SMALLEST, _LARGEST = 0.035, 0.07
_CENTRAL = 0.6  # edges from the mirror plane that still are the middle
_NEAR = 1.0  # finds closer than this many edges are one gun
_FINE = 10  # steps of the raster per edge that are enough for the search
_SEATED = 0.5  # share of the base that needs hull below
_FLAT = 0.85, 0.3  # share of the base that is flush with the hull: wanted, needed
_SNAP = 0.05  # a face of a block this close (in edges) is taken as the face of the base
_DEPTHS = 0.3, 0.15  # how deep it is let in, as shares of the edge


@dataclass
class Base:
    centre: tuple  # ship coordinates
    edge: float
    axis: int
    direction: int


@dataclass
class _Spot:
    at: np.ndarray  # raster steps
    normal: np.ndarray
    edge: float
    score: float
    sides: set  # of the mirror plane it was seen on


def place(raster, guns, resolution: int) -> list[tuple]:
    """Take the guns off the raster; returns (centre, edge, axis, direction) of every base in
    raster steps. guns: (score, point, normal, size) in coordinates of the mesh."""
    spots = _spots(raster, guns, resolution)
    bases = []
    for spot in spots:
        found = _seat(raster, spot)
        if found is None:
            continue
        for base in (found, _reflect(found, raster)) if raster.symmetric else (found,):
            if all(_apart(base, other) for other in bases):
                bases.append(base)
        if len(bases) >= _MOST:
            break
    return bases


def _spots(raster, guns, resolution: int) -> list[_Spot]:
    length = resolution
    middle = raster.inside.shape[0] / 2
    parts = _one_sided(raster)
    found = []
    for score, point, normal, size in sorted(guns, key=lambda g: -g[0]):
        at = (np.asarray(point, float) - raster.origin) / raster.step
        normal = np.array(normal, float)
        edge = float(np.clip(size / raster.step, _SMALLEST * length, _LARGEST * length))
        if parts is not None:
            reach = int(edge / 4) + 1
            near = tuple(slice(max(int(v) - reach, 0), int(v) + reach + 1) for v in at)
            if parts[near].any():
                continue  # a cockpit or a dish: guns stand in the middle or on both sides
        side = 0 if abs(at[0] - middle) < _CENTRAL * edge else np.sign(at[0] - middle)
        if raster.symmetric and at[0] < middle:
            at[0], normal[0] = 2 * middle - at[0], -normal[0]
        same = next((s for s in found
                     if np.linalg.norm(s.at - at) < _NEAR * max(s.edge, edge)), None)
        if same:
            same.score = 1 - (1 - same.score) * (1 - score)
            same.edge = min(same.edge, edge)  # the larger box also holds the mount
            same.sides.add(side)
        else:
            found.append(_Spot(at, normal, edge, score, {side}))
    return sorted((
        s for s in found if s.score >= _SURE and (
            not raster.symmetric or 0 in s.sides
            or len(s.sides) > 1 and s.score >= _SURE_PAIR)), key=lambda s: -s.score)


def _one_sided(raster) -> np.ndarray | None:
    if not raster.symmetric or not len(raster.sides):
        return None
    below, above = raster.sides
    return np.concatenate([below[::-1], above]) > 0


def _seat(raster, spot: _Spot) -> tuple | None:
    """Clear the gun and level the hull below the base."""
    shape = np.array(raster.inside.shape)
    reach = int(2.5 * spot.edge)
    low = np.clip(spot.at.astype(int) - reach, 0, shape)
    high = np.clip(spot.at.astype(int) + reach + 1, 0, shape)
    window = tuple(slice(a, b) for a, b in zip(low, high))
    solid = raster.inside[window] > 0
    if not solid.any():
        return None
    factor = max(1, int(spot.edge / _FINE))
    coarse = solid[::factor, ::factor, ::factor]
    at, edge = (spot.at - low) / factor, spot.edge / factor
    # the hull without what is thinner than the gun; the window cuts it, which is no surface
    padded = np.pad(coarse, 1, mode="edge")
    core = ndimage.distance_transform_edt(padded)[1:-1, 1:-1, 1:-1] > 0.5 * edge
    if not core.any():
        return None
    body = ndimage.distance_transform_edt(~core) <= 0.5 * edge
    body &= coarse
    near = np.array(np.nonzero(body)).T
    away = at - 0.5 - near[np.linalg.norm(near + 0.5 - at, axis=1).argmin()]
    # a gun that stands out shows its side of the hull; for others the surface does
    outward = away if np.linalg.norm(away) > 0.25 * edge else spot.normal
    axis = int(np.argmax(np.abs(outward[:2])))
    if abs(outward[axis]) < 0.5 * abs(outward[2]) or not outward[axis]:
        return None  # it points along the ship
    direction = 1 if outward[axis] > 0 else -1

    centre = spot.at.copy()
    middle = shape[0] / 2
    if raster.symmetric and axis == 1 and abs(centre[0] - middle) < _CENTRAL * spot.edge:
        centre[0] = middle
    # height of the hull below the base, seen from outside
    others = [a for a in range(3) if a != axis]
    columns = np.moveaxis(body, axis, 2)
    if direction < 0:
        columns = columns[:, :, ::-1]
    depth = columns.shape[2]
    foot = []
    for a in others:
        first = (centre[a] - low[a] - spot.edge / 2) / factor
        foot.append(slice(max(int(round(first)), 0), int(round(first + edge)) + 1))
    # the hull may end above the gun, as over a recess in a wing: only what lies below counts
    own = at[axis] if direction > 0 else depth - at[axis]
    below = columns[foot[0], foot[1], :max(int(own + 0.5 * edge), 1)]
    tops = np.where(below.any(2), below.shape[2] - below[:, :, ::-1].argmax(2), 0)
    if not tops.size or (tops > 0).mean() < _SEATED:
        return None
    level = float(np.percentile(tops[tops > 0], 80))
    if level < own - 1.5 * edge:
        return None
    top = low[axis] + factor * level if direction > 0 else high[axis] - factor * level
    top = int(round(top))

    # what stands on the base goes, with barrels that reach over its edge
    lines = np.indices(coarse.shape)[axis]
    plane = (top - low[axis]) / factor
    above = lines >= plane if direction > 0 else lines < plane
    rest = coarse & above & ~body
    labels, _ = ndimage.label(rest, np.ones((3, 3, 3)))
    box = [slice(None)] * 3
    for a, side in zip(others, foot):
        box[a] = side
    touching = np.unique(labels[tuple(box)])
    gun = np.isin(labels, touching[touching > 0])
    gun[tuple(box)] |= (coarse & above)[tuple(box)]
    gun = ndimage.binary_dilation(gun) & above
    for a in range(3):
        gun = gun.repeat(factor, a)
    gun = gun[tuple(slice(0, n) for n in solid.shape)]
    _write(raster, window, gun[tuple(slice(None, n) for n in solid.shape)], 0)

    seat = [slice(None)] * 3
    for a in others:
        seat[a] = slice(max(int(centre[a] - spot.edge / 2), 0),
                        min(int(np.ceil(centre[a] + spot.edge / 2)), shape[a]))
    thick = max(int(0.4 * spot.edge), 1)
    seat[axis] = slice(max(top - thick, 0), top) if direction > 0 else slice(top, top + thick)
    _write(raster, tuple(seat), True, 2)
    centre[axis] = top
    return tuple(centre), spot.edge, axis, direction


def _write(raster, region: tuple, where, value: int) -> None:
    raster.inside[region] = np.where(where, value, raster.inside[region])
    if raster.symmetric:
        n = raster.inside.shape[0]
        first = region[0].indices(n)
        other = (slice(n - first[1], n - first[0]), *region[1:])
        where = where if np.isscalar(where) else where[::-1]
        raster.inside[other] = np.where(where, value, raster.inside[other])


def _reflect(base: tuple, raster) -> tuple:
    (x, y, z), edge, axis, direction = base
    return ((raster.inside.shape[0] - x, y, z), edge, axis,
            -direction if axis == 0 else direction)


def _apart(one: tuple, other: tuple) -> bool:
    room = (one[1] + other[1]) / 2 * 1.05
    return bool(np.abs(np.subtract(one[0], other[0])).max() >= room)


def seat(bases: list[Base], blocks: list[Block], loose: int) -> list[Block]:
    """The blocks with the turret bases let into the hull: flush with it, so that only the
    turret stands out. The last `loose` blocks are thin colour fields around them."""
    firm, fields = blocks[:len(blocks) - loose], blocks[len(blocks) - loose:]
    placed = []
    for base in bases:
        block = next(filter(None, (
            _in_hull(replace(base, edge=size * base.edge), firm, depth, flat)
            for flat in _FLAT for size in (1, 0.8, 0.6) for depth in _DEPTHS)), None)
        if block is None:
            continue
        # nothing may lie on it: ramps go, boxes keep what is beside it
        axis, lower, upper = base.axis, list(block.lower), list(block.upper)
        if base.direction > 0:
            upper[axis] += base.edge
        else:
            lower[axis] -= base.edge
        firm, fields = (
            [rest for b in group if b.type in _BOXES or not _meet(b, lower, upper)
             for rest in _without(b, lower, upper)] for group in (firm, fields))
        placed.append(block)
    return firm + fields + placed


def _meet(block: Block, lower, upper) -> bool:
    small = 1e-6 * max(block.size)
    return all(min(a, b) - max(c, d) > small
               for a, b, c, d in zip(block.upper, upper, block.lower, lower))


def _without(block: Block, lower, upper) -> list[Block]:
    """What is left of a box outside of this region."""
    if not _meet(block, lower, upper):
        return [block]
    result = []
    low, high = list(block.lower), list(block.upper)
    small = 1e-6 * max(block.size)
    # across the smallest side last, so that the parts stay large
    for axis in sorted(range(3), key=lambda a: -block.size[a]):
        if lower[axis] - low[axis] > small:
            end = high.copy()
            end[axis] = lower[axis]
            result.append(replace(block, lower=tuple(low), upper=tuple(end)))
            low[axis] = lower[axis]
        if high[axis] - upper[axis] > small:
            start = low.copy()
            start[axis] = upper[axis]
            result.append(replace(block, lower=tuple(start), upper=tuple(high)))
            high[axis] = upper[axis]
    return result


def _in_hull(base: Base, blocks: list[Block], depth: float, least: float) -> Block | None:
    """The turret base in the plates as they were built, `depth` edges deep; None if less than
    the share `least` of it would be flush, or if it cuts a wedge."""
    axis, out = base.axis, base.direction
    others = [a for a in range(3) if a != axis]
    half = base.edge / 2
    low = np.array([b.lower for b in blocks])
    high = np.array([b.upper for b in blocks])
    boxes = np.array([b.type in _BOXES for b in blocks])
    wide = (np.minimum(high, np.add(base.centre, half))
            - np.maximum(low, np.subtract(base.centre, half)))
    over = (wide[:, others] > 1e-6 * base.edge).all(1)
    if not over.any():
        return None
    ends = out * (high if out > 0 else low)[:, axis]
    small = 1e-6 * base.edge
    for level in sorted(set(ends[over & boxes].tolist()), reverse=True):
        if abs(level - out * base.centre[axis]) > base.edge / 2:
            continue
        flat = over & (np.abs(ends - level) < small) & boxes
        if wide[flat][:, others].prod(1).sum() >= least * base.edge**2:
            break
    else:
        return None
    starts = out * (low if out > 0 else high)[:, axis]
    if (over & ~boxes & (ends > level - depth * base.edge + small) & (starts < level - small)).any():
        return None
    lower, upper = np.subtract(base.centre, half), np.add(base.centre, half)
    lower[axis], upper[axis] = sorted((out * level, out * (level - depth * base.edge)))
    # to the faces of the blocks close by, without the ramps that go: no slivers are left
    stays = over & (boxes | (starts < level - small))
    for side in (lower, upper):
        for a in range(3):
            faces = np.concatenate([low[stays, a], high[stays, a]])
            nearest = faces[np.abs(faces - side[a]).argmin()]
            if abs(nearest - side[a]) < _SNAP * base.edge:
                side[a] = nearest
    below = max(np.flatnonzero(flat), key=lambda k: wide[k][others].prod())
    return Block(
        id=0, parent=-1, lower=tuple(map(float, lower)), upper=tuple(map(float, upper)),
        type=TURRET_BASE, material=0, look=1, up=3, color=blocks[below].color)
