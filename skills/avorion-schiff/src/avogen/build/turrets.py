"""Turret designs for the turret bases of a ship, in its colours.

A design is only looks: the game shows it as soon as a turret stands on the base. It has a fixed
base, a body that turns on it and barrels that move up and down in the body.
"""

import colorsys
import functools
import math
from collections import Counter
from dataclasses import dataclass, replace

from avogen.blockshapes import block_vertices
from avogen.build.blocks import TURRET_BASE
from avogen.build.blocks import GLOW_TYPES
from avogen.build.merge import touches
from avogen.interior.lights import HULL, edge, tint
from avogen.shipfile import Block, Ship, TurretDesign, TurretPart

KINDS = {
    "twin": "Zwilling", "quad": "Vierling", "cannon": "Schwere Kanone", "gatling": "Gatling",
    "missile": "Raketenwerfer", "mining": "Bergbaulaser", "laser": "Laser",
}
OF_CLASS = {"warship": "quad", "fighter": "gatling", "freighter": "twin", "miner": "mining"}
# the sizes of turrets go in these steps
_STEP = 0.5
_PAINTED = (1, 2, 8, *range(100, 110), *range(121, 130))  # hull and armour, which show the colours of a ship
_CORNER = math.sqrt(2) - 1  # of an octagon, as a share of its half width
_LEAST, _VIVID = 0.01, 0.35  # share of the hull and saturation of an accent colour
_X, _Y, _Z = range(3)


@dataclass(frozen=True)
class Paint:
    main: str
    dark: str
    accent: str
    light: str
    material: int


class _Part:
    """Blocks of a design that is one unit wide, from its foot at y = 0; the bow is +z."""

    def __init__(self, paint: Paint, pivot=(0.0, 0.0, 0.0)):
        self.paint, self.pivot = paint, pivot
        self.blocks: list[Block] = []

    def box(self, x, y, z, color="main", full=None) -> None:
        """full: the (axis, upper end) of the two whole faces of a wedge."""
        shape = "Edge" if full else "Box"
        look, up = edge(full) if full else (1, 3)
        types = GLOW_TYPES if color == "light" else HULL
        self.blocks.append(Block(
            0, -1, (x[0], y[0], z[0]), (x[1], y[1], z[1]), types[shape], self.paint.material,
            look, up, getattr(self.paint, color)))

    def pair(self, x, y, z, color="main", full=None) -> None:
        """The same on both sides; x and full are those of the right one."""
        self.box(x, y, z, color, full)
        mirrored = full and tuple((a, not end if a == _X else end) for a, end in full)
        self.box((-x[1], -x[0]), y, z, color, mirrored)

    def disc(self, centre, radius, ends, axis=_Y, color="main") -> None:
        """An octagon; centre has the coordinates across the axis, in the order of x, y, z."""
        a, b = (k for k in range(3) if k != axis)
        near = _CORNER * radius

        def add(first, second, full=None):
            spans = [None] * 3
            spans[axis] = ends
            spans[a] = tuple(centre[0] + v for v in first)
            spans[b] = tuple(centre[1] + v for v in second)
            self.box(*spans, color, full)

        add((-near, near), (-radius, radius))
        for first, one in (((-radius, -near), True), ((near, radius), False)):
            add(first, (-near, near))
            for second, other in (((-radius, -near), True), ((near, radius), False)):
                add(first, second, ((a, one), (b, other)))

    def tube(self, x, y, radius, ends, color="dark") -> None:
        self.disc((x, y), radius, ends, _Z, color)

    def finished(self, size: float) -> TurretPart:
        """In the size of the turret, with coordinates from the pivot."""
        blocks = [replace(
            b, lower=tuple((v - p) * size for v, p in zip(b.lower, self.pivot)),
            upper=tuple((v - p) * size for v, p in zip(b.upper, self.pivot)))
            for b in self.blocks]
        tree = _tree(blocks)
        number = {block: i for i, (block, _) in enumerate(tree)}
        return TurretPart(
            position=tuple(p * size for p in self.pivot),
            blocks=[replace(blocks[block], id=i, parent=number.get(parent, -1))
                    for i, (block, parent) in enumerate(tree)])


def _tree(blocks: list[Block]) -> list[tuple[int, int]]:
    """(block, parent) pairs, parents first. Unlike in a hull, parts may stand in each other."""
    shapes = [(b.lower, b.upper, block_vertices(b)) for b in blocks]

    def joined(one, other):
        return (all(min(a, b) - max(c, d) > 1e-6 for a, b, c, d in zip(
            one[1], other[1], one[0], other[0])) or touches(one, other, 1e-9))

    order, free = [(0, -1)], set(range(1, len(blocks)))
    for block, _ in order:
        for other in sorted(free):
            if joined(shapes[block], shapes[other]):
                free.discard(other)
                order.append((other, block))
    if free:
        raise ValueError(f"Teile des Geschützes hängen nicht zusammen: {sorted(free)}")
    return order


def _foot(part: _Part) -> None:
    part.disc((0, 0), 0.49, (0, 0.05))
    part.disc((0, 0), 0.42, (0.05, 0.1), color="dark")


def _table(part: _Part) -> None:
    part.disc((0, 0), 0.37, (0.1, 0.17))


def _house(part: _Part, wide: float, top: float, rear: float, front: float, cut=0.08) -> None:
    """A housing with sloped upper edges, a sloped front and a lit back."""
    low, inner = 0.17, wide - cut
    part.box((-wide, wide), (low, top - cut), (rear, front))
    part.box((-inner, inner), (top - cut, top), (rear, front))
    part.pair((inner, wide), (top - cut, top), (rear, front), full=((_X, False), (_Y, False)))
    part.box((-wide, wide), (low, low + 0.12), (front, front + 0.12), "main",
             ((_Y, False), (_Z, False)))
    part.box((-inner, inner), (low + 0.04, top - cut), (rear - 0.05, rear), "dark")
    part.box((-0.6 * inner, 0.6 * inner), (top - cut - 0.07, top - cut - 0.03),
             (rear - 0.06, rear - 0.05), "light")
    part.pair((wide, wide + 0.02), (low + 0.05, low + 0.14), (rear + 0.05, front - 0.05), "accent")


def _twin(body: _Part, gun: _Part) -> list:
    _house(body, 0.29, 0.52, -0.3, 0.12)
    body.disc((-0.1, -0.16), 0.07, (0.52, 0.55), color="dark")
    body.box((0.07, 0.15), (0.52, 0.57), (-0.22, -0.06), "dark")
    gun.box((-0.19, 0.19), (0.29, 0.43), (0.1, 0.2), "dark")
    y = 0.36
    for x in (-0.1, 0.1):
        gun.tube(x, y, 0.055, (0.2, 0.42), "main")
        gun.tube(x, y, 0.035, (0.42, 0.78))
        gun.tube(x, y, 0.05, (0.78, 0.88), "main")
        gun.box((x - 0.02, x + 0.02), (y - 0.02, y + 0.02), (0.88, 0.885), "light")
    return [(x, y, 0.9) for x in (-0.1, 0.1)]


def _quad(body: _Part, gun: _Part) -> list:
    # two cheeks that hold the guns between them, and the seat of the gunner behind
    body.box((-0.3, 0.3), (0.17, 0.23), (-0.24, 0.16))
    body.pair((0.22, 0.3), (0.23, 0.5), (-0.14, 0.1))
    body.pair((0.22, 0.3), (0.5, 0.6), (-0.02, 0.1), full=((_Y, False), (_Z, False)))
    body.pair((0.22, 0.3), (0.5, 0.6), (-0.14, -0.02), full=((_Y, False), (_Z, True)))
    body.pair((0.22, 0.3), (0.23, 0.36), (0.1, 0.22), full=((_Y, False), (_Z, False)))
    body.pair((0.22, 0.3), (0.23, 0.4), (-0.27, -0.14), full=((_Y, False), (_Z, True)))
    body.pair((0.3, 0.34), (0.38, 0.48), (-0.07, 0.03), "accent")
    body.box((-0.14, 0.14), (0.17, 0.3), (-0.34, -0.24), "dark")
    body.box((-0.09, 0.09), (0.23, 0.26), (-0.35, -0.34), "light")
    y = 0.43
    gun.box((-0.22, 0.22), (y - 0.05, y + 0.05), (-0.07, 0.03), "dark")
    gun.box((-0.17, 0.17), (y - 0.13, y + 0.13), (-0.16, 0.13))
    gun.box((-0.1, 0.1), (y - 0.08, y + 0.08), (-0.22, -0.16), "dark")
    muzzles = [(x, y + h, 0.92) for x in (-0.12, 0.12) for h in (-0.08, 0.08)]
    for x, h, _ in muzzles:
        gun.tube(x, h, 0.045, (0.13, 0.36), "main")
        gun.tube(x, h, 0.026, (0.36, 0.84))
        gun.tube(x, h, 0.036, (0.84, 0.9), "accent")
    # braces between the barrels
    gun.box((-0.02, 0.02), (y - 0.08, y + 0.08), (0.13, 0.4), "dark")
    gun.box((-0.12, 0.12), (y - 0.02, y + 0.02), (0.36, 0.4), "dark")
    gun.pair((0.11, 0.13), (y - 0.08, y + 0.08), (0.36, 0.4), "dark")
    return muzzles


def _cannon(body: _Part, gun: _Part) -> list:
    _house(body, 0.33, 0.6, -0.36, 0.1, cut=0.12)
    body.pair((0.14, 0.18), (0.6, 0.63), (-0.3, 0.04), "dark")
    body.box((-0.06, 0.06), (0.6, 0.65), (-0.28, -0.16), "accent")
    y = 0.38
    gun.box((-0.17, 0.17), (y - 0.1, y + 0.1), (0.08, 0.2), "dark")
    gun.tube(0, y, 0.12, (0.2, 0.42), "main")
    gun.tube(0, y, 0.09, (0.42, 0.5), "accent")
    gun.tube(0, y, 0.07, (0.5, 1.02))
    gun.tube(0, y, 0.1, (1.02, 1.08), "main")
    gun.tube(0, y, 0.07, (1.08, 1.11))
    gun.tube(0, y, 0.1, (1.11, 1.17), "main")
    gun.tube(0, y, 0.045, (1.17, 1.175), "light")
    return [(0, y, 1.2)]


def _gatling(body: _Part, gun: _Part) -> list:
    body.box((-0.24, 0.24), (0.17, 0.24), (-0.26, 0.14))
    body.pair((0.17, 0.24), (0.24, 0.46), (-0.12, 0.08))
    body.pair((0.17, 0.24), (0.24, 0.4), (0.08, 0.2), full=((_Y, False), (_Z, False)))
    body.pair((0.17, 0.24), (0.24, 0.46), (-0.26, -0.12), full=((_Y, False), (_Z, True)))
    # the drum with the rounds
    body.disc((0.31, -0.02), 0.11, (0.24, 0.34), _X, "dark")
    body.disc((0.31, -0.02), 0.07, (0.34, 0.36), _X, "accent")
    body.box((-0.3, -0.24), (0.22, 0.38), (-0.1, 0.06), "dark")
    body.box((-0.31, -0.3), (0.27, 0.33), (-0.07, 0.03), "light")
    y = 0.42
    gun.box((-0.17, 0.17), (y - 0.04, y + 0.04), (-0.06, 0.02), "dark")
    gun.tube(0, y, 0.13, (-0.2, 0.12), "main")
    gun.tube(0, y, 0.09, (-0.26, -0.2))
    gun.tube(0, y, 0.05, (0.12, 0.7))
    muzzles = []
    for k in range(6):
        turn = math.pi * k / 3
        x, h = 0.078 * math.cos(turn), y + 0.078 * math.sin(turn)
        gun.tube(x, h, 0.024, (0.12, 0.8), "main")
        muzzles.append((x, h, 0.82))
    gun.tube(0, y, 0.115, (0.34, 0.38), "accent")
    gun.tube(0, y, 0.115, (0.66, 0.7))
    return muzzles


def _missile(body: _Part, gun: _Part) -> list:
    body.box((-0.16, 0.16), (0.17, 0.26), (-0.24, 0.2))
    body.box((-0.08, 0.08), (0.26, 0.52), (-0.12, 0.08))
    body.box((-0.08, 0.08), (0.26, 0.42), (0.08, 0.2), full=((_Y, False), (_Z, False)))
    body.box((-0.08, 0.08), (0.26, 0.42), (-0.24, -0.12), full=((_Y, False), (_Z, True)))
    body.box((-0.05, 0.05), (0.52, 0.56), (-0.08, 0.04), "light")
    y, muzzles = 0.42, []
    gun.box((-0.12, 0.12), (y - 0.04, y + 0.04), (-0.06, 0.02), "dark")
    low, high, rear, front, cut = y - 0.15, y + 0.15, -0.3, 0.3, 0.05
    gun.pair((0.1, 0.42), (low + cut, high - cut), (rear, front))
    for end, a, b in ((False, high - cut, high), (True, low, low + cut)):
        gun.pair((0.1 + cut, 0.42 - cut), (a, b), (rear, front))
        gun.pair((0.42 - cut, 0.42), (a, b), (rear, front), full=((_X, False), (_Y, end)))
        gun.pair((0.1, 0.1 + cut), (a, b), (rear, front), full=((_X, True), (_Y, end)))
    gun.pair((0.42, 0.44), (y - 0.04, y + 0.04), (rear + 0.06, front - 0.06), "accent")
    gun.pair((0.15, 0.37), (low + 0.06, high - 0.06), (rear - 0.04, rear), "dark")
    for x in (-0.33, -0.19, 0.19, 0.33):
        for h in (y - 0.07, y + 0.07):
            gun.tube(x, h, 0.058, (front, front + 0.03))
            gun.tube(x, h, 0.034, (front + 0.03, front + 0.05), "accent")
            muzzles.append((x, h, front + 0.07))
    return muzzles


def _mining(body: _Part, gun: _Part) -> list:
    _house(body, 0.25, 0.46, -0.3, 0.06)
    body.pair((0.27, 0.34), (0.17, 0.3), (-0.2, 0.0), "dark")
    y = 0.36
    gun.tube(0, y, 0.12, (0.04, 0.26), "main")
    gun.tube(0, y, 0.14, (0.26, 0.32), "accent")
    gun.tube(0, y, 0.09, (0.32, 0.46))
    gun.tube(0, y, 0.06, (0.46, 0.58), "light")
    # three claws around the lens
    gun.box((-0.03, 0.03), (y + 0.09, y + 0.14), (0.32, 0.6))
    gun.box((-0.03, 0.03), (y + 0.09, y + 0.14), (0.6, 0.76), "dark", ((_Y, True), (_Z, False)))
    gun.pair((0.07, 0.13), (y - 0.12, y - 0.06), (0.32, 0.6))
    gun.pair((0.07, 0.13), (y - 0.12, y - 0.06), (0.6, 0.76), "dark", ((_Y, False), (_Z, False)))
    return [(0, y, 0.62)]


def _laser(body: _Part, gun: _Part) -> list:
    # a slim housing with cooling fins, and a long emitter between two rails
    _house(body, 0.24, 0.44, -0.32, 0.06)
    for z in (-0.26, -0.17, -0.08):
        body.pair((0.24, 0.33), (0.2, 0.4), (z, z + 0.04), "dark")
    body.box((-0.05, 0.05), (0.44, 0.48), (-0.26, -0.02), "light")
    y = 0.34
    gun.box((-0.15, 0.15), (y - 0.08, y + 0.08), (0.04, 0.22))
    gun.tube(0, y, 0.05, (0.22, 0.86), "light")
    gun.pair((0.07, 0.12), (y - 0.05, y + 0.05), (0.22, 0.86))
    gun.pair((0.07, 0.12), (y - 0.05, y + 0.05), (0.86, 1.0), "dark", ((_X, True), (_Z, False)))
    for z in (0.32, 0.52, 0.72):
        gun.tube(0, y, 0.08, (z, z + 0.05), "accent" if z > 0.7 else "dark")
    return [(0, y, 1.02)]


def _defence(body: _Part, gun: _Part) -> list:
    # small and quick: a round dome with a sensor, and two short barrels at its sides
    body.disc((0, -0.02), 0.24, (0.17, 0.3))
    body.disc((0, -0.02), 0.17, (0.3, 0.42))
    body.disc((0, -0.02), 0.09, (0.42, 0.48), color="accent")
    body.box((-0.07, 0.07), (0.32, 0.39), (0.15, 0.18), "light")
    y = 0.34
    gun.box((-0.32, 0.32), (y - 0.03, y + 0.03), (-0.05, 0.01), "dark")
    gun.pair((0.24, 0.36), (y - 0.09, y + 0.09), (-0.16, 0.14))
    gun.pair((0.36, 0.38), (y - 0.04, y + 0.04), (-0.1, 0.08), "accent")
    for x in (-0.3, 0.3):
        gun.tube(x, y, 0.035, (0.14, 0.5))
        gun.tube(x, y, 0.05, (0.5, 0.58), "main")
    return [(x, y, 0.6) for x in (-0.3, 0.3)]


# how the guns are built, and the point they move up and down around
_BUILDERS = {
    "twin": (_twin, (0, 0.36, 0.1)), "quad": (_quad, (0, 0.43, -0.02)),
    "cannon": (_cannon, (0, 0.38, 0.08)), "gatling": (_gatling, (0, 0.42, -0.02)),
    "missile": (_missile, (0, 0.42, -0.02)), "mining": (_mining, (0, 0.36, 0.04)),
    "laser": (_laser, (0, 0.34, 0.04)), "defence": (_defence, (0, 0.34, -0.02)),
}


@functools.lru_cache(64)
def design(kind: str, size: float, paint: Paint) -> TurretDesign:
    """Without the block it stands on."""
    build, pivot = _BUILDERS[kind]
    foot, body, gun = _Part(paint), _Part(paint, (0.0, 0.1, 0.0)), _Part(paint, pivot)
    _foot(foot)
    _table(body)
    muzzles = build(body, gun)
    return TurretDesign(
        block=-1, size=size, base=foot.finished(size), body=body.finished(size),
        barrel=gun.finished(size),
        muzzles=[tuple((v - p) * size for v, p in zip(m, pivot)) for m in muzzles])


def paint_of(ship: Ship) -> Paint:
    """The colours of a ship: the most common one, a vivid one, and its engine light."""
    area, material = Counter(), Counter()
    for block in ship.blocks:
        if block.type in _PAINTED:
            x, y, z = block.size
            area[block.color[-6:].lower()] += x * y + y * z + x * z
            material[block.material] += 1
    if not area:
        return Paint("ff8c8c8c", "ff4d4d4d", "ffb0b0b0", tint(1), 1)
    main = area.most_common(1)[0][0]
    red, green, blue = _rgb(main)
    bright = max(red, green, blue)
    # on a black ship the dark parts would not show
    dark = _shade(main, 0.5) if bright > 0.35 else _shade(main, 1.5, 0.1)
    vivid = [c for c, a in area.most_common() if a >= _LEAST * area.total()
             and colorsys.rgb_to_hsv(*_rgb(c))[1] > _VIVID
             and max(abs(p - q) for p, q in zip(_rgb(c), (red, green, blue))) > 0.15]
    accent = "ff" + vivid[0] if vivid else _shade(main, 0.75 if bright > 0.6 else 1.35, 0.03)
    metal = material.most_common(1)[0][0]
    return Paint("ff" + main, dark, accent, tint(metal), metal)


def _rgb(color: str) -> tuple:
    return tuple(int(color[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _shade(color: str, factor: float, plus: float = 0.0) -> str:
    return "ff" + "".join("%02x" % round(255 * min(v * factor + plus, 1)) for v in _rgb(color))


def equip(ship: Ship, kind: str) -> Ship:
    """The ship with a design on every turret base that has room for a turret: of this kind, or
    of what the base is meant for (mounts.py)."""
    # a miner has its mining lasers there
    kinds = {"defence": "defence", "laser": "mining" if kind == "mining" else "laser"}
    paint, found = None, []
    for block in ship.blocks:
        if block.type != TURRET_BASE:
            continue
        axis, _ = open_side(block, ship.blocks)
        size = _STEP * math.floor(min(
            s for a, s in enumerate(block.size) if a != axis) / _STEP + 1e-6)
        if size >= _STEP:
            paint = paint or paint_of(ship)
            found.append(replace(design(kinds.get(block.mount, kind), size, paint), block=block.id))
    return replace(ship, turrets=found)


def open_side(base: Block, blocks: list[Block]) -> tuple[int, int]:
    """(axis, direction) of the face of a base that other blocks cover least, up if in doubt."""
    def covered(side):
        axis, direction = side
        face = (base.upper if direction > 0 else base.lower)[axis]
        others = [a for a in range(3) if a != axis]
        total = 0.0
        for b in blocks:
            if b is not base and b.lower[axis] - 1e-4 <= face <= b.upper[axis] + 1e-4:
                wide = [min(b.upper[a], base.upper[a]) - max(b.lower[a], base.lower[a])
                        for a in others]
                if min(wide) > 0:
                    total += wide[0] * wide[1]
        return total / math.prod(base.size[a] for a in others)

    sides = [(1, 1), (1, -1), (0, 1), (0, -1)]
    share = {side: covered(side) for side in sides}
    # flat bases stand on their large face
    return min(sides, key=lambda s: (share[s] > 0.05, base.size[s[0]], share[s]))


def shown(ship: Ship) -> list[Block]:
    """The blocks of all designs where the turrets stand, looking to the bow."""
    bases = {b.id: b for b in ship.blocks if b.type == TURRET_BASE}
    result = []
    for turret in ship.turrets:
        base = bases.get(turret.block)
        if base is None:
            continue
        axis, direction = open_side(base, ship.blocks)
        foot = [(l + u) / 2 for l, u in zip(base.lower, base.upper)]
        foot[axis] = (base.upper if direction > 0 else base.lower)[axis]
        for part in (turret.base, turret.body, turret.barrel):
            for block in part.blocks:
                ends = [_turn([v + p for v, p in zip(corner, part.position)], axis, direction)
                        for corner in (block.lower, block.upper)]
                result.append(replace(
                    block, look=_turn_code(block.look, axis, direction),
                    up=_turn_code(block.up, axis, direction),
                    lower=tuple(f + min(p) for f, p in zip(foot, zip(*ends))),
                    upper=tuple(f + max(p) for f, p in zip(foot, zip(*ends)))))
    return result


def _turn(point, axis: int, direction: int) -> tuple:
    """Turned about the long axis so that up is this direction."""
    x, y, z = point
    if axis == _Y:
        return direction * x, direction * y, z
    return direction * y, -direction * x, z


def _turn_code(code: int, axis: int, direction: int) -> int:
    axes = _axes()
    return axes.index(tuple(_turn(axes[code], axis, direction)))


@functools.cache
def _axes() -> list[tuple]:
    from avogen.blockshapes import _data
    return [tuple(axis) for axis in _data()["axes"]]
