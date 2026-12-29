"""The light over the engines of a glowing stern, with struts and rings of hull in front.

A strip is divided into panels like windows; a round nozzle is an octagon inside a ring, with a
cross. The hull parts stand a little further back than the light.
"""

import functools
import itertools
from dataclasses import dataclass, field, replace

from avogen.blockshapes import block_vertices
from avogen.build.hull import GLOW_TYPES
from avogen.shipfile import Block

HULL = {"Box": 1, "Edge": 100}
# width of a panel and of a strut as shares of the height of the strip
_PANEL, _STRUT = 1.15, 0.1
# shares of the shorter side of a nozzle: ring, bars of the cross, its hub
_RING, _BAR, _HUB = 0.09, 0.05, 0.2
# how much deeper than the struts the light lies, as a share of the same length
_DEEP = 0.08
_EPS = 1e-4
# the game's colours of the materials, from Material().color; titanium is white there, its light
# gets a cool shade
MATERIAL_COLORS = ((1.0, 0.7, 0.5), (0.8, 0.9, 1.0), (0.3, 1.0, 0.3), (0.3, 0.6, 1.0),
                   (1.0, 1.0, 0.3), (1.0, 0.5, 0.2), (0.98, 0.15, 0.15))
# share of the ship's own light in the mix with a colourless material, and what every colour
# gets of white and loses of its brightness: glowing blocks look much stronger in the game
_OWN, _PALE, _DIM = 0.45, 0.15, 0.88


@dataclass
class Light:
    """In coordinates. A strip has per part (x0, x1, rear at x0, rear at x1, front), from left to
    right; a nozzle one part, and per corner (left or right, bottom or top) the colour of the
    hull around it, if there is any."""

    kind: str  # "strip" or "nozzle"
    color: str | None  # of the light in the image, if the stern glows there
    bottom: float
    top: float
    parts: list
    corner: float = 0.0  # length that a nozzle loses at each corner
    around: dict = field(default_factory=dict)
    upright: bool = False  # a strip from bottom to top: x and y are exchanged


def tint(material: int, own: str | None = None) -> str:
    """The light of engines of this material on a ship whose stern glows in the colour `own`."""
    base = MATERIAL_COLORS[material]
    if own:
        share = _OWN * (min(base) / max(base)) ** 2
        image = [int(own[i:i + 2], 16) / 255 for i in (2, 4, 6)]
        base = [(1 - share) * b + share * o for b, o in zip(base, image)]
    return "ff" + "".join(
        "%02x" % round(255 * _DIM * ((1 - _PALE) * b + _PALE)) for b in base)


@functools.cache
def edge(full: tuple) -> tuple:
    """(look, up) of the wedge whose full faces are at these (axis, upper end)."""
    for look, up in itertools.product(range(6), repeat=2):
        if look // 2 != up // 2:
            points = block_vertices(Block(
                0, -1, (0.0,) * 3, (1.0,) * 3, HULL["Edge"], 0, look, up, "ffffffff"))
            if all(sum(p[axis] == float(end) for p in points) == 4 for axis, end in full):
                return look, up
    raise ValueError(full)


class _Builder:
    def __init__(self, light: Light, frame: str, material: int):
        self.light, self.frame, self.material = light, frame, material
        self.blocks: list[Block] = []

    def add(self, lower, upper, lit: bool, full=None, color=None) -> None:
        if min(b - a for a, b in zip(lower, upper)) < _EPS:
            return
        shape = "Edge" if full else "Box"
        look, up = edge(full) if full else (1, 3)
        self.blocks.append(Block(
            0, -1, tuple(map(float, lower)), tuple(map(float, upper)),
            (GLOW_TYPES if lit else HULL)[shape], self.material, look, up,
            color or (self.light.color if lit else self.frame)))


def build(light: Light, frame: str, material: int) -> list[Block]:
    """The blocks of a light; `frame` is the colour of struts and rings."""
    builder = _Builder(light, frame, material)
    if light.kind == "strip" and light.upright:
        _strip(builder, light)
        turn = lambda p: (p[1], p[0], p[2])
        return [replace(b, lower=turn(b.lower), upper=turn(b.upper)) for b in builder.blocks]
    (_strip if light.kind == "strip" else _nozzle)(builder, light)
    return builder.blocks


def _strip(builder: _Builder, light: Light) -> None:
    height = light.top - light.bottom
    left, right = light.parts[0][0], light.parts[-1][1]
    number = round((right - left) / (_PANEL * height))
    half = _STRUT * height / 2
    struts = []
    if number >= 2:
        struts = [(left, left + 2 * half), (right - 2 * half, right)]
        struts += [(x - half, x + half) for i in range(1, number)
                   for x in [left + (right - left) * i / number]]
    deep = min(_DEEP * height, *((front - max(z0, z1)) / 2 for *_, z0, z1, front in light.parts))
    for x0, x1, z0, z1, front in light.parts:
        rear = lambda x: z0 + (z1 - z0) * (x - x0) / (x1 - x0)
        cuts = {x0, x1} | {min(max(x, x0), x1) for strut in struts for x in strut}
        cuts = sorted(cuts)
        cuts = [x for i, x in enumerate(cuts) if not i or x - cuts[i - 1] > _EPS]
        cuts[-1] = x1
        for a, b in zip(cuts, cuts[1:]):
            middle = (a + b) / 2
            if any(low < middle < high for low, high in struts):
                builder.add((a, light.bottom, min(rear(a), rear(b))), (b, light.top, front), False)
                continue
            shift = deep if struts else 0.0
            low, high = sorted((rear(a) + shift, rear(b) + shift))
            if high - low > _EPS:
                builder.add((a, light.bottom, low), (b, light.top, high), True,
                            ((2, True), (0, rear(b) < rear(a))))
            else:
                high = low
            builder.add((a, light.bottom, high), (b, light.top, front), True)


def _nozzle(builder: _Builder, light: Light) -> None:
    (x0, x1, rear, _, front), = light.parts
    y0, y1, cut = light.bottom, light.top, light.corner
    short = min(x1 - x0, y1 - y0)
    ring, bar = _RING * short, _BAR * short / 2
    hub = _HUB * short / 2
    glow = rear + min(_DEEP * short, (front - rear) / 2)
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    box = lambda a, b, c, d, lit, full=None, color=None: builder.add(
        (min(a, b), min(c, d), glow if lit else rear), (max(a, b), max(c, d), front), lit, full,
        color)
    # the straight sides of the ring
    box(x0 + cut, x1 - cut, y0, y0 + ring, False)
    box(x0 + cut, x1 - cut, y1 - ring, y1, False)
    box(x0, x0 + ring, y0 + cut, y1 - cut, False)
    box(x1 - ring, x1, y0 + cut, y1 - cut, False)
    # hub and cross
    box(x - hub, x + hub, y - hub, y + hub, False)
    box(x - bar, x + bar, y0 + ring, y - hub, False)
    box(x - bar, x + bar, y + hub, y1 - ring, False)
    box(x0 + ring, x - hub, y - bar, y + bar, False)
    box(x + hub, x1 - ring, y - bar, y + bar, False)
    for right, top in itertools.product((False, True), repeat=2):
        # from the outer corner inwards
        ox, sx = (x1, -1) if right else (x0, 1)
        oy, sy = (y1, -1) if top else (y0, 1)
        at_x, at_y = lambda v: ox + sx * v, lambda v: oy + sy * v
        inner = (0, not right), (1, not top)
        outer = (0, right), (1, top)
        around = light.around.get((right, top))
        if around:
            box(at_x(0), at_x(ring), at_y(0), at_y(cut), False, color=around)
            box(at_x(ring), at_x(cut), at_y(0), at_y(ring), False, color=around)
        else:
            box(at_x(0), at_x(ring), at_y(cut - ring), at_y(cut), False, inner)
            box(at_x(cut - ring), at_x(cut), at_y(0), at_y(ring), False, inner)
        box(at_x(ring), at_x(cut), at_y(ring), at_y(cut), True, inner)
        box(at_x(ring), at_x(cut), at_y(ring), at_y(cut), False, outer)
        # the light of this quarter around hub and cross
        box(at_x(cut), x - sx * hub, at_y(ring), at_y(cut), True)
        box(x - sx * hub, x - sx * bar, at_y(ring), y - sy * hub, True)
        box(at_x(ring), x - sx * hub, at_y(cut), y - sy * bar, True)
