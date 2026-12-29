"""The light over the engines of a glowing stern, with struts and rings of hull in front.

A strip is divided into panels like windows; a round nozzle has twelve sides inside a ring, some
with a core, a second ring or a cross in the middle. The hull parts stand a little further back than the light.
"""

import functools
import itertools
from dataclasses import dataclass, field, replace

from avogen.blockshapes import block_vertices
from avogen.build.hull import GLOW_TYPES
from avogen.shipfile import Block

HULL = {"Box": 1, "Edge": 100}
# width of a panel and of a strut as shares of the height of the strip
_PANELS, _STRUT = (1.15, 2.4, 1.7), 0.1
# what is in the middle of a nozzle: nothing, a dark core, a second ring or a cross
STYLES = "ring", "core", "double", "ring", "cross", "core", "double"
# nozzles down to this share of the size of a larger one look like it
_ALIKE = 0.8
# corners of a shape with twelve sides, as shares of its half width
_FAR, _NEAR = 0.732, 0.268
# half widths as shares of that of the light: core, second ring; its opening as a share of it,
# and what the octagons lose at their corners
_CORE, _DOUBLE, _INNER, _CUT = 0.42, 0.62, 0.65, 0.35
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
    around: dict = field(default_factory=dict)
    upright: bool = False  # a strip from bottom to top: x and y are exchanged
    style: str = "ring"  # of a nozzle, one of STYLES
    panel: float = _PANELS[0]  # width of the panels of a strip in heights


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
    number = round((right - left) / (light.panel * height))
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


def _carved(boxes: list, hole: tuple) -> list:
    """Flat boxes (x0, x1, y0, y1) without the hole."""
    result = []
    for x0, x1, y0, y1 in boxes:
        a, b = max(x0, hole[0]), min(x1, hole[1])
        c, d = max(y0, hole[2]), min(y1, hole[3])
        if a >= b or c >= d:
            result.append((x0, x1, y0, y1))
        else:
            result += [(x0, a, y0, y1), (b, x1, y0, y1), (a, b, y0, c), (a, b, d, y1)]
    return result


def _nozzle(builder: _Builder, light: Light) -> None:
    """A ring around a light with twelve sides, which looks round, and what the style puts in
    its middle."""
    (x0, x1, rear, _, front), = light.parts
    x, y = (x0 + x1) / 2, (light.bottom + light.top) / 2
    width, height = (x1 - x0) / 2, (light.top - light.bottom) / 2
    short = 2 * min(width, height)
    glow = rear + min(_DEEP * short, (front - rear) / 2)
    a, b = width - _RING * short, height - _RING * short
    far, near = _FAR, _NEAR

    def box(u0, u1, v0, v1, lit, full=None, color=None):
        """From the middle; `full`: the right and upper end of the full faces of a wedge."""
        builder.add((x + min(u0, u1), y + min(v0, v1), glow if lit else rear),
                    (x + max(u0, u1), y + max(v0, v1), front), lit, full, color)

    def corners(c, d, cut_c, cut_d, lit):
        """An octagon with its corners in the other kind, inside a rectangle of that kind."""
        for sx, sy in itertools.product((-1, 1), repeat=2):
            rect = sx * (c - cut_c), sx * c, sy * (d - cut_d), sy * d
            box(*rect, lit, ((0, sx < 0), (1, sy < 0)))
            box(*rect, not lit, ((0, sx > 0), (1, sy > 0)))
        for part in ((-c, c, cut_d - d, d - cut_d), (cut_c - c, c - cut_c, d - cut_d, d),
                     (cut_c - c, c - cut_c, -d, cut_d - d)):
            yield part

    # the light that has no slanted side: the middle and one box towards each side
    lit = [(-far * a, far * a, -far * b, far * b)]
    lit += [(-near * a, near * a, *side) for side in ((-b, -far * b), (far * b, b))]
    lit += [(*side, -near * b, near * b) for side in ((-a, -far * a), (far * a, a))]
    if light.style == "cross":
        bar, hub = _BAR * short / 2, _HUB * short / 2
        box(-hub, hub, -hub, hub, False)
        for sign in (-1, 1):
            box(sign * hub, sign * a, -bar, bar, False)
            box(-bar, bar, sign * hub, sign * b, False)
        for hole in ((-a, a, -bar, bar), (-bar, bar, -b, b), (-hub, hub, -hub, hub)):
            lit = _carved(lit, hole)
    elif light.style in ("core", "double"):
        size = _CORE if light.style == "core" else _DOUBLE
        c, d = size * a, size * b
        lit = _carved(lit, (-c, c, -d, d))
        dark = list(corners(c, d, _CUT * c, _CUT * d, False))
        if light.style == "double":
            inner = _INNER * c, _INNER * d
            dark = [part for box_ in dark for part in _carved(
                [box_], (-inner[0], inner[0], -inner[1], inner[1]))]
            for part in corners(*inner, _CUT * inner[0], _CUT * inner[1], True):
                box(*part, True)
        for part in dark:
            box(*part, False)
    for part in lit:
        box(*part, True)

    # the straight sides of the ring
    for sign in (-1, 1):
        box(-far * a, far * a, sign * b, sign * height, False)
        box(sign * a, sign * width, -far * b, far * b, False)
    for sx, sy in itertools.product((-1, 1), repeat=2):
        inner, outer = ((0, sx < 0), (1, sy < 0)), ((0, sx > 0), (1, sy > 0))
        for rect in ((sx * near * a, sx * far * a, sy * far * b, sy * b),
                     (sx * far * a, sx * a, sy * near * b, sy * far * b)):
            box(*rect, True, inner)
            box(*rect, False, outer)
        rect = sx * far * a, sx * width, sy * far * b, sy * height
        box(*rect, False, inner)
        around = light.around.get((sx > 0, sy > 0))
        if around:
            box(*rect, False, outer, around)


def styled(lights: list[Light], seed: int) -> list[Light]:
    """The lights in the looks of this ship: those of about the same size, as on both sides,
    look alike, others differ."""
    size = lambda light: min(light.top - light.bottom, light.parts[-1][1] - light.parts[0][0])
    first, result = seed % len(STYLES), {}
    kinds = []  # sizes of the nozzles so far, the largest first
    for n in sorted(range(len(lights)), key=lambda n: -size(lights[n])):
        light = lights[n]
        if light.kind == "strip":
            result[n] = replace(light, panel=_PANELS[seed % len(_PANELS)])
            continue
        if not kinds or size(light) < _ALIKE * kinds[-1]:
            kinds.append(size(light))
        result[n] = replace(light, style=STYLES[(first + len(kinds) - 1) % len(STYLES)])
    return [result[n] for n in range(len(lights))]
