"""Cockpits that the pictures show: glass instead of hull.

The dark panes of a canopy become glass. A cockpit that is built on to one side of the ship gets
a new nose, a glazed blunt cone with struts, as plates cannot show such a small round part.
"""

from dataclasses import replace

import numpy as np

from avogen.blockshapes import block_vertices, shape_of
from avogen.build import guns, merge
from avogen.build.solver import HULL_TYPES
from avogen.shipfile import Block

GLASS = {
    "Box": 170, "Edge": 171, "Corner": 172, "InnerCorner": 173, "OuterCorner": 174,
    "TwistedCorner1": 175, "TwistedCorner2": 176, "FlatCorner": 177}
# least score: of one picture on the hull, and of all together on a part of one side only, which
# is a cockpit or a dish in any case
_SURE, _SURE_PART = 0.5, 0.3
_NEAR = 0.12  # finds closer than this share of the length are one cockpit
_REACH = 0.6  # of the size of a cockpit around its middle belong to it
_DARK = 0.6  # a pane is at most so bright, as a share of the brightest large colour there
# the nose: its length as a share of its width, the size of its front as a share of its back,
# and the width of the struts and of the ring behind it as shares of the width
END = 0.06  # share of the ship's length from which the width of its back is taken
_LONG, _BLUNT, _STRUT = 0.85, 0.5, 0.07
# a round window, in radii: its rim, how deep that sits in the hull, how far the panes around the
# middle one and that stand out, the size of the middle one, and the thickness of the glass
_RIM, _SUNK, _RAISED, _MIDDLE, _PANE = 1.16, 0.35, (0.1, 0.24), 0.48, 0.05
_RAISED_BALL = 0.18, 0.36  # on a ball


def spots(found, length: float) -> list[tuple]:
    """(best score, score of all pictures together, point, size) of every cockpit; found:
    (score, point, normal, size) per picture."""
    result = []
    for score, point, _, size in sorted(found, key=lambda f: -f[0]):
        point = np.asarray(point, float)
        same = next((k for k, s in enumerate(result)
                     if np.linalg.norm(s[2] - point) < _NEAR * length), None)
        if same is None:
            result.append((score, score, point, size))
        else:
            best, together, at, wide = result[same]
            result[same] = best, 1 - (1 - together) * (1 - score), at, max(wide, size)
    return result


def build(blocks: list[Block], loose: int, found: list[tuple], parts: list[tuple]) -> tuple:
    """(blocks, how many of the last ones are thin fields) with the cockpits. found: spots in
    ship coordinates; parts: (lower, upper) of the front of every one-sided part."""
    size = max(b.upper[2] for b in blocks) - min(b.lower[2] for b in blocks)
    for lower, upper in parts:
        near = [score for _, score, point, _ in found
                if (point > np.subtract(lower, 0.03 * size)).all()
                and (point < np.add(upper, 0.03 * size)).all()]
        if near and max(near) >= _SURE_PART:
            return _nose(blocks, loose, lower, upper)
    for score, _, point, wide in found:
        if score >= _SURE:
            return _glazed(blocks, point, wide), loose
    return blocks, loose


def dome(blocks: list[Block], loose: int, point, radius: float, colour: str,
         on_ball: bool = False) -> tuple:
    """(blocks, how many of the last ones are thin fields) with a round window at the front of
    the hull at this point: a rim, eight panes around the middle one, which stands out. on_ball: the
    hull is a ball with a flat front (ball.py), on which the window stands further out."""
    from avogen.build import panels  # it imports the plates, which import this module

    x, y = float(point[0]), float(point[1])
    firm, fields = blocks[:len(blocks) - loose], blocks[len(blocks) - loose:]
    fronts = [b for b in firm if b.lower[0] < x < b.upper[0] and b.lower[1] < y < b.upper[1]]
    if not fronts:
        return blocks, loose
    front = max(b.upper[2] for b in fronts)
    rim = radius * _RIM
    back = front if on_ball else front - _SUNK * radius
    region = (x - rim, y - rim, back), (x + rim, y + rim, front + radius / 2)
    if any(b.upper[2] > region[1][2] and guns._meet(b, *region) for b in firm):
        return blocks, loose  # something large stands there
    corners = []  # of the square around the rim, where there was hull
    colours: dict[str, float] = {}
    for b in fronts if on_ball else firm:
        if on_ball or guns._meet(b, *region):
            colours[b.color] = colours.get(b.color, 0.0) + float(np.prod(b.size))
    frame = max((c for c, v in colours.items() if v >= 0.1 * sum(colours.values())),
                key=_brightness)
    kept = [[rest for b in group if b.type in guns._BOXES or not guns._meet(b, *region)
             for rest in guns._without(b, *region)] for group in (firm, fields)]

    def disc(size, corners=12, turn=0.5):
        angle = (np.arange(corners) + turn) * 2 * np.pi / corners
        return np.stack([np.cos(angle), np.sin(angle)], 1) * size / np.cos(np.pi / corners)

    least = radius / 60

    def layer(outlines, low, high, types, color):
        shape = panels.prisms([line + (x, y) for line in outlines], least)
        return panels.extruded(shape, 2, low, high, types, color)

    base, step = (front + r * radius for r in (_RAISED_BALL if on_ball else _RAISED))
    made = layer([disc(rim)], back, base, HULL_TYPES, frame)
    # the square corners that were hull before stay hull, up to the old front
    for sx in (-1, 1):
        for sy in (-1, 1) if not on_ball else ():
            at = x + sx * 0.93 * rim, y + sy * 0.93 * rim, (back + front) / 2
            if any(b.type in guns._BOXES and all(
                    b.lower[k] < at[k] < b.upper[k] for k in range(3)) for b in firm):
                corners.append((sx, sy))
    ring = disc(rim)
    for sx, sy in corners:
        own = [p for p in ring if p[0] * sx > 0 and p[1] * sy > 0]
        own.sort(key=lambda p: p[0] * sx)
        line = np.array([*own, (sx * rim, own[-1][1]), (sx * rim, sy * rim),
                         (own[0][0], sy * rim)])
        made += layer([line], back, front, HULL_TYPES, frame)
    # the panes, with struts between them
    strut, middle = _STRUT * radius, _MIDDLE * radius
    outer, inner = disc(radius, 8), disc(middle, 8)
    glass = []
    for k in range(8):
        a, b = outer[k], outer[(k + 1) % 8]
        c, d = inner[(k + 1) % 8], inner[k]
        along = (b - a) / np.linalg.norm(b - a) * strut / 2
        glass += layer([np.array([a + along, b - along, c - along, d + along])],
                       base, base + _PANE * radius, GLASS, colour)
    made += layer([inner * 0.97], base, step, HULL_TYPES, frame)
    glass += layer([inner * 0.97 * (1 - _STRUT)], step, step + _PANE * radius, GLASS, colour)
    return connected(kept[0] + made, kept[1] + glass)


def _glazed(blocks: list[Block], point, size: float) -> list[Block]:
    """The dark blocks around the point as glass."""
    here = [k for k, b in enumerate(blocks)
            if (np.abs((np.add(b.lower, b.upper)) / 2 - point) < _REACH * size).all()
            and max(b.size) < 1.5 * size]
    if not here:
        return blocks
    areas: dict[str, float] = {}
    for k in here:
        a, b, c = sorted(blocks[k].size)
        areas[blocks[k].color] = areas.get(blocks[k].color, 0.0) + b * c
    large = [c for c, area in areas.items() if area >= 0.05 * sum(areas.values())]
    limit = _DARK * max(map(_brightness, large))
    result = list(blocks)
    for k in here:
        block = blocks[k]
        shape = shape_of(block.type)
        if block.type == HULL_TYPES.get(shape) and _brightness(block.color) < limit:
            result[k] = replace(block, type=GLASS[shape])
    return result


def _brightness(colour: str) -> float:
    return sum(int(colour[k:k + 2], 16) * w for k, w in ((2, 0.3), (4, 0.59), (6, 0.11)))


def _nose(blocks: list[Block], loose: int, lower, upper) -> tuple:
    """The part of a ship in these bounds, up to its front end, as a glazed cone."""
    from avogen.build.plates import _orientations  # it imports this module

    x0, y0, _ = lower
    x1, y1, front = upper
    width, height = x1 - x0, y1 - y0
    strut = _STRUT * min(width, height)
    back = front - _LONG * min(width, height)
    region = (x0, y0, back - strut), (x1, y1, front)
    hidden = [b for b in blocks if guns._meet(b, *region)]
    if not hidden:
        return blocks, loose
    colours: dict[str, float] = {}
    for b in hidden:
        colours[b.color] = colours.get(b.color, 0.0) + float(np.prod(b.size))
    frame = max((c for c, v in colours.items() if v >= 0.05 * sum(colours.values())),
                key=_brightness)
    panes = min((b.color for b in blocks), key=_brightness)  # a ship has few colours
    kept = [[rest for b in group if b.type in guns._BOXES or not guns._meet(b, *region)
             for rest in guns._without(b, *region)]
            for group in (blocks[:len(blocks) - loose], blocks[len(blocks) - loose:])]

    def block(low, high, shape="Box", way=(1, 3), glass=True):
        return Block(
            id=0, parent=-1, lower=tuple(map(float, low)), upper=tuple(map(float, high)),
            type=(GLASS if glass else HULL_TYPES)[shape], material=0, look=way[0], up=way[1],
            color=panes if glass else frame)

    inner = [(a + (1 - _BLUNT) / 2 * (b - a), b - (1 - _BLUNT) / 2 * (b - a))
             for a, b in ((x0, x1), (y0, y1))]
    bars = [((a + b - strut) / 2, (a + b + strut) / 2) for a, b in inner]
    across, up = ([(a, c, True), (c, d, False), (d, b, True)]
                  for (a, b), (c, d) in zip(inner, bars))
    made = [block(*((x0, y0, back - strut), (x1, y1, back)), glass=False)]
    for a, b, pane in across:
        if not pane:
            made.append(block((a, inner[1][0], back), (b, inner[1][1], front), glass=False))
            continue
        made += [block((a, c, back), (b, d, front), glass=clear) for c, d, clear in up]
    turns = _orientations()
    for side, (a, b) in ((-1, (y0, inner[1][0])), (1, (inner[1][1], y1))):
        made += [block((c, a, back), (d, b, front), "Edge", turns[0, side, 1], clear)
                 for c, d, clear in across]
    for side, (a, b) in ((-1, (x0, inner[0][0])), (1, (inner[0][1], x1))):
        made += [block((a, c, back), (b, d, front), "Edge", turns[1, side, 1], clear)
                 for c, d, clear in up]
    for sx, (a, b) in ((-1, (x0, inner[0][0])), (1, (inner[0][1], x1))):
        for sy, (c, d) in ((-1, (y0, inner[1][0])), (1, (inner[1][1], y1))):
            made.append(block((a, c, back), (b, d, front), "OuterCorner",
                              _pyramid(-sx, -sy), False))
    return connected(kept[0] + made, kept[1])


def connected(firm: list[Block], fields: list[Block]) -> tuple:
    """Without the crumbs that hung on what was cut away."""
    blocks = firm + fields
    held = {k for k, _ in merge.spanning_tree(
        [(b.lower, b.upper, block_vertices(b)) for b in blocks])}
    if len(held) < 0.9 * len(blocks):
        return blocks, len(fields)
    return ([b for k, b in enumerate(blocks) if k in held],
            sum(k in held for k in range(len(firm), len(blocks))))


def _pyramid(x: int, y: int) -> tuple[int, int]:
    """(look, up) of a pyramid on the back side with its tip over this corner."""
    from avogen.build import ramps

    return ramps.orientation(ramps._outer(2, -1, (x, y, 1)))
