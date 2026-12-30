"""A ball in the middle of the ship, as the cabin of some fighters.

Plates (see plates.py) make a drum with many edges of it. So a ball that shows in the outlines
from the front and from above is built anew from boxes, wedges and corners: seen along any axis
it has twelve sides. It is flat at the front, where its window sits, at the stern and where the
arms to the wings are fixed.
"""

import itertools
from dataclasses import replace

import numpy as np

from avogen.build import cockpit, guns
from avogen.build.solver import HULL_TYPES
from avogen.shipfile import Block

# corners of a shape with twelve sides, as shares of its radius
FAR, _NEAR = 0.732, 0.268
_IN = 1.09  # a corner of the raster belongs to the ball up to this distance, in radii
# the outline is looked at up to where it is this high; it is off a circle by at most so much, and
# the radii of a ball differ by at most this factor
_LOW, _OFF, _OBLONG = 0.72, 0.06, 1.25
# where the arms are measured, in radii; they are this much smaller than the ball
_ARM, _SLIM = 1.12, 0.8


def find(solid: np.ndarray) -> tuple | None:
    """(centre, radii) in cells of a ball around x = 0; solid: the half of the ship from x = 0."""
    radii, centre, widths = [], [], []
    for axis in (1, 2):  # seen from the front, seen from above
        outline = solid.any(3 - axis)
        rows = [np.flatnonzero(row) for row in outline]
        if not len(rows[0]):
            return None
        low, high = rows[0][0], rows[0][-1] + 1
        middle, radius = (low + high) / 2, (high - low) / 2
        heights = []
        for row in rows:
            if not len(row) or (row[-1] + 1 - row[0]) / 2 < _LOW * radius:
                break
            heights.append((row[-1] + 1 - row[0]) / 2 / radius)
        heights = np.minimum(np.array(heights), 1)
        at = np.arange(len(heights)) + 0.5
        # the width from the lower part, as the upper one is flat
        steep = heights < 0.95
        if np.count_nonzero(steep) < 3:
            return None
        width = float(np.median(at[steep] / np.sqrt(1 - heights[steep] ** 2)))
        if np.abs(heights - np.sqrt(np.maximum(1 - (at / width) ** 2, 0))).max() > 2 * _OFF or (
                np.abs(heights - np.sqrt(np.maximum(1 - (at / width) ** 2, 0))).mean() > _OFF):
            return None
        radii.append(radius)
        centre.append(middle)
        widths.append(width)
    radii = [float(np.mean(widths)), *map(float, radii)]
    if max(radii) > _OBLONG * min(radii) or max(widths) > _OBLONG * min(widths):
        return None
    return (0.0, *map(float, centre)), tuple(radii)


def build(blocks: list[Block], fields: int, centre, radii) -> tuple:
    """(blocks, how many of the last ones are thin fields) with the ball in ship coordinates."""
    firm, thin = blocks[:len(blocks) - fields], blocks[len(blocks) - fields:]
    centre, radii = np.array(centre, float), np.array(radii, float)
    side = FAR * radii[0]
    low, high = centre - radii * (FAR, 1.02, 1.02), centre + radii * (FAR, 1.02, 1.02)

    # the arms: what goes on beside the ball
    arms = [b for b in firm if b.lower[0] < _ARM * radii[0] < b.upper[0]]
    beside = [b for b in arms if (np.subtract(b.upper, b.lower)[1:] < 2 * radii[1:]).all()]
    if not beside:
        return blocks, fields
    reach = np.array([np.min([b.lower[1:] for b in beside], 0),
                      np.max([b.upper[1:] for b in beside], 0)])
    if (reach[0] < centre[1:] - _SLIM * radii[1:]).any() or (
            reach[1] > centre[1:] + _SLIM * radii[1:]).any():
        return blocks, fields

    colours: dict[str, float] = {}
    kept: list[Block] = []
    for block in firm:
        boxy = block.type in guns._BOXES
        if guns._meet(block, low, high):
            colours[block.color] = colours.get(block.color, 0.0) + float(np.prod(block.size))
            if not boxy:
                continue
        for rest in guns._without(block, low, high) if boxy else [block]:
            middle = abs(rest.lower[0] + rest.upper[0]) / 2
            if middle < _ARM * radii[0] and rest.lower[2] < high[2] and rest.upper[2] > low[2]:
                a = np.maximum(rest.lower[1:], reach[0])
                b = np.minimum(rest.upper[1:], reach[1])
                if (b - a < 1e-6).any():
                    continue
                if (a > np.add(rest.lower[1:], 1e-9)).any() or (
                        b < np.subtract(rest.upper[1:], 1e-9)).any():
                    if not boxy:
                        continue
                    rest = replace(rest, lower=(rest.lower[0], *map(float, a)),
                                   upper=(rest.upper[0], *map(float, b)))
            kept.append(rest)
    if not colours:
        return blocks, fields
    colour = max(colours, key=colours.get)
    zone = centre - radii * (_ARM, 1.1, 1.1), centre + radii * (_ARM, 1.1, 1.1)
    thin = [b for b in thin if not guns._meet(b, *zone)]
    # the sides exactly where the arms end
    ends = [min((b.lower[0] for b in kept if abs(b.lower[0] - side) < 1e-6), default=side),
            max((b.upper[0] for b in kept if abs(b.upper[0] + side) < 1e-6), default=-side)]
    made = _pieces(centre, radii, colour, ends)
    return cockpit.connected(made + kept, thin)


def _pieces(centre, radii, colour: str, ends) -> list[Block]:
    from avogen.build import ramps  # these import this module
    from avogen.build.plates import _orientations

    marks = np.array([-1, -FAR, -_NEAR, _NEAR, FAR, 1])
    lines = [centre[a] + marks * radii[a] for a in range(3)]
    lines[0][1], lines[0][4] = ends[1], ends[0]
    full = np.zeros((5, 5, 5), bool)
    result = []

    def piece(low, high, shape, way):
        look, up = way
        result.append(Block(
            id=0, parent=-1, lower=tuple(map(float, low)), upper=tuple(map(float, high)),
            type=HULL_TYPES[shape], material=0, look=look, up=up, color=colour))

    def block(lower, upper, shape, way):
        piece([lines[a][lower[a]] for a in range(3)], [lines[a][upper[a]] for a in range(3)],
              shape, way)

    def without_corner(cell, inside):
        """A box without a corner in halves along each axis: only the four parts at that corner
        are slanted, the engines may take the others."""
        missing = next(s for s in itertools.product((-1, 1), repeat=3) if s not in inside)
        ends = [(lines[a][c], (lines[a][c] + lines[a][c + 1]) / 2, lines[a][c + 1])
                for a, c in enumerate(cell)]

        def part(near, shape="Box", way=(1, 3), whole=None):
            """near: per axis whether it is the half at the missing corner."""
            half = [int((s > 0) == n) for s, n in zip(missing, near)]
            low = [0 if a == whole else h for a, h in enumerate(half)]
            high = [2 if a == whole else h + 1 for a, h in enumerate(half)]
            piece([ends[a][k] for a, k in enumerate(low)],
                  [ends[a][k] for a, k in enumerate(high)], shape, way)

        opposite = tuple(-s for s in missing)
        tip = tuple(sorted(s for s in itertools.product((-1, 1), repeat=3)
                           if sum(a != b for a, b in zip(s, opposite)) <= 1))
        part((True,) * 3, "Corner", ramps.orientation(("Corner", tip)))
        for far in range(3):
            part([a != far for a in range(3)], "InnerCorner",
                 ramps.orientation(("InnerCorner", inside)))
        part((False,) * 3, whole=0)
        part((False, True, False))
        part((False, False, True))

    for cell in itertools.product(range(1, 4), range(5), range(1, 4)):
        corners = {}
        for signs in itertools.product((-1, 1), repeat=3):
            at = marks[[c + (s > 0) for c, s in zip(cell, signs)]]
            corners[signs] = bool(np.linalg.norm(at) <= _IN)
        inside = tuple(sorted(s for s, own in corners.items() if own))
        upper = [c + 1 for c in cell]
        if len(inside) == 8:
            full[cell] = True
        elif len(inside) == 7:
            without_corner(cell, inside)
        elif len(inside) == 6:
            missing = np.array([s for s, own in corners.items() if not own])
            axis = int(np.flatnonzero(missing[0] != missing[1])[0])
            signs = [int(v) for k, v in enumerate(missing[0]) if k != axis]
            block(cell, upper, "Edge", _orientations()[(axis, *signs)])
        elif len(inside) == 4:
            block(cell, upper, "Corner", ramps.orientation(("Corner", inside)))
    # as few boxes as there are
    while full.any():
        best = None
        for a in np.argwhere(full):
            for b in np.argwhere(full) + 1:
                if (b > a).all() and full[tuple(map(slice, a, b))].all():
                    size = np.prod([lines[k][b[k]] - lines[k][a[k]] for k in range(3)])
                    if best is None or size > best[0] + 1e-9:
                        best = size, a, b
        _, a, b = best
        full[tuple(map(slice, a, b))] = False
        block(a, b, "Box", (1, 3))
    return result
