"""What every ship is made of: block types, limits, the tree of blocks and the check of a ship."""

import functools
import math
from dataclasses import replace

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from avogen.blockshapes import block_vertices
from avogen.build import merge
from avogen.shipfile import Block, Ship

MAX_BLOCKS = 4000
MAX_COLORS = 8
TURRET_BASE = 20
BOXES = (1, 150)  # hull and glowing blocks without slants
# hull block types; the order decides between equally good templates
HULL_TYPES = {
    "Box": 1,
    "Edge": 100,
    "Corner": 101,
    "InnerCorner": 102,
    "OuterCorner": 103,
    "FlatCorner": 112,
    "TwistedCorner1": 108,
    "TwistedCorner2": 109,
}
# block types of the glowing shapes
GLOW_TYPES = {
    "Box": 150,
    "Edge": 151,
    "Corner": 152,
    "InnerCorner": 153,
    "OuterCorner": 154,
    "TwistedCorner1": 155,
    "TwistedCorner2": 156,
    "FlatCorner": 157,
}
GLASS_TYPES = {
    "Box": 170, "Edge": 171, "Corner": 172, "InnerCorner": 173, "OuterCorner": 174,
    "TwistedCorner1": 175, "TwistedCorner2": 176, "FlatCorner": 177}


class BuildError(RuntimeError):
    """No valid ship can be built."""


def link(blocks: list[Block], shapes: list) -> Ship:
    """Make the blocks, given with their (lower, upper, vertices), a tree."""
    tree = merge.spanning_tree(shapes)
    if len(tree) != len(blocks):
        raise BuildError("Die Blöcke hängen nicht zusammen.")
    position = {block: i for i, (block, _) in enumerate(tree)}
    for block, parent in tree:
        blocks[block].id = position[block]
        blocks[block].parent = position.get(parent, -1)
    return Ship([blocks[block] for block, _ in tree])


def check_ship(ship: Ship) -> list[str]:
    """What is wrong with a ship, in German; empty if it is valid."""
    blocks = ship.blocks
    if not blocks:
        return ["Das Schiff hat keine Blöcke."]
    errors = []
    if len(blocks) > MAX_BLOCKS:
        errors.append(f"Zu viele Blöcke: {len(blocks)} (höchstens {MAX_BLOCKS}).")
    if len({b.color.lower() for b in blocks}) > MAX_COLORS:
        errors.append(f"Mehr als {MAX_COLORS} Farben.")

    shapes = {}
    for b in blocks:
        if not all(math.isfinite(v) for v in (*b.lower, *b.upper)):
            errors.append(f"Block {b.id}: ungültige Koordinate.")
        elif not all(size > 0 for size in b.size):
            errors.append(f"Block {b.id}: Größe null oder negativ.")
        elif not (0 <= b.look < 6 and 0 <= b.up < 6) or b.look // 2 == b.up // 2:
            errors.append(f"Block {b.id}: look und up liegen auf derselben Achse.")
        else:
            shapes[b.id] = (b.lower, b.upper, block_vertices(b))

    by_id = {b.id: b for b in blocks}
    if len(by_id) != len(blocks):
        errors.append("Blocknummern sind doppelt.")
    roots = [b for b in blocks if b.parent == -1]
    if len(roots) != 1:
        errors.append(f"Der Baum braucht genau eine Wurzel, nicht {len(roots)}.")
    coordinates = (v for b in blocks for v in (*b.lower, *b.upper) if math.isfinite(v))
    extent = max(map(abs, coordinates), default=0.0)
    tolerance = max(extent, 1.0) * 1e-6

    children: dict[int, list[int]] = {}
    for b in blocks:
        if b.parent == -1:
            continue
        children.setdefault(b.parent, []).append(b.id)
        if b.parent not in by_id:
            errors.append(f"Block {b.id}: Elternblock {b.parent} fehlt.")
        elif b.id in shapes and b.parent in shapes \
                and not merge.touches(shapes[b.id], shapes[b.parent], tolerance):
            errors.append(f"Block {b.id} berührt seinen Elternblock {b.parent} nicht.")
    reached = [b.id for b in roots]
    seen = set(reached)
    for parent in reached:
        for child in children.get(parent, ()):
            if child not in seen:
                seen.add(child)
                reached.append(child)
    if len(seen) < len(by_id):
        errors.append(f"{len(by_id) - len(seen)} Blöcke hängen nicht am Baum.")

    ids = list(shapes)
    if not ids:
        return errors
    lower = np.array([shapes[i][0] for i in ids])
    upper = np.array([shapes[i][1] for i in ids])
    for n, i in enumerate(ids):
        common = np.minimum(upper[n + 1:], upper[n]) - np.maximum(lower[n + 1:], lower[n])
        for m in np.flatnonzero((common > tolerance).all(1)) + n + 1:
            if overlap(shapes[i][2], shapes[ids[m]][2], tolerance):
                errors.append(f"Blöcke {i} und {ids[m]} überlappen sich.")
    return errors


def overlap(first, second, tolerance: float) -> bool:
    """Whether two convex blocks share volume: a ball larger than the tolerance fits in both."""
    planes = np.vstack([ConvexHull(np.array(v)).equations for v in (first, second)])
    normals, offsets = planes[:, :3], planes[:, 3]
    result = linprog(
        [0, 0, 0, -1],
        A_ub=np.c_[normals, np.ones(len(planes))], b_ub=-offsets,
        bounds=[(None, None)] * 3 + [(0, None)],
    )
    return bool(result.success and result.x[3] > tolerance)


def meet(block: Block, lower, upper) -> bool:
    small = 1e-6 * max(block.size)
    return all(min(a, b) - max(c, d) > small
               for a, b, c, d in zip(block.upper, upper, block.lower, lower))


def without(block: Block, lower, upper) -> list[Block]:
    """What is left of a box outside of this region."""
    if not meet(block, lower, upper):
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


@functools.cache
def orientation(wedge) -> tuple[int, int]:
    """(look, up) of a piece with a pointed corner."""
    name, corners = wedge
    for look in range(6):
        for up in range(6):
            if look // 2 == up // 2:
                continue
            block = Block(0, -1, (-1,) * 3, (1,) * 3, HULL_TYPES[name], 0, look, up, "")
            if tuple(sorted(tuple(int(v) for v in p) for p in block_vertices(block))) == corners:
                return look, up
    raise ValueError(f"{name}: {corners}")


@functools.cache
def wedge_orientations() -> dict:
    """(look, up) of a wedge by its long axis and the signs of its missing edge."""
    found = {}
    for look in range(6):
        for up in range(6):
            if look // 2 == up // 2:
                continue
            block = Block(0, -1, (-1,) * 3, (1,) * 3, HULL_TYPES["Edge"], 0, look, up, "")
            corners = {tuple(int(v) for v in p) for p in block_vertices(block)}
            missing = [
                (x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)
                if (x, y, z) not in corners]
            long = [k for k in range(3) if missing[0][k] != missing[1][k]]
            signs = (missing[0][k] for k in range(3) if k != long[0])
            found.setdefault((long[0], *signs), (look, up))
    return found
