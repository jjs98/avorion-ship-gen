"""Put armour and functional blocks into a finished hull without changing how it looks.

The hull's plain boxes are redistributed: functional boxes are cut out of them, the rest is
merged again into armour (outer layer) and hull. Wedges and glowing blocks keep their place.
With a symmetric hull the interior is planned on the right half and mirrored.
"""

from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage

from avogen.blockshapes import block_vertices, shape_of
from avogen.build.hull import MAX_BLOCKS, MAX_COLORS, BuildError, link
from avogen.interior.grid import (
    Grid, eroded, grow, join, largest_boxes, subtract, thickness,
)
from avogen.interior.options import (
    ALWAYS, AMOUNTS, ARMOR, CLASSES, EXTRAS, LABELS, MATERIALS, OPTIONAL, InteriorOptions,
    buildable,
)
from avogen.interior.values import Values, load_data, ship_values, usable_material
from avogen.shipfile import Block, Ship

ARMOR_TYPE = 8
# hull shapes and their armour
ARMOR_OF = {100: 104, 101: 105, 102: 106, 103: 107, 108: 110, 109: 111, 112: 113}
GLOW_IDS = range(150, 158)
BRIGHTNESS = {0: 1.12, 1: 1.12, 2: 1.08}
# as shares of the ship's length: the thinnest outer layer and the widest grid cell
_SKIN, _CELL = 0.0075, 0.011
# share of the usable volume that has its mirror image, from which the interior is mirrored
_SYMMETRIC = 0.6
# share of the interior that the class fills
_FILL = 0.92
_ROUNDS = 7
# storage loses a fixed margin on every edge: smaller blocks hold next to nothing
_LEAST_EDGE = {"CargoBay": 0.65, "Hangar": 0.8, "TorpedoStorage": 0.4}
# large boxes that make up the space behind the armour (per half): fewer give fewer blocks
_CORE_BOXES = (48, 24, 10, 4)


@dataclass
class InteriorResult:
    ship: Ship
    values: Values
    placed: dict[str, float] = field(default_factory=dict)  # volume per component
    notes: list[str] = field(default_factory=list)


def brighten(color: str, material: int) -> str:
    """The colour that looks like `color` under the material's plate texture in the game."""
    channels = [int(color[i:i + 2], 16) for i in (2, 4, 6)]
    factor = BRIGHTNESS.get(material, 1.07)
    # one factor for all channels: the hue stays
    factor = max(1.0, min(factor, 255 / max(*channels, 1)))
    return color[:2] + "".join("%02x" % min(255, int(c * factor + 0.5)) for c in channels)


@dataclass
class _Cube:
    """A functional block, in cell indices of the whole grid."""

    name: str
    box: tuple
    color: str | None = None  # None: hidden, takes the main colour
    look: int = 1
    up: int = 3


class _Hull:
    """The hull as cells, and where functional blocks may go."""

    def __init__(self, ship: Ship, armor: float):
        lower = np.min([b.lower for b in ship.blocks], 0)
        upper = np.max([b.upper for b in ship.blocks], 0)
        self.length = float(upper[2] - lower[2])
        self.skin = _SKIN * self.length
        self.grid = Grid(ship.blocks, _CELL * self.length)
        self.blocks = ship.blocks
        self.plain = [b.type == 1 and shape_of(b.type) == "Box" for b in ship.blocks]
        self.regions = [self.grid.region(b.lower, b.upper) for b in ship.blocks]
        self.colors = sorted({b.color for b in ship.blocks})

        self.full = np.zeros(self.grid.shape, bool)
        self.occupied = np.zeros(self.grid.shape, bool)
        self.color = np.full(self.grid.shape, -1, np.int16)
        for block, plain, region in zip(self.blocks, self.plain, self.regions):
            self.occupied[region] = True
            if plain:
                self.full[region] = True
                self.color[region] = self.colors.index(block.color)

        # armour is measured from the outside; wedges are part of it. A thin layer of plain
        # boxes stays between a functional block and the empty half of a wedge.
        thick = thickness(self.grid, self.occupied)
        wanted = np.maximum(self.skin, np.minimum(armor * self.length, thick / 3))
        # a few levels of depth are enough
        levels = np.linspace(self.skin, max(wanted.max(initial=self.skin), self.skin), 6)
        level = np.clip(np.searchsorted(levels, wanted + 1e-9) - 1, 0, len(levels) - 1)
        covered = eroded(self.grid, self.full, self.skin)
        self.inner = np.zeros(self.grid.shape, bool)
        for i in np.unique(level[covered]):
            self.inner |= (level == i) & eroded(self.grid, self.occupied, float(levels[i]))
        self.inner &= covered

        self.volumes = self.grid.volumes()
        both = self.inner & self.inner[::-1]
        total = self.volumes[self.inner].sum()
        self.symmetric = bool(total) and self.volumes[both].sum() >= _SYMMETRIC * total
        self.armored = armor > 0
        self._exposed = {}

    def plan(self, boxes: int) -> None:
        """The space for functional blocks. Behind armour it is made of a few large boxes,
        which keeps the armour in large blocks too."""
        usable = self.inner & self.inner[::-1] if self.symmetric else self.inner
        self.core = []
        if self.armored:
            count = self.grid.shape[0]
            half = count // 2 if self.symmetric else 0
            usable = np.zeros(self.grid.shape, bool)
            mask = self.inner & self.inner[::-1] if self.symmetric else self.inner
            for lower, upper in largest_boxes(
                    self.volumes[half:], mask[half:], boxes, (2.5 * self.skin) ** 3):
                low, high = (lower[0] + half, *lower[1:]), (upper[0] + half, *upper[1:])
                found = [(low, high)]
                if self.symmetric:
                    other = (count - high[0], *lower[1:]), (count - low[0], *upper[1:])
                    found = [(other[0], high)] if lower[0] == 0 else [(low, high), other]
                for box in found:
                    usable[_slices(box)] = True
                    self.core.append(box)
        self.inner_usable = usable
        self.interior = float(self.volumes[usable].sum())

    def exposed(self, axis: int, direction: int) -> tuple:
        """(cells that may get a block with a free face in this direction, per column the
        index of the last occupied cell)."""
        if (axis, direction) not in self._exposed:
            usable = eroded(self.grid, self.full, self.skin, (axis, direction))
            if self.symmetric and axis != 0:
                usable &= usable[::-1]
            occupied = np.moveaxis(self.occupied, axis, 2)
            if direction < 0:
                end = occupied.argmax(2)
            else:
                end = occupied.shape[2] - 1 - occupied[:, :, ::-1].argmax(2)
            end = np.where(occupied.any(2), end, -1)
            self._exposed[axis, direction] = usable, end
        return self._exposed[axis, direction]


class _Packing:
    """Places the functional blocks of one attempt."""

    def __init__(self, hull: _Hull):
        self.hull = hull
        self.grid = hull.grid
        self.half = hull.grid.shape[0] // 2 if hull.symmetric else 0
        self.free = hull.inner_usable.copy()
        self.taken = np.zeros(hull.grid.shape, bool)  # by any functional block
        self.cubes: list[_Cube] = []
        self.centres = [(line[:-1] + line[1:]) / 2 for line in hull.grid.lines]
        inside = np.nonzero(hull.inner_usable)
        self.middle, self.extent = np.zeros(3), np.ones(3)
        if len(inside[0]):
            points = [self.centres[a][inside[a]] for a in range(3)]
            self.middle = np.array([(p.min() + p.max()) / 2 for p in points])
            self.middle[0] = 0 if hull.symmetric else self.middle[0]
            self.extent = np.array([max((p.max() - p.min()) / 2, 1e-6) for p in points])

    def volume(self, name: str) -> float:
        return sum(
            float(self.hull.volumes[_slices(c.box)].sum()) for c in self.cubes if c.name == name)

    def _commit(self, name: str, box: tuple, **kind) -> float:
        """Add the box (of the right half if symmetric) and its mirror image."""
        lower, upper = box
        boxes = [box]
        if self.half:
            count = self.grid.shape[0]
            if lower[0] == self.half:  # reaches the plane: one block across it
                boxes = [((count - upper[0], *lower[1:]), upper)]
            else:
                boxes.append(((count - upper[0], *lower[1:]), (count - lower[0], *upper[1:])))
        for n, part in enumerate(boxes):
            self.free[_slices(part)] = False
            self.taken[_slices(part)] = True
            self.cubes.append(_Cube(name, part, **kind))
        return sum(float(self.hull.volumes[_slices(part)].sum()) for part in boxes)

    def place(self, name: str, target: float, where: str, count: int = 1, **kind) -> float:
        """Up to about `target` volume in few large blocks; returns the placed volume."""
        placed, tries = 0.0, 0
        smallest = (1.6 * self.hull.skin) ** 3
        goal = max(target, smallest)
        while placed < 0.92 * goal and tries < count + 40:
            tries += 1
            share = max(goal - placed, smallest)
            if tries < count:
                share = max(goal / count, smallest)
            if self.half:
                share /= 2
            box = self._best(where, share, tries, _LEAST_EDGE.get(name, 0))
            if box is None:
                break
            placed += self._commit(name, box, **kind)
        return placed

    def _best(self, where: str, target: float, turn: int, edge: float) -> tuple | None:
        """The box near the wanted place that comes closest to the target volume."""
        edge = max(edge, 0.8 * self.hull.skin)
        free = self.free[self.half:]
        if not free.any():
            return None
        # across the mirror plane the space goes on
        padded = np.concatenate([free[:1], free]) if self.half else np.pad(free, ((1, 0), (0, 0), (0, 0)))
        depth = ndimage.distance_transform_cdt(np.pad(padded, ((0, 1), (1, 1), (1, 1))), "chessboard")
        depth = depth[1:-1, 1:-1, 1:-1]
        cells = np.argwhere(depth > 0)
        score = self._score(where, cells, turn)
        depth = depth[tuple(cells.T)]
        best = None
        volumes = self.hull.volumes[self.half:]
        # first deep inside, where large boxes fit, then anywhere
        for least in sorted({int(depth.max()), int(np.ceil(depth.max() / 2)), 1}, reverse=True):
            chosen = np.flatnonzero(depth >= least)
            chosen = chosen[np.argsort(score[chosen], kind="stable")]
            seeds = []
            for i in chosen:
                if all(np.abs(cells[i] - cells[j]).max() > 6 for j in seeds):
                    seeds.append(i)
                if len(seeds) == 6:
                    break
            for i in seeds:
                seed = tuple(int(v) for v in cells[i])
                box = grow(_Half(self.grid, self.half), free, seed, target)
                size = [self.grid.lines[a][box[1][a] + (self.half if a == 0 else 0)]
                        - self.grid.lines[a][box[0][a] + (self.half if a == 0 else 0)] for a in range(3)]
                across = size[0] * (2 if self.half and box[0][0] == 0 else 1)
                if min(across, size[1], size[2]) < edge:
                    continue
                volume = float(volumes[_slices(box)].sum())
                if volume >= 0.7 * target:
                    return self._shifted(box)
                if best is None or volume > best[0]:
                    best = volume, box
        return best and self._shifted(best[1])

    def _shifted(self, box) -> tuple:
        lower, upper = box
        return (lower[0] + self.half, *lower[1:]), (upper[0] + self.half, *upper[1:])

    def _score(self, where: str, cells: np.ndarray, turn: int) -> np.ndarray:
        x = self.centres[0][cells[:, 0] + self.half] - self.middle[0]
        y = self.centres[1][cells[:, 1]] - self.middle[1]
        z = self.centres[2][cells[:, 2]] - self.middle[2]
        v, w = y / self.extent[1], z / self.extent[2]
        u = x / self.extent[0]
        if where == "out":  # far from the middle, at the bow and the stern in turn
            end = 1 if turn % 2 else -1
            return -(np.abs(x) + np.maximum(end * z, 0) * 1.5 + 0.5 * np.abs(y))
        if where == "rear":
            return w + 0.3 * np.abs(u)
        if where == "front":
            return -w + 0.3 * np.abs(u)
        return u**2 + v**2 + w**2

    def exposed(self, name: str, target: float, axis: int, direction: int, depth: float,
                **kind) -> float:
        """Blocks with one face on the surface that looks in the direction; that face keeps
        its colour."""
        hull, grid = self.hull, self.grid
        usable, end = hull.exposed(axis, direction)
        others = [a for a in range(3) if a != axis]
        usable = np.moveaxis(usable, axis, 2)
        free = np.moveaxis(~self.taken, axis, 2)
        color = np.moveaxis(hull.color, axis, 2)
        index = np.indices(end.shape)
        at = np.maximum(end, 0)
        face = np.where(end >= 0, usable[index[0], index[1], at] & free[index[0], index[1], at], False)
        paint = color[index[0], index[1], at]
        mirrored = self.half and axis != 0
        if mirrored:
            face &= (paint == paint[::-1]) & (end == end[::-1])
            face[:self.half] = False
        elif self.half:  # sideways: the right side, the left one gets the mirror image
            if direction < 0:
                return 0.0
        widths = [grid.widths[a] for a in others]
        smallest = 1.6 * hull.skin
        placed, spent = 0.0, np.zeros(end.shape, bool)
        while placed < 0.92 * target:
            open_face = face & ~spent
            if not open_face.any():
                break
            best = None
            keys = {(int(end[i, j]), int(paint[i, j])) for i, j in zip(*np.nonzero(open_face))}
            for level, shade in sorted(keys):
                mask = open_face & (end == level) & (paint == shade)
                lower, upper = _rectangle(mask, *widths)
                if lower is None:
                    continue
                size = [float(widths[k][lower[k]:upper[k]].sum()) for k in (0, 1)]
                across = size[0] * (2 if mirrored and lower[0] == self.half else 1)
                if min(across, size[1]) >= smallest and (best is None or size[0] * size[1] > best[0]):
                    best = size[0] * size[1], level, shade, lower, upper
            if best is None:
                break
            area, level, shade, lower, upper = best
            share = max(target - placed, 0) / (2 if self.half else 1)
            # no wider than needed to reach the depth that looks like an engine or a bay
            while True:
                wide = [float(widths[k][lower[k]:upper[k]].sum()) for k in (0, 1)]
                k = int(np.argmax(wide))
                if wide[0] * wide[1] * min(depth, wide[k]) <= 1.5 * share or wide[k] < 2 * smallest:
                    break
                if k == 0 and mirrored:
                    upper = (upper[0] - 1, upper[1])
                else:
                    upper = tuple(u - (a == k) for a, u in enumerate(upper))
            area = float(np.prod([widths[k][lower[k]:upper[k]].sum() for k in (0, 1)]))
            region = (slice(lower[0], upper[0]), slice(lower[1], upper[1]))
            layer, step = level, -direction
            length = 0.0
            wanted = min(depth, max(share / area, smallest))
            while (0 <= layer < usable.shape[2] and length < wanted
                   and usable[region][..., layer].all() and free[region][..., layer].all()):
                length += float(grid.widths[axis][layer])
                layer += step
            spent[region] = True
            if length < smallest:
                continue
            first, last = sorted((level, layer - step))
            low, high = [0] * 3, [0] * 3
            for k, a in enumerate(others):
                low[a], high[a] = lower[k], upper[k]
            low[axis], high[axis] = first, last + 1
            colour = hull.colors[shade] if shade >= 0 else None
            if mirrored or (self.half and axis == 0):
                placed += self._commit_exposed(name, (tuple(low), tuple(high)), axis, colour, kind)
            else:
                placed += self._commit(name, (tuple(low), tuple(high)), color=colour, **kind)
            # the other cube may not be cut again
            free = np.moveaxis(~self.taken, axis, 2)
        return placed

    def _commit_exposed(self, name, box, axis, colour, kind) -> float:
        if axis != 0:
            return self._commit(name, box, color=colour, **kind)
        count = self.grid.shape[0]
        lower, upper = box
        other = (count - upper[0], *lower[1:]), (count - lower[0], *upper[1:])
        if (lower[0] < self.half or self.taken[_slices(other)].any()
                or not self.hull.full[_slices(other)].all()
                # the door of the mirrored bay has to be free up to the edge of the ship too
                or self.hull.occupied[:other[0][0], lower[1]:upper[1], lower[2]:upper[2]].any()):
            return 0.0
        colors = self.hull.color[count - upper[0]:count - lower[0], lower[1]:upper[1], lower[2]:upper[2]]
        if colour is not None and colour != self.hull.colors[max(int(colors[0].max()), 0)]:
            return 0.0
        volume = 0.0
        for part in (box, other):
            self.free[_slices(part)] = False
            self.taken[_slices(part)] = True
            self.cubes.append(_Cube(name, part, color=colour, **kind))
            volume += float(self.hull.volumes[_slices(part)].sum())
        return volume


class _Half:
    """The grid of the right half."""

    def __init__(self, grid: Grid, start: int):
        self.widths = [grid.widths[0][start:], grid.widths[1], grid.widths[2]]


def _slices(box) -> tuple:
    return tuple(slice(a, b) for a, b in zip(*box))


def _rectangle(mask: np.ndarray, first: np.ndarray, second: np.ndarray) -> tuple:
    """(lower, upper) of the rectangle of set cells with the largest area."""
    best, found = 0.0, (None, None)
    edges = np.concatenate([[0], np.cumsum(second)])
    start = np.zeros(mask.shape[1], int)  # first row of the run of set cells in a column
    heights = np.zeros(mask.shape[1])
    for i in range(mask.shape[0]):
        row = mask[i]
        start = np.where(row & (heights > 0), start, i)
        heights = np.where(row, heights + first[i], 0)
        stack = []  # (column, height, first row)
        for j in range(mask.shape[1] + 1):
            height = heights[j] if j < mask.shape[1] else 0.0
            begin = j
            while stack and stack[-1][1] >= height:
                begin, tall, row0 = stack.pop()
                area = tall * (edges[j] - edges[begin])
                if area > best:
                    best, found = area, ((row0, begin), (i + 1, j))
            if height > 0:
                stack.append((begin, height, int(start[j])))
    return found


def _wanted(options: InteriorOptions, notes: list) -> dict[str, float]:
    """Components that go in and their share of the interior, before their amount."""
    spec = CLASSES[options.ship_class]
    preset = spec.defaults(options.material)
    for name in spec.preset:
        if name not in preset and name not in options.select:
            notes.append(f"{LABELS[name]}: in {MATERIALS[options.material]} nicht baubar, weggelassen.")
    chosen = [*ALWAYS, *(n for n in OPTIONAL if options.select.get(n, n in preset))]
    total = sum(spec.shares[n] for n in ALWAYS) + sum(spec.shares[n] for n in preset)
    total += sum(spec.shares[n] for n in chosen if n not in ALWAYS and n not in preset)
    return {n: _FILL * spec.shares[n] / total for n in chosen}


def _material(name: str, wanted: int, notes: list) -> int:
    material = usable_material(load_data()["components"][name]["materials"], wanted)
    if material != wanted:
        note = (f"{LABELS[name]}: in {MATERIALS[wanted]} nicht baubar, "
                f"verwendet wird {MATERIALS[material]}.")
        if note not in notes:
            notes.append(note)
    return material


def _pack(hull: _Hull, options: InteriorOptions, shares: dict, floors: dict) -> _Packing:
    packing = _Packing(hull)
    interior = hull.interior
    amount = lambda name: AMOUNTS[options.amounts.get(name, "normal")]
    targets = {n: s * interior * amount(n) for n, s in shares.items()}
    for name, volume in floors.items():
        targets[name] = max(targets.get(name, 0), volume)
    length = hull.length

    stern = lambda name, target: packing.exposed(
        name, target, 2, -1, 0.12 * length, look=1, up=3)
    placed = stern("Engine", targets["Engine"])
    if placed < 0.9 * targets["Engine"]:
        packing.place("Engine", targets["Engine"] - placed, "rear", 2)
    if "Torpedoes" in targets:
        shaft = 0.3 * targets["Torpedoes"]
        if not packing.exposed("TorpedoLauncher", shaft, 2, 1, 0.15 * length, look=5, up=3):
            packing.place("TorpedoLauncher", shaft, "front")
    if "Hangar" in targets:
        sides = ((2, 1, 1), (2, -1, 1), (0, 1, 5), (0, -1, 5))
        for axis, direction, look in sides:
            if packing.exposed("Hangar", targets["Hangar"], axis, direction, 0.2 * length,
                               look=look, up=3):
                break
        else:
            packing.place("Hangar", targets["Hangar"], "centre")

    # mandatory parts first, then the chosen ones, then the extras
    if "IntegrityGenerator" in targets:
        integrity = ("IntegrityGenerator", targets["IntegrityGenerator"], "centre", 1)
    else:
        integrity = None
    order = [
        integrity,
        ("Generator", targets["Generator"], "centre", 2),
        ("Quarters", targets["Quarters"], "front", 2),
    ]
    if "CargoBay" in targets:
        order.append(("CargoBay", targets["CargoBay"], "centre", 6))
    for axis, (look, up) in enumerate(((1, 3), (3, 5), (5, 1))):
        order.append(("Gyro", targets["Gyro"] / 3, "centre", 1, {"look": look, "up": up}))
    order += [
        ("Thruster", targets["Thruster"], "out", 4),
        ("EnergyContainer", targets["EnergyContainer"], "centre", 2),
        ("InertiaDampener", targets["InertiaDampener"], "centre", 1),
    ]
    for name, where in (("ShieldGenerator", "centre"), ("ComputerCore", "centre"),
                        ("HyperspaceCore", "rear")):
        if name in targets:
            order.append((name, targets[name], where, 1))
    for entry in order:
        if entry:
            name, target, where, count, *kind = entry
            packing.place(name, target, where, count, **(kind[0] if kind else {}))

    for name in EXTRAS:
        if name in options.extras:
            packing.place(name, _extra_size(name, interior) * amount(name), "front",
                          4 if name == "TurretBase" else 1)
    if "Torpedoes" in targets:
        packing.place("TorpedoStorage", 0.7 * targets["Torpedoes"], "centre", 2)
    return packing


def _extra_size(name: str, interior: float) -> float:
    if name in ("Academy", "CloningPod"):
        # about five places or 5 % of the interior, whichever is less
        unit = load_data()["components"][name]["volume_per_unit"]
        return min(5.05 * unit, 0.05 * interior)
    return {"Transporter": 0.01, "Assembly": 0.02, "TurretBase": 0.01}[name] * interior


def _blocks(hull: _Hull, packing: _Packing, options: InteriorOptions, materials: dict,
            armor_material: int) -> list:
    """All blocks of the ship: the hull around the functional boxes, then these."""
    grid = hull.grid
    hidden = hull.full.copy()
    padded = np.pad(hull.full, 1)
    for axis in range(3):
        for shift in (1, -1):
            hidden &= np.roll(padded, shift, axis)[1:-1, 1:-1, 1:-1]

    cubes = [c.box for c in packing.cubes]
    outer = 1 if hull.armored else 0  # kind of the outside: armour or hull
    blocks, pieces = [], []
    for block, plain, region in zip(hull.blocks, hull.plain, hull.regions):
        box = tuple(s.start for s in region), tuple(s.stop for s in region)
        if not plain:
            type_id = ARMOR_OF.get(block.type, block.type) if hull.armored else block.type
            lower, upper = grid.bounds(box)
            blocks.append(replace(
                block, lower=lower, upper=upper, type=type_id,
                material=armor_material if type_id != block.type else options.material))
            continue
        for part in subtract(box, hull.core + cubes):
            colour = -1 if hidden[_slices(part)].all() else hull.colors.index(block.color)
            pieces.append((*part, outer, colour))
    for box in hull.core:
        pieces += [(*part, 0, -1) for part in subtract(box, cubes)]

    main = Counter()
    for block in hull.blocks:
        main[block.color] += float(np.prod(block.size))
    main = main.most_common(1)[0][0]
    for lower, upper, kind, colour in join(pieces):
        blocks.append(Block(
            0, -1, *grid.bounds((lower, upper)), ARMOR_TYPE if kind else 1,
            armor_material if kind else options.material, 1, 3,
            hull.colors[colour] if colour >= 0 else main))
    types = load_data()["components"]
    for cube in packing.cubes:
        blocks.append(Block(
            0, -1, *grid.bounds(cube.box), types[cube.name]["type"], materials[cube.name],
            cube.look, cube.up, cube.color or main))
    return blocks


def _balanced(hull: _Hull, options: InteriorOptions, shares: dict, found: dict,
              armor_material: int) -> tuple:
    """(packing, blocks), repacked until energy and quarters are enough for the ship."""
    spec = CLASSES[options.ship_class]
    data = load_data()["components"]
    floors: dict[str, float] = {}
    best = None
    for attempt in range(_ROUNDS):
        packing = _pack(hull, options, shares, floors)
        blocks = _blocks(hull, packing, options, found, armor_material)
        values = ship_values(Ship(blocks))
        need = values.energy_use * (1 + spec.reserve)
        lacking_power = need - values.energy_yield
        lacking_places = values.crew_needed - values.crew_places
        score = (max(lacking_power, 0) / max(need, 1), max(lacking_places, 0))
        if best is None or score < best[0]:
            best = score, packing, blocks
        if lacking_power <= 0 and lacking_places <= 0:
            break
        if lacking_power > 0:
            k = data["Generator"]["k"][str(found["Generator"])]
            floors["Generator"] = packing.volume("Generator") + 1.2 * lacking_power / k
        if lacking_places > 0:
            floors["Quarters"] = packing.volume("Quarters") + max(
                1.3 * lacking_places * data["Quarters"]["volume_per_unit"], (2 * hull.skin) ** 3)
        # a full ship: the consumers have to give room
        if attempt >= 1:
            for name in ("Thruster", "Gyro", "Engine", "InertiaDampener", "CargoBay"):
                if name in shares and (lacking_power > 0 or name == "CargoBay"):
                    shares[name] *= 0.8 if name != "CargoBay" else 0.93
    return best[1], best[2]


def _brightened(blocks: list, hull_material: int) -> list:
    """Colours for the game: each block for its material, unless that needs too many colours."""
    for material in (None, hull_material):
        result = [
            b if b.type in GLOW_IDS else replace(
                b, color=brighten(b.color, b.material if material is None else material))
            for b in blocks
        ]
        if len({b.color.lower() for b in result}) <= MAX_COLORS:
            break
    return result


def build_interior(ship: Ship, options: InteriorOptions) -> InteriorResult:
    """The hull with armour and functional blocks; switched off it stays as it is."""
    if not options.enabled:
        return InteriorResult(ship, ship_values(ship))
    spec = CLASSES[options.ship_class]
    notes: list[str] = []
    level = options.armor or spec.armor
    armored = ARMOR[level] > 0
    armor_material = options.material
    if armored:
        armor_material = _material("Armor", options.material, notes)
    hull = _Hull(ship, ARMOR[level])
    shares = _wanted(options, notes)

    names = [n for n in shares if n != "Torpedoes"]
    if "Torpedoes" in shares:
        names += ["TorpedoStorage", "TorpedoLauncher"]
    names += [n for n in EXTRAS if n in options.extras]
    found = {n: usable_material(load_data()["components"][n]["materials"], options.material)
             for n in names}

    for boxes in _CORE_BOXES:
        hull.plan(boxes)
        packing, blocks = _balanced(hull, options, dict(shares), found, armor_material)
        if len(blocks) <= MAX_BLOCKS or not hull.armored:
            break
    if len(blocks) > MAX_BLOCKS:
        notes.append("Das Schiff hat zu viele Blöcke für ein Innenleben.")
        return InteriorResult(ship, ship_values(ship), {}, notes)
    if boxes != _CORE_BOXES[0]:
        notes.append("Wegen der Blockzahl ist das Innenleben gröber aufgeteilt.")

    placed = {}
    for cube in packing.cubes:
        placed[cube.name] = packing.volume(cube.name)
    for name in names:
        if name in placed:
            _material(name, options.material, notes)
        else:
            notes.append(f"{LABELS[name]}: kein Platz im Schiff.")

    values = ship_values(Ship(blocks))
    if values.energy_yield < values.energy_use * (1 + spec.reserve):
        notes.append("Die Energie reicht nicht mit der geplanten Reserve.")
    notes.append("Der Energieverbrauch beim Boosten ist unbekannt.")
    if values.crew_places < values.crew_needed:
        notes.append("Nicht genug Quartiere für die nötige Crew.")
    blocks = _brightened(blocks, options.material)
    try:
        result = link(blocks, [(b.lower, b.upper, block_vertices(b)) for b in blocks])
    except BuildError:
        notes.append("Die Blöcke der Hülle hängen nicht sauber zusammen: ohne Innenleben.")
        return InteriorResult(ship, ship_values(ship), {}, notes)
    result.accumulate_health, result.convex = ship.accumulate_health, ship.convex
    return InteriorResult(result, ship_values(result), placed, notes)
