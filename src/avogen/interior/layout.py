"""Put armour and functional blocks into a finished hull without changing how it looks.

The hull's plain boxes are redistributed: functional boxes are cut out of them, the rest is
merged again into armour (outer layer) and hull. Wedges and glowing blocks keep their place.
With a symmetric hull the interior is planned on the right half and mirrored.
"""

import heapq
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage

from avogen.blockshapes import block_vertices, shape_of
from avogen.build.hull import MAX_BLOCKS, MAX_COLORS, BuildError, link
from avogen.interior.grid import (
    Grid, decompose, eroded, grow, join, split_zone, subtract, thickness,
)
from avogen.interior.options import (
    ALWAYS, AMOUNTS, ARMOR, CLASSES, EXTRAS, LABELS, MATERIALS, OPTIONAL, ROOM, InteriorOptions,
)
from avogen.interior.values import (
    Values, load_data, ship_values, usable_material,
)
from avogen.shipfile import Block, Ship

ARMOR_TYPE = 8
# hull shapes and their armour
ARMOR_OF = {100: 104, 101: 105, 102: 106, 103: 107, 108: 110, 109: 111, 112: 113}
GLOW_IDS = range(150, 158)
BRIGHTNESS = {0: 1.12, 1: 1.12, 2: 1.08}
# as shares of the ship's length: the thinnest outer layer and the widest grid cell
_SKIN, _CELL = 0.0075, 0.0065
# share of the usable volume that has its mirror image, from which the interior is mirrored
_SYMMETRIC = 0.6
# share of the interior that the class fills
_FILL = 0.95
_ROUNDS = 7
# storage loses a fixed margin on every edge: smaller blocks hold next to nothing
_LEAST_EDGE = {"CargoBay": 0.65, "Hangar": 0.8, "TorpedoStorage": 0.4}
# if the ship has too many blocks: (smallest gap filled, smallest armour part cut off),
# as edges of a cube in units of the thinnest layer
_COARSENESS = ((1.6, 3.0), (2.5, 5.0), (4.0, 100.0))
# what the second round may put into gaps
_FILLERS = (
    "Engine", "Thruster", "Gyro", "Generator", "EnergyContainer", "Quarters", "InertiaDampener",
    "CargoBay", "ShieldGenerator", "ComputerCore", "HyperspaceCore", "TorpedoStorage",
)
_GYRO_AXES = ((1, 3), (3, 5), (5, 1))


@dataclass
class InteriorResult:
    ship: Ship
    values: Values
    placed: dict[str, float] = field(default_factory=dict)  # volume per component
    notes: list[str] = field(default_factory=list)
    interior: float = 0.0  # volume behind the armour that components can take
    filled: float = 0.0  # share of the interior that is components
    stern: float = 0.0  # share of the ship seen from behind that is engine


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

    def __init__(self, ship: Ship, level: str):
        armor = ARMOR[level]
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

        self.volumes = self.grid.volumes()
        self.armored = armor > 0
        covered = eroded(self.grid, self.full, self.skin)
        both = covered & covered[::-1]
        total = self.volumes[covered].sum()
        self.symmetric = bool(total) and self.volumes[both].sum() >= _SYMMETRIC * total
        usable = both if self.symmetric else covered

        # armour is measured from the outside, wedges are part of it. What lies deeper is
        # never armour; a flat ship gets a thinner layer so that room stays inside.
        deep = self.full.copy()
        if self.armored:
            thick = thickness(self.grid, self.occupied)
            room = ROOM[level] * self.volumes[usable].sum()
            low, high = 0.0, 1.0
            for attempt in range(7):
                factor = 1.0 if not attempt else (low + high) / 2
                found = self._deep(thick, factor * armor * self.length)
                if self.volumes[found & usable].sum() >= room:
                    deep, low = found, factor
                    if not attempt:
                        break
                else:
                    high = factor
            if low == 0.0:
                deep = self._deep(thick, high * armor * self.length)
        self.armour = self.full & ~deep
        self.inner_usable = usable & deep
        self.interior = float(self.volumes[self.inner_usable].sum())
        self._exposed = {}

    def _deep(self, thick: np.ndarray, depth: float) -> np.ndarray:
        """Plain cells deeper below the surface than the armour, at most a third of the local
        thickness."""
        wanted = np.minimum(depth, thick / 3)
        levels = np.linspace(depth / 6, depth, 6)
        level = np.clip(np.searchsorted(levels, wanted + 1e-9) - 1, 0, len(levels) - 1)
        deep = np.zeros(self.grid.shape, bool)
        for i in np.unique(level[self.full]):
            deep |= (level == i) & eroded(self.grid, self.occupied, float(levels[i]))
        return deep & self.full

    def exposed(self, axis: int, direction: int, rim: float = 1.0) -> tuple:
        """(cells that may get a block with a free face in this direction, per column the
        index of the last occupied cell)."""
        if (axis, direction, rim) not in self._exposed:
            usable = eroded(self.grid, self.full, rim * self.skin, (axis, direction))
            if self.symmetric and axis != 0:
                usable &= usable[::-1]
            occupied = np.moveaxis(self.occupied, axis, 2)
            if direction < 0:
                end = occupied.argmax(2)
            else:
                end = occupied.shape[2] - 1 - occupied[:, :, ::-1].argmax(2)
            end = np.where(occupied.any(2), end, -1)
            self._exposed[axis, direction, rim] = usable, end
        return self._exposed[axis, direction, rim]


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
            while len(chosen) and len(seeds) < 6:
                seeds.append(chosen[0])
                chosen = chosen[np.abs(cells[chosen] - cells[chosen[0]]).max(1) > 6]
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

    def _faces(self, axis: int, direction: int, rim: float) -> tuple:
        """Per column whether its outermost cell can get a block, its index and its colour;
        None where only the left side would be served, which the mirror image does."""
        hull = self.hull
        usable, end = hull.exposed(axis, direction, rim)
        usable = np.moveaxis(usable, axis, 2)
        free = np.moveaxis(~self.taken, axis, 2)
        color = np.moveaxis(hull.color, axis, 2)
        index = np.indices(end.shape)
        at = np.maximum(end, 0)
        face = np.where(end >= 0, usable[index[0], index[1], at] & free[index[0], index[1], at], False)
        paint = color[index[0], index[1], at]
        mirrored = bool(self.half) and axis != 0
        if mirrored:
            face &= (paint == paint[::-1]) & (end == end[::-1])
            face[:self.half] = False
        elif self.half and direction < 0:
            return None
        return face, end, paint, usable, mirrored

    def _patches(self, face, end, paint, mirrored: bool, axis: int, smallest: float):
        """Rectangles of one plane and one colour: (area, level, colour, lower, upper), the
        largest of each plane and colour first."""
        widths = [self.grid.widths[a] for a in range(3) if a != axis]
        keys = {(int(end[i, j]), int(paint[i, j])) for i, j in zip(*np.nonzero(face))}
        for level, shade in sorted(keys):
            mask = face & (end == level) & (paint == shade)
            while mask.any():
                lower, upper = _rectangle(mask, *widths)
                if lower is None:
                    break
                size = [float(widths[k][lower[k]:upper[k]].sum()) for k in (0, 1)]
                across = size[0] * (2 if mirrored and lower[0] == self.half else 1)
                mask = mask.copy()
                mask[lower[0]:upper[0], lower[1]:upper[1]] = False
                if min(across, size[1]) >= smallest:
                    yield size[0] * size[1], level, shade, lower, upper

    def _extrude(self, name, axis, direction, usable, patch, wanted: float, shortest: float,
                 kind: dict) -> float:
        """A block behind the patch, about `wanted` deep; returns its volume."""
        _, level, shade, lower, upper = patch
        others = [a for a in range(3) if a != axis]
        free = np.moveaxis(~self.taken, axis, 2)
        region = (slice(lower[0], upper[0]), slice(lower[1], upper[1]))
        layer, length = level, 0.0
        while (0 <= layer < usable.shape[2] and length < wanted
               and usable[region][..., layer].all() and free[region][..., layer].all()):
            length += float(self.grid.widths[axis][layer])
            layer -= direction
        if length < shortest:
            return 0.0
        first, last = sorted((level, layer + direction))
        low, high = [0] * 3, [0] * 3
        for k, a in enumerate(others):
            low[a], high[a] = lower[k], upper[k]
        low[axis], high[axis] = first, last + 1
        colour = self.hull.colors[shade] if shade >= 0 else None
        if self.half:
            return self._commit_exposed(name, (tuple(low), tuple(high)), axis, colour, kind)
        return self._commit(name, (tuple(low), tuple(high)), color=colour, **kind)

    def exposed(self, name: str, target: float, axis: int, direction: int, depth: float,
                **kind) -> float:
        """One bay with a face on the surface that looks in the direction; that face keeps its
        colour."""
        found = self._faces(axis, direction, 1.0)
        if found is None:
            return 0.0
        face, end, paint, usable, mirrored = found
        smallest = 1.6 * self.hull.skin
        patches = list(self._patches(face, end, paint, mirrored, axis, smallest))
        for patch in sorted(patches, reverse=True):
            wanted = min(depth, max(target / (2 if self.half else 1) / patch[0], smallest))
            placed = self._extrude(name, axis, direction, usable, patch, wanted, smallest, kind)
            if placed:
                return placed
        return 0.0

    def engines(self, target: float, depth: float) -> float:
        """Engines on every plane and colour of the stern, side by side: as large a face as
        the hull allows, as deep as the volume reaches."""
        face, end, paint, usable, mirrored = self._faces(2, -1, 0.5)
        smallest = 0.6 * self.hull.skin
        patches = sorted(self._patches(face, end, paint, mirrored, 2, smallest), reverse=True)
        total = sum(p[0] for p in patches) * (2 if self.half else 1)
        if not total:
            return 0.0
        wanted = min(depth, max(target / total, smallest))
        return sum(
            self._extrude("Engine", 2, -1, usable, patch, wanted, smallest, {})
            for patch in patches)

    def turrets(self, edge: float, pairs: int) -> float:
        """Small bases flush with the surface, on top and below, left and right."""
        placed = 0.0
        widths = [self.grid.widths[0], self.grid.widths[2]]
        thin = 0.6 * self.hull.skin
        for direction in (1, -1):
            face, end, paint, usable, mirrored = self._faces(1, direction, 0.5)
            face = face.copy()
            if self.half:  # pairs: not on the middle line
                face[:self.half + 1] = False
            done = 0
            for patch in sorted(self._patches(face, end, paint, mirrored, 1, 0.5 * edge), reverse=True):
                _, level, shade, lower, upper = patch
                # a square of about the wanted edge in the middle of the patch
                low, up = list(lower), list(upper)
                for k in (0, 1):
                    while (up[k] - low[k] > 1
                           and widths[k][low[k]:up[k]].sum() - widths[k][up[k] - 1] >= edge):
                        up[k] -= 1
                        if up[k] - low[k] > 1 and widths[k][low[k]:up[k]].sum() - widths[k][low[k]] >= edge:
                            low[k] += 1
                area = float(widths[0][low[0]:up[0]].sum() * widths[1][low[1]:up[1]].sum())
                small = area, level, shade, tuple(low), tuple(up)
                volume = self._extrude("TurretBase", 1, direction, usable, small, thin, 0.0, {})
                placed += volume
                done += bool(volume)
                if done == pairs:
                    break
        return placed

    def capacity(self, name: str, material: int) -> float:
        entry = load_data()["components"][name]
        m = str(material)
        total = 0.0
        for cube in self.cubes:
            if cube.name == name:
                lower, upper = self.grid.bounds(cube.box)
                edges = [b - a for a, b in zip(lower, upper)]
                value = entry["k"][m] * np.prod([max(e - entry["t"][m], 0) for e in edges])
                total += float(value)
        return total

    def remove(self, names: tuple) -> None:
        for cube in [c for c in self.cubes if c.name in names]:
            region = _slices(cube.box)
            self.taken[region] = False
            self.free[region] = self.hull.inner_usable[region]
            self.cubes.remove(cube)

    def fill(self, targets: dict, least: float) -> None:
        """Smaller blocks into the gaps, each for the component that is shortest of its share."""
        names = [n for n in _FILLERS if targets.get(n, 0) > 0]
        have = {n: self.volume(n) for n in names}
        axes = [sum(float(self.hull.volumes[_slices(c.box)].sum()) for c in self.cubes
                    if c.name == "Gyro" and c.look // 2 == a) for a in range(3)]
        start, half = self.half, self.half
        volumes = self.hull.volumes[start:]
        grid = self.grid
        thin = 0.6 * self.hull.skin

        def entry(box):
            return -float(volumes[_slices(box)].sum()), box

        queue = [entry(b) for b in decompose(volumes, self.free[start:])]
        heapq.heapify(queue)
        while queue:
            volume, (lower, upper) = heapq.heappop(queue)
            volume = -volume
            size = [float(grid.lines[a][upper[a] + (start if a == 0 else 0)]
                          - grid.lines[a][lower[a] + (start if a == 0 else 0)]) for a in range(3)]
            if half and lower[0] == 0:
                size[0] *= 2
            if min(size) < thin or volume < least:
                continue
            eligible = [n for n in names if min(size) >= _LEAST_EDGE.get(n, 0)]
            if not eligible:
                continue
            name = min(eligible, key=lambda n: (have[n] / targets[n], -targets[n]))
            # a large gap is shared: cut off what is missing
            need = max(targets[name] - have[name], 0.25 * targets[name]) / (2 if half else 1)
            axis = int(np.argmax(size))
            if have[name] < targets[name] and volume > 1.5 * need and upper[axis] - lower[axis] > 1:
                widths = grid.widths[axis][(start if axis == 0 else 0):]
                reach = np.cumsum(widths[lower[axis]:upper[axis]])
                cut = lower[axis] + 1 + int(np.searchsorted(reach, reach[-1] * need / volume))
                if cut < upper[axis]:
                    first = lower, (*upper[:axis], cut, *upper[axis + 1:])
                    second = (*lower[:axis], cut, *lower[axis + 1:]), upper
                    if first[1][axis] - first[0][axis] and reach[cut - lower[axis] - 1] >= max(
                            thin, _LEAST_EDGE.get(name, 0)):
                        lower, upper = first
                        heapq.heappush(queue, entry(second))
            kind = {}
            if name == "Gyro":
                axis = int(np.argmin(axes))
                kind = dict(zip(("look", "up"), _GYRO_AXES[axis]))
            added = self._commit(
                name, ((lower[0] + start, *lower[1:]), (upper[0] + start, *upper[1:])), **kind)
            have[name] += added
            if name == "Gyro":
                axes[axis] += added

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
        if material < wanted:
            note = (f"{LABELS[name]}: in {MATERIALS[wanted]} nicht baubar, "
                    f"verwendet wird {MATERIALS[material]}.")
        else:
            note = (f"{LABELS[name]}: erst ab {MATERIALS[material]} baubar. Verwendet wird "
                    f"{MATERIALS[material]}, das muss erst freigeschaltet sein.")
        if note not in notes:
            notes.append(note)
    return material


def _pack(hull: _Hull, options: InteriorOptions, shares: dict, floors: dict, found: dict,
          least: float) -> _Packing:
    packing = _Packing(hull)
    interior = hull.interior
    amount = lambda name: AMOUNTS[options.amounts.get(name, "normal")]
    targets = {n: s * interior * amount(n) for n, s in shares.items()}
    for name, volume in floors.items():
        targets[name] = max(targets.get(name, 0), volume)
    length = hull.length

    placed = packing.engines(targets["Engine"], 0.12 * length)
    if "TurretBase" in options.extras:
        packing.turrets(max(0.04 * length, 2 * hull.skin), max(1, round(2 * amount("TurretBase"))))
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
        if name in options.extras and name != "TurretBase":
            packing.place(name, _extra_size(name, interior) * amount(name), "front",
                          4 if name == "TurretBase" else 1)
    if "Torpedoes" in targets:
        packing.place("TorpedoStorage", 0.7 * targets["Torpedoes"], "centre", 2)

    fillers = dict(targets)
    if "Torpedoes" in targets:
        fillers["TorpedoStorage"] = 0.7 * targets["Torpedoes"]
    packing.fill(fillers, least)
    # too small to hold anything: better without, and the room goes to the others
    hollow = []
    if "Torpedoes" in targets and packing.capacity("TorpedoStorage", found["TorpedoStorage"]) < 1:
        hollow += ["TorpedoStorage", "TorpedoLauncher"]
    if "Hangar" in targets and packing.capacity("Hangar", found["Hangar"]) < 1:
        hollow += ["Hangar"]
    if hollow:
        packing.remove(tuple(hollow))
        packing.fill({n: v for n, v in fillers.items() if n not in hollow}, least)
    packing.hollow = hollow
    return packing


def _extra_size(name: str, interior: float) -> float:
    if name in ("Academy", "CloningPod"):
        # about five places or 5 % of the interior, whichever is less
        unit = load_data()["components"][name]["volume_per_unit"]
        return min(5.05 * unit, 0.05 * interior)
    return {"Transporter": 0.01, "Assembly": 0.02, "TurretBase": 0.01}[name] * interior


def _blocks(hull: _Hull, packing: _Packing, options: InteriorOptions, materials: dict,
            armor_material: int, least: float) -> list:
    """All blocks of the ship: the hull around the functional boxes, then these."""
    grid = hull.grid
    hidden = hull.full.copy()
    padded = np.pad(hull.full, 1)
    for axis in range(3):
        for shift in (1, -1):
            hidden &= np.roll(padded, shift, axis)[1:-1, 1:-1, 1:-1]

    cubes = [c.box for c in packing.cubes]
    blocks, pieces = [], []
    lows, ups = (np.array([c[side] for c in cubes]).reshape(-1, 3) for side in (0, 1))
    for block, plain, region in zip(hull.blocks, hull.plain, hull.regions):
        box = tuple(s.start for s in region), tuple(s.stop for s in region)
        if not plain:
            type_id = ARMOR_OF.get(block.type, block.type) if hull.armored else block.type
            lower, upper = grid.bounds(box)
            blocks.append(replace(
                block, lower=lower, upper=upper, type=type_id,
                material=armor_material if type_id != block.type else options.material))
            continue
        near = np.flatnonzero(((ups > box[0]) & (lows < box[1])).all(1))
        for part in subtract(box, [cubes[i] for i in near]):
            zones = [(part, False)]
            if hull.armored:
                zones = split_zone(hull.volumes, hull.armour, part, least)
            for piece, armoured in zones:
                colour = -1 if hidden[_slices(piece)].all() else hull.colors.index(block.color)
                pieces.append((*piece, int(armoured), colour))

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
              armor_material: int, coarseness: tuple) -> tuple:
    """(packing, blocks), repacked until energy and quarters are enough for the ship."""
    spec = CLASSES[options.ship_class]
    data = load_data()["components"]
    floors: dict[str, float] = {}
    best = None
    for attempt in range(_ROUNDS):
        fill, cut = ((edge * hull.skin) ** 3 for edge in coarseness)
        packing = _pack(hull, options, shares, floors, found, fill)
        blocks = _blocks(hull, packing, options, found, armor_material, cut)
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
    armor_material = options.material
    if ARMOR[level] > 0:
        armor_material = _material("Armor", options.material, notes)
    hull = _Hull(ship, level)
    shares = _wanted(options, notes)

    names = [n for n in shares if n != "Torpedoes"]
    if "Torpedoes" in shares:
        names += ["TorpedoStorage", "TorpedoLauncher"]
    names += [n for n in EXTRAS if n in options.extras]
    found = {n: usable_material(load_data()["components"][n]["materials"], options.material)
             for n in names}

    for coarse in _COARSENESS:
        packing, blocks = _balanced(hull, options, dict(shares), found, armor_material, coarse)
        if len(blocks) <= MAX_BLOCKS:
            break
    if len(blocks) > MAX_BLOCKS:
        notes.append("Das Schiff hat zu viele Blöcke für ein Innenleben.")
        return InteriorResult(ship, ship_values(ship), {}, notes)
    if coarse != _COARSENESS[0]:
        notes.append("Wegen der Blockzahl ist das Innenleben gröber aufgeteilt.")

    placed = {}
    for cube in packing.cubes:
        placed[cube.name] = packing.volume(cube.name)
    for name in ("TorpedoStorage", "Hangar"):
        if name in packing.hollow:
            label = "Torpedos" if name == "TorpedoStorage" else "Hangar"
            notes.append(f"{label}: kein Platz für eine nutzbare Größe, weggelassen.")
    for name in names:
        if name in packing.hollow:
            continue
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
    inside = float(hull.volumes[packing.taken & hull.inner_usable].sum())
    return InteriorResult(
        result, ship_values(result), placed, notes, hull.interior,
        inside / hull.interior if hull.interior else 0.0, _stern(hull, packing))


def _stern(hull: _Hull, packing: _Packing) -> float:
    """Share of the ship seen from behind that is engine."""
    engines = np.zeros(hull.grid.shape, bool)
    for cube in packing.cubes:
        if cube.name == "Engine":
            engines[_slices(cube.box)] = True
    occupied = hull.occupied.any(2)
    first = hull.occupied.argmax(2)
    seen = np.take_along_axis(engines, first[..., None], 2)[..., 0] & occupied
    area = np.outer(hull.grid.widths[0], hull.grid.widths[1])
    total = area[occupied].sum()
    return float(area[seen].sum() / total) if total else 0.0
