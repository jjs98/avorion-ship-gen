"""Put armour and functional blocks into a finished hull without changing how it looks.

The hull's plain boxes are redistributed: functional boxes are cut out of them, the rest is
merged again into armour (outer layer) and hull. Wedges and glowing blocks keep their place.
With a symmetric hull the interior is planned on the right half and mirrored.
"""

import copy
import functools
import heapq
import itertools
import zlib
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage, spatial
from scipy.spatial import ConvexHull

from avogen.blockshapes import block_vertices, shape_of
from avogen.build import merge
from avogen.build.blocks import (
    GLOW_TYPES, MAX_BLOCKS, MAX_COLORS, TURRET_BASE, BuildError, link, overlap,
)
from avogen.interior import lights
from avogen.interior.balance import centred
from avogen.interior.grid import (
    Grid, decompose, eroded, grow, join, split_zone, subtract, thickness,
)
from avogen.interior.options import (
    ALWAYS, AMOUNTS, ARMOR, CLASSES, EXTRAS, LABELS, MATERIALS, OPTIONAL, ROOM, InteriorOptions,
)
from avogen.interior.surface import _SLIM, Surface
from avogen.interior.values import (
    GLOW_IDS, PLAIN_IDS, PLAIN_OF, Values, load_data, ship_values, usable_material,
)
from avogen.shipfile import Block, Ship

ARMOR_TYPE = 8
# hull shapes and their armour
ARMOR_OF = {100: 104, 101: 105, 102: 106, 103: 107, 108: 110, 109: 111, 112: 113}
# glowing blocks that the hull is made of: at the stern they are where the engines are
LIGHTS = frozenset(GLOW_TYPES.values())
_ARMOR_TYPES = {ARMOR_TYPE, *ARMOR_OF.values()}

BRIGHTNESS = {0: 1.12, 1: 1.12, 2: 1.08}
# as shares of the ship's length: the thinnest outer layer and the widest grid cell
_SKIN, _CELL = 0.0075, 0.0065
# share of the usable volume that has its mirror image, from which the interior is mirrored
_SYMMETRIC = 0.6
# share of the interior that the class fills
_FILL = 0.95
_ROUNDS = 7
# share of the block limit up to which small blocks are dropped instead of dividing coarser
_TRIM = 1.15
# storage loses a fixed margin on every edge: smaller blocks hold next to nothing
_LEAST_EDGE = {"CargoBay": 0.65, "Hangar": 0.8, "TorpedoStorage": 0.4}


@dataclass(frozen=True)
class _Level:
    """How finely the interior is divided; edges in units of the thinnest layer."""

    fill: float | None = None  # smallest gap filled in a second round; None: no second round
    cut: float | None = None  # smallest armour part cut off a block; None: blocks are not cut
    engines: int | None = None  # most faces at the stern
    single: bool = False  # one block per component
    optional: bool = True  # chosen parts and extras


# from fine to coarse, tried until the ship keeps the block limit
_LEVELS = (
    _Level(fill=1.6, cut=3.0),
    _Level(fill=2.5, cut=5.0),
    _Level(fill=4.0, cut=5.0),
    _Level(fill=4.0, cut=100.0),
    _Level(fill=4.0, engines=24),
    _Level(engines=8),
    _Level(engines=2, single=True),
    _Level(engines=1, single=True, optional=False),
)
# the finest one for a ship whose materials offer no shield
_ROBUST = 2
_MANDATORY = ("Engine", "Generator", "Quarters", "Thruster", "Gyro", "EnergyContainer", "InertiaDampener")
# share of its part of the interior that a mandatory component keeps, whatever else is chosen
_KEEP = 0.6
# what it is packed for first; a block may stay a little below its wanted size
_FIRST = _KEEP / 0.9
# share of its wanted size below which the pieces of a chosen part are not worth a block
_CRUMB = 0.04
# a cargo block smaller than this share of the wanted cargo is the last one; flat and disc-shaped
# ships have their room in many small pieces
_HOLD = 0.02
# what the second round may put into gaps; cargo is not worth a small block
_FILLERS = (
    "Engine", "Thruster", "Gyro", "Generator", "EnergyContainer", "Quarters", "InertiaDampener",
    "ShieldGenerator", "ComputerCore", "HyperspaceCore", "TorpedoStorage",
)
# engines aim this much above their share, as they get next to nothing in the gaps
_ENGINES = 1.04
# parts that give large blocks to the engines when gaps gave them more than their share, and
# the most blocks (a mirrored pair is one) that change
_GIVERS = ("Generator", "Quarters", "EnergyContainer", "InertiaDampener", "Thruster")
_SWAPS = 4
# thinnest of these blocks, as multiple of the thinnest layer, and the share of that common
# multiple that the giving part keeps
_SWAP_EDGE = 2.5
_LEFT = 0.8
_LEFT_GENERATOR = 0.95  # expensive, and the energy is planned
# share of the thrust that may be missing after that; else the ship is packed once more
_LACKING = 0.1
_AGAIN = 0.92
# thinnest filler engine, as multiple of the thinnest layer: no slivers
_FILLER_ENGINE = 4.0
# the game draws the flame of an engine about as large as its face, even inside the ship. An
# engine in there is made of tiles whose flames, this many times the longer edge from the centre,
# stay below the surface; at most so many tiles
_FLAME, _TILES = 0.75, 16
# struts over the light have the darkest colour of the hull with at least this share
_FRAME = 0.01
# most blocks, as a share of all, that may be dropped because they hung on the stern there
_CRUMBS = 0.02
# how far the engines at the stern may reach forward, as a share of the ship's length
_REACH = 0.35
# a piece of a cut wedge is dropped up to the first solid share, a box from the second on
_GONE, _FULL = 0.1, 0.75
_INNER_CORNER = 102
# blocks overlap if a ball larger than this fits in both
_TOUCHING = 1e-4
# corners of a box in a sum table: (which of the three take the upper end, sign)
_CORNERS = tuple((np.array(pick, bool), (-1) ** (3 - sum(pick)))
                 for pick in itertools.product((0, 1), repeat=3))
# share of the interior up to which one generator for the integrity field is fine
_FIELD_SHARE = 0.03
_GYRO_AXES = ((1, 3), (3, 5), (5, 1))
# A ship twice as long turns four times slower with the same share of gyros. So a slow one gets
# more of them, up to this multiple, until it turns as fast as its class should, and thinner armour if
# that is not enough. It still has to speed up and brake: with this many m/s² and the
# share of what it had that its class asks for.
_MOST_GYROS, _LIVELY = 6.0, 20.0
_GYRO_ROUNDS = 5


@dataclass
class InteriorResult:
    ship: Ship
    values: Values
    placed: dict[str, float] = field(default_factory=dict)  # volume per component
    notes: list[str] = field(default_factory=list)
    interior: float = 0.0  # volume behind the armour that components can take
    filled: float = 0.0  # share of the interior that is components
    stern: float = 0.0  # share of the ship seen from behind that is engine


def _median(values: np.ndarray, weights: np.ndarray) -> float:
    if not len(values):
        return 0.0
    order = np.argsort(values, kind="stable")
    total = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(total, total[-1] / 2)])


def _brightness(color: str) -> int:
    return sum(int(color[i:i + 2], 16) * w for i, w in ((2, 3), (4, 6), (6, 1)))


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
    drawn: bool = False  # light whose blocks are in `lights` of the packing


class _Hull:
    """The hull as cells, and where functional blocks may go."""

    def __init__(self, ship: Ship, level: str):
        armor = ARMOR[level]
        lower = np.min([b.lower for b in ship.blocks], 0)
        upper = np.max([b.upper for b in ship.blocks], 0)
        self.length = float(upper[2] - lower[2])
        self.grid = Grid(ship.blocks, _CELL * self.length)
        self.blocks = ship.blocks
        self.plain = [b.type == 1 and shape_of(b.type) == "Box" for b in ship.blocks]
        self.regions = [self.grid.region(b.lower, b.upper) for b in ship.blocks]
        self.colors = sorted({b.color for b in ship.blocks})

        self.full = np.zeros(self.grid.shape, bool)
        self.occupied = np.zeros(self.grid.shape, bool)
        self.wedges = np.zeros(self.grid.shape, bool)
        self.lights = np.zeros(self.grid.shape, bool)
        self.color = np.full(self.grid.shape, -1, np.int16)
        for block, plain, region in zip(self.blocks, self.plain, self.regions):
            self.occupied[region] = True
            # there is no shape for what an engine would leave of a box without a corner
            self.wedges[region] = block.type in ARMOR_OF and block.type != _INNER_CORNER
            self.lights[region] = block.type in LIGHTS
            if plain:
                self.full[region] = True
                self.color[region] = self.colors.index(block.color)

        self.volumes = self.grid.volumes()
        self.armored = armor > 0
        self.cut = True  # whether engines at the stern may replace wedges
        thick = thickness(self.grid, self.occupied)
        # a long thin ship has a thinner outer layer than its length alone would give
        self.skin = min(_SKIN * self.length, _median(thick[self.full], self.volumes[self.full]) / 8)
        covered = self._covered(thick, self.skin)
        both = covered & covered[::-1]
        total = self.volumes[covered].sum()
        self.symmetric = bool(total) and self.volumes[both].sum() >= _SYMMETRIC * total
        usable = both if self.symmetric else covered

        # armour is measured from the outside, wedges are part of it. What lies deeper is
        # never armour; a flat ship gets a thinner layer so that room stays inside.
        deep = self.full.copy()
        if self.armored:
            room = ROOM[level] * self.volumes[usable].sum()
            low, high = 0.0, 1.0
            for attempt in range(5):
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
        self.housings = {}  # engine faces found, by what was taken before
        self._surface = None

    def resized(self, ship: Ship) -> "_Hull":
        """The same analysis for the same hull in another size."""
        other = copy.copy(self)
        other.length = _length(ship)
        factor = other.length / self.length
        other.blocks = ship.blocks
        other.housings = {}
        other._surface = None
        other.grid = copy.copy(self.grid)
        other.grid.lines = [line * factor for line in self.grid.lines]
        other.grid.widths = [width * factor for width in self.grid.widths]
        other.volumes = self.volumes * factor ** 3
        other.skin = self.skin * factor
        other.interior = self.interior * factor ** 3
        return other

    def _covered(self, thick: np.ndarray, skin: float) -> np.ndarray:
        """Plain cells with plain cells all around: the outer layer is `skin` thick, in thin
        places a third of the thickness."""
        wanted = np.minimum(skin, thick / 3)
        result = np.zeros(self.grid.shape, bool)
        levels = (skin / 4, skin / 2, skin)
        for i, level in enumerate(levels):
            here = (wanted >= level - 1e-9) if i else np.ones(self.grid.shape, bool)
            if i + 1 < len(levels):
                here &= wanted < levels[i + 1] - 1e-9
            if (here & self.full).any():
                result |= here & eroded(self.grid, self.full, level)
        return result

    def _deep(self, thick: np.ndarray, depth: float) -> np.ndarray:
        """Plain cells deeper below the surface than the armour, at most a third of the local
        thickness."""
        wanted = np.minimum(depth, thick / 3)
        levels = np.linspace(depth / 4, depth, 4)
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

    def back(self) -> tuple:
        """(solid cells without the air beside the slopes, those a block of the stern may take,
        those of them with hull around, the colour) for engines, which may replace wedges."""
        if ("back", self.cut) not in self._exposed:
            body, own, color = self.occupied.copy(), self.full.copy(), self.color.copy()
            slopes = [
                (block, region) for block, region in zip(self.blocks, self.regions)
                if block.type in ARMOR_OF or block.type in LIGHTS]
            for _, region in slopes:
                body[region] = False
            # two of them may share a place, each with its half
            for block, region in slopes:
                solid = _inside(block, [c[r] for c, r in zip(self.centres(), region)])
                body[region] |= solid
                if self.cut and block.type != _INNER_CORNER:
                    own[region] |= solid
                    color[region] = np.where(
                        solid | (color[region] < 0), self.colors.index(block.color), color[region])
            usable = eroded(self.grid, own, 0.5 * self.skin, (2, -1))
            self._exposed["back", self.cut] = body, own, usable, color
        return self._exposed["back", self.cut]

    def cover(self, points: np.ndarray) -> np.ndarray:
        """How far these points inside the ship are from the space around it."""
        if self._surface is None:
            body = np.pad(self.back()[0], 1)
            around = np.argwhere(ndimage.binary_dilation(body) & ~body)
            centres = [np.concatenate([line[:1], (line[1:] + line[:-1]) / 2, line[-1:]])
                       for line in self.grid.lines]
            self._surface = spatial.cKDTree(
                np.stack([c[around[:, a]] for a, c in enumerate(centres)], 1))
        return self._surface.query(points)[0]

    def tiles(self, box: tuple) -> list:
        """The (lower, upper) of the engines that fill a box inside the ship."""
        low, up = (np.array(side, float) for side in self.grid.bounds(box))
        size = up - low
        best = None
        for number in range(1, _TILES + 1):
            edge = max(size[:2]) / number
            split = np.maximum(np.ceil(size[:2] / edge - 1e-6), 1).astype(int)
            if split.prod() > _TILES or edge < 2 * self.skin and best:
                break
            step = np.array([*(size[:2] / split), size[2]])
            tiles = [(low + step * (i, j, 0), low + step * (i + 1, j + 1, 1))
                     for i in range(split[0]) for j in range(split[1])]
            rear = np.array([[*(a + b)[:2] / 2, a[2]] for a, b in tiles])
            spare = float((self.cover(rear) - _FLAME * max(step[:2])).min())
            if best is None or spare > best[0]:
                best = spare, tiles
            if spare >= 0:
                break
        return [(tuple(map(float, a)), tuple(map(float, b))) for a, b in best[1]]

    def turns(self) -> tuple:
        """Per axis the share of the gyros that turns the ship equally fast about each."""
        body = self.volumes * self.full
        spread = []
        for axis in range(3):
            line = body.sum(tuple(a for a in range(3) if a != axis))
            at = self.centres()[axis]
            spread.append(float((line * (at - (line * at).sum() / line.sum()) ** 2).sum()))
        inertia = [sum(spread) - own for own in spread]
        return tuple(i / sum(inertia) for i in inertia)

    def centres(self) -> list:
        return [(line[:-1] + line[1:]) / 2 for line in self.grid.lines]


def _inside(block: Block, axes: list) -> np.ndarray:
    """Which points of the raster given by the coordinates per axis a wedge covers."""
    planes = _planes(block.type, block.look, block.up)
    result = np.ones([len(a) for a in axes], bool)
    x, y, z = np.ix_(*((a - low) / (up - low) for a, low, up in zip(axes, block.lower, block.upper)))
    for a, b, c, d in planes:
        result &= a * x + b * y + c * z + d <= 1e-9
    return result


@functools.cache
def _planes(type_id: int, look: int, up: int) -> np.ndarray:
    """The faces of a wedge in the unit cube; outside of each the plane equation is positive."""
    unit = Block(0, -1, (0, 0, 0), (1, 1, 1), type_id, 0, look, up, "")
    return np.unique(ConvexHull(np.array(block_vertices(unit), float)).equations.round(9), axis=0)


def _length(ship: Ship) -> float:
    return float(max(b.upper[2] for b in ship.blocks) - min(b.lower[2] for b in ship.blocks))


class Analysis:
    """What the builds of one hull in several sizes share."""

    # below this share of its size an analysed hull has faces too close to each other
    _SMALLEST = 0.5
    # share of the block limit from which a level is not tried again
    _CROWDED = 1.1

    def __init__(self):
        self.hulls: list[tuple[str, _Hull]] = []
        self.cut = True  # whether engines may replace wedges
        self.crowded: dict[int, int] = {}  # blocks of the levels that gave far too many

    def hull(self, ship: Ship, armor: str) -> _Hull:
        length = _length(ship)
        for level, hull in self.hulls:
            if level == armor and length >= self._SMALLEST * hull.length:
                return hull.resized(ship)
        self.hulls.append((armor, _Hull(ship, armor)))
        return self.hulls[-1][1]

    def note(self, number: int, blocks: int) -> None:
        if blocks > self._CROWDED * MAX_BLOCKS:
            self.crowded[number] = blocks


class _Packing(Surface):
    """Places the functional blocks of one attempt."""

    cube = _Cube

    def __init__(self, hull: _Hull):
        self.hull = hull
        self.grid = hull.grid
        self.half = hull.grid.shape[0] // 2 if hull.symmetric else 0
        self.free = hull.inner_usable.copy()
        self.taken = np.zeros(hull.grid.shape, bool)  # by any functional block
        self.cubes: list[_Cube] = []
        self.plugs: list[tuple] = []  # (box, colour) of hull behind engines in a deep mouth
        self.lights: list = []  # over the engines of a glowing stern
        self.engines_wanted = self.lacking = 0.0  # volume, and the share of it that is missing
        self.covered = True  # by the integrity field, if there is one
        self.keep: dict[str, float] = {}  # volume per component that trimming leaves
        self.centres = hull.centres()
        self.turns = hull.turns()  # share of the gyros per axis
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
        boxes = self._mirrored(box)
        for part in boxes:
            self.free[_slices(part)] = False
            self.taken[_slices(part)] = True
            self.cubes.append(_Cube(name, part, **kind))
        return sum(float(self.hull.volumes[_slices(part)].sum()) for part in boxes)

    def _mirrored(self, box: tuple) -> list:
        lower, upper = box
        boxes = [box]
        if self.half:
            count = self.grid.shape[0]
            if lower[0] == self.half:  # reaches the plane: one block across it
                boxes = [((count - upper[0], *lower[1:]), upper)]
            else:
                boxes.append(((count - upper[0], *lower[1:]), (count - lower[0], *upper[1:])))
        return boxes

    def shortage(self) -> float:
        """How much of the volume to keep is missing, the largest share of any component."""
        have = Counter()
        for cube in self.cubes:
            have[cube.name] += float(self.hull.volumes[_slices(cube.box)].sum())
        lacking = [1 - have[n] / v for n, v in self.keep.items() if v > 0 and n != "Gyro"]
        if self.keep.get("Gyro"):
            lacking += [1 - v / (self.keep["Gyro"] * share)
                        for v, share in zip(self.gyro_axes(), self.turns)]
        return max([0.0, *lacking])

    def field(self) -> None:
        """Integrity generators whose fields reach every block. The field is a box around the
        generator, each half edge a multiple of the generator's edge: so its shape counts, not
        its volume."""
        reach = load_data()["formulas"]["integrity_field"]["half_extent_per_edge"]
        free = self.free[self.half:]
        lines = [self.grid.lines[0][self.half:], *self.grid.lines[1:]]
        full = np.zeros([n + 1 for n in free.shape], np.int64)
        cells = np.argwhere(free)
        if not len(cells):
            self.covered = False
            return
        cells = cells[::max(len(cells) // 20000, 1)]
        middle = np.stack([(lines[a][cells[:, a]] + lines[a][cells[:, a] + 1]) / 2 for a in range(3)], 1)
        edge = 0.8 * self.hull.skin
        body = self.hull.occupied[self.half:]
        if self.half:  # one side stands for both
            body = body | self.hull.occupied[:self.half][::-1]

        def smallest(low, up):
            """The smallest free box whose field covers the region: (volume, box)."""
            best = None
            # on the mirror plane one generator serves both sides, off it a pair does
            for central in ((True, False) if self.half else (False,)):
                at = middle.copy()
                if central:
                    at[:, 0] = 0
                need = np.maximum(np.maximum(at - low, up - at) / reach, edge)
                if central:
                    need[:, 0] = max(2 * up[0] / (2 * reach), edge)
                lower = np.stack([np.searchsorted(lines[a], at[:, a] - need[:, a] / 2 + 1e-9, "right") - 1
                                  for a in range(3)], 1)
                upper = np.stack([np.searchsorted(lines[a], at[:, a] + need[:, a] / 2 - 1e-9)
                                  for a in range(3)], 1)
                if central:
                    lower[:, 0] = 0
                good = ((lower >= 0) & (upper <= np.array(free.shape))).all(1)
                if not central and self.half:
                    good &= lower[:, 0] > 0
                lower, upper = lower[good], upper[good]
                if not len(lower):
                    continue
                count = sum(sign * full[tuple(np.where(pick, upper, lower).T)]
                            for pick, sign in _CORNERS)
                fits = count == (upper - lower).prod(1)
                if not fits.any():
                    continue
                lower, upper = lower[fits], upper[fits]
                volume = np.prod([lines[a][upper[:, a]] - lines[a][lower[:, a]] for a in range(3)], 0)
                i = int(volume.argmin())
                found = float(volume[i]) * (2 if self.half else 1), (
                    tuple(int(v) for v in lower[i]), tuple(int(v) for v in upper[i]))
                if best is None or found[0] < best[0]:
                    best = found
            return best

        def cover(low, up, depth):
            """Boxes for the region, halved along the ship as long as one does not do."""
            whole = smallest(low, up)
            whole = whole and (*whole, (low, up))
            if depth == 0 or whole and whole[0] <= _FIELD_SHARE * self.hull.interior:
                return [whole] if whole else None
            axis = int(np.argmax(up - low))
            cut = (low[axis] + up[axis]) / 2
            parts = []
            for side in (0, 1):
                a, b = low.copy(), up.copy()
                (b if side == 0 else a)[axis] = cut
                bounds = extent(a, b)
                part = cover(*bounds, depth - 1) if bounds else []
                if part is None:
                    return [whole] if whole else None
                parts += part
            return min([[whole]] * bool(whole) + [parts], key=lambda p: sum(v for v, *_ in p))

        def extent(low, up):
            """The part of the region that the ship takes up."""
            first = [max(int(np.searchsorted(lines[a], low[a] + 1e-9, "right")) - 1, 0) for a in range(3)]
            last = [int(np.searchsorted(lines[a], up[a] - 1e-9)) for a in range(3)]
            part = body[tuple(slice(a, b) for a, b in zip(first, last))]
            if not part.any():
                return None
            result = np.array(low, float), np.array(up, float)
            for a in range(3):
                used = np.flatnonzero(part.any(tuple(k for k in range(3) if k != a)))
                result[0][a] = max(low[a], lines[a][first[a] + used[0]])
                result[1][a] = min(up[a], lines[a][first[a] + used[-1] + 1])
            return result

        whole = extent(np.array([line[0] for line in lines]), np.array([line[-1] for line in lines]))
        if self.half:
            whole[0][0] = 0.0
        regions, depth = [whole], 4
        while regions and depth > 1:
            full[1:, 1:, 1:] = free.cumsum(0).cumsum(1).cumsum(2)
            again = []
            for region in regions:
                boxes = cover(*region, depth)
                if boxes is None:
                    self.covered = False
                for _, box, part in boxes or ():
                    box = self._shifted(box)
                    if self.free[_slices(box)].all():
                        self._commit("IntegrityGenerator", box)
                    else:  # overlaps one of the others: once more in what is left
                        again.append(part)
            regions, depth = again, depth - 1
        self.covered &= not regions

    def gyro_axes(self) -> list[float]:
        """Gyro volume per axis: a gyro turns the ship only about the axis it looks along."""
        return [sum(float(self.hull.volumes[_slices(c.box)].sum()) for c in self.cubes
                    if c.name == "Gyro" and c.look // 2 == a) for a in range(3)]

    def place(self, name: str, target: float, where: str, count: int = 1, crumb: float = 0.0,
              **kind) -> float:
        """Up to about `target` volume in few large blocks; returns the placed volume. Ends
        when only pieces below the share `crumb` of the target are left."""
        placed, tries = 0.0, 0
        smallest = (1.6 * self.hull.skin) ** 3
        goal = max(target, smallest)
        self._depth = None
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
            added = self._commit(name, box, **kind)
            placed += added
            if added < crumb * goal:
                break
        return placed

    def _best(self, where: str, target: float, turn: int, edge: float) -> tuple | None:
        """The box near the wanted place that comes closest to the target volume."""
        edge = max(edge, 0.8 * self.hull.skin)
        free = self.free[self.half:]
        if not free.any():
            return None
        # only the part of the grid that has room is searched
        start, stop = [0] * 3, [0] * 3
        for axis in range(3):
            used = np.flatnonzero(free.any(tuple(a for a in range(3) if a != axis)))
            start[axis] = 0 if axis == 0 and self.half else used[0]
            stop[axis] = used[-1] + 1
        crop = tuple(slice(a, b) for a, b in zip(start, stop))
        if self._depth is None:
            # across the mirror plane the space goes on
            whole = self.free[self.half:]
            padded = (np.concatenate([whole[:1], whole]) if self.half
                      else np.pad(whole, ((1, 0), (0, 0), (0, 0))))
            self._depth = ndimage.distance_transform_cdt(
                np.pad(padded, ((0, 1), (1, 1), (1, 1))), "chessboard")[1:-1, 1:-1, 1:-1]
        free = free[crop]
        depth = np.where(free, self._depth[crop], 0)
        cells = np.argwhere(depth > 0)
        cells = cells[::max(len(cells) // 20000, 1)]
        depth = depth[tuple(cells.T)]
        score = self._score(where, cells + start, turn)
        best = None
        volumes = self.hull.volumes[self.half:][crop]
        widths = [self.grid.widths[0][self.half:], self.grid.widths[1], self.grid.widths[2]]
        cropped = _Widths([w[c] for w, c in zip(widths, crop)])
        lines = [self.grid.lines[0][self.half:], self.grid.lines[1], self.grid.lines[2]]
        # first deep inside, where large boxes fit, then anywhere
        for least in sorted({int(depth.max()), int(np.ceil(depth.max() / 2)), 1}, reverse=True):
            chosen = np.flatnonzero(depth >= least)
            chosen = chosen[np.argsort(score[chosen], kind="stable")]
            seeds = []
            while len(chosen) and len(seeds) < 4:
                seeds.append(chosen[0])
                chosen = chosen[np.abs(cells[chosen] - cells[chosen[0]]).max(1) > 6]
            for i in seeds:
                seed = tuple(int(v) for v in cells[i])
                box = grow(cropped, free, seed, target)
                lower, upper = (tuple(int(v) + o for v, o in zip(side, start)) for side in box)
                size = [lines[a][upper[a]] - lines[a][lower[a]] for a in range(3)]
                across = size[0] * (2 if self.half and lower[0] == 0 else 1)
                if min(across, size[1], size[2]) < edge:
                    continue
                volume = float(volumes[_slices(box)].sum())
                if volume >= 0.7 * target:
                    return self._shifted((lower, upper))
                if best is None or volume > best[0]:
                    best = volume, (lower, upper)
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

    def trim(self, count: int) -> bool:
        """Drop the smallest blocks, a mirrored pair together. Every component and every axis
        of the gyros keeps one, and the mandatory ones the volume in `keep`. Returns whether
        any was dropped."""
        before = len(self.cubes)
        width = self.grid.shape[0]
        groups: dict[tuple, list] = {}
        for cube in self.cubes:
            lower, upper = cube.box
            kind = cube.name, cube.look // 2 if cube.name == "Gyro" else 0
            key = (kind, min(lower[0], width - upper[0]), lower[1:], upper[1:])
            groups.setdefault(key, []).append(cube)
        left = Counter(key[0] for key in groups)
        # blocks that show on the surface go last
        shown = lambda key: groups[key][0].color is not None
        volumes = {key: sum(float(self.hull.volumes[_slices(c.box)].sum()) for c in cubes)
                   for key, cubes in groups.items()}
        # one engine that can be seen stays, even if a hidden one is left
        seen = sum(key[0][0] == "Engine" and shown(key) for key in groups)
        spare = Counter()
        for key, volume in volumes.items():
            spare[key[0]] += volume
        for kind in spare:
            spare[kind] -= self.keep.get(kind[0], 0) * (
                self.turns[kind[1]] if kind[0] == "Gyro" else 1)
        for key in sorted(groups, key=lambda k: (shown(k), volumes[k], k)):
            if count <= 0:
                break
            kind = key[0]
            if (left[kind] > 1 and spare[kind] >= volumes[key] * (1 - 1e-9)
                    and kind[0] not in (
                        "Hangar", "TorpedoLauncher", "IntegrityGenerator", "Glow")
                    and not (kind[0] == "Engine" and shown(key) and seen == 1)):
                seen -= kind[0] == "Engine" and shown(key)
                left[kind] -= 1
                spare[kind] -= volumes[key]
                for cube in groups[key]:
                    self.cubes.remove(cube)
                    self.taken[_slices(cube.box)] = False
                    count -= 1
        return len(self.cubes) < before

    def swap_engines(self, targets: dict, floors: dict) -> None:
        """Gaps are filled by the other parts, on some ships far beyond their share. Then large
        blocks of these become engines, until all have about the same multiple of the share.
        No part gets below its volume in `floors`; that of the engines is what they aim at."""
        if not targets["Engine"]:
            return
        parts = [n for n in _MANDATORY if targets.get(n, 0) > 0]
        have = {n: self.volume(n) for n in parts}
        level = sum(have.values()) / max(sum(targets[n] for n in parts), 1e-9)
        wanted = floors.get("Engine") or level * targets["Engine"]
        self.engines_wanted = wanted
        width = self.grid.shape[0]
        thin = _SWAP_EDGE * self.hull.skin
        groups: dict[tuple, list] = {}
        for cube in self.cubes:
            lower, upper = cube.box
            low, up = self.grid.bounds(cube.box)
            edges = [b - a for a, b in zip(low, up)]
            if (cube.name in _GIVERS and cube.color is None and min(edges) >= thin
                    and max(edges) <= _SLIM * min(edges)):
                key = min(lower[0], width - upper[0]), lower[1:], upper[1:]
                groups.setdefault((cube.name, *key), []).append(cube)
        size = {key: sum(float(self.hull.volumes[_slices(c.box)].sum()) for c in cubes)
                for key, cubes in groups.items()}
        for _ in range(_SWAPS):
            missing = wanted - have["Engine"]
            if missing < 0.03 * wanted:
                break
            fitting = [key for key in groups
                       if 0.2 * missing <= size[key] <= 1.1 * missing
                       and have[key[0]] - size[key] >= max(floors.get(key[0], 0), level * (
                           _LEFT_GENERATOR if key[0] == "Generator" else _LEFT)
                           * targets[key[0]])]
            if not fitting:
                break
            key = max(fitting, key=lambda k: (size[k], k))
            have[key[0]] -= size[key]
            have["Engine"] += size[key]
            for cube in groups.pop(key):
                cube.name = "Engine"
        self.lacking = max(1 - have["Engine"] / max(wanted, 1e-9), 0.0)

    def fill(self, targets: dict, least: float) -> None:
        """Smaller blocks into the gaps, each for the component that is shortest of its share."""
        names = [n for n in _FILLERS if targets.get(n, 0) > 0]
        have = {n: self.volume(n) for n in names}
        axes = self.gyro_axes()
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
            # engines only while thrust is missing, and no small ones
            if min(size) < _FILLER_ENGINE * self.hull.skin or have.get("Engine", 0) >= targets.get(
                    "Engine", 0):
                eligible = [n for n in eligible if n != "Engine"]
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
                axis = int(np.argmin([v / share for v, share in zip(axes, self.turns)]))
                kind = dict(zip(("look", "up"), _GYRO_AXES[axis]))
            added = self._commit(
                name, ((lower[0] + start, *lower[1:]), (upper[0] + start, *upper[1:])), **kind)
            have[name] += added
            if name == "Gyro":
                axes[axis] += added

class _Widths:
    """The cell widths of a part of the grid."""

    def __init__(self, widths: list):
        self.widths = widths


def _slices(box) -> tuple:
    return tuple(slice(a, b) for a, b in zip(*box))


def _wanted(options: InteriorOptions, notes: list) -> dict[str, float]:
    """Components that go in and their share of the interior, before their amount."""
    spec = CLASSES[options.ship_class]
    preset = spec.defaults(*options.materials)
    for name in spec.preset:
        if name not in preset and name not in options.select:
            notes.append(f"{LABELS[name]}: cannot be built in "
                         f"{' or '.join(MATERIALS[m] for m in options.materials)}, left out.")
    chosen = [*ALWAYS, *(n for n in OPTIONAL if options.select.get(n, n in preset))]
    total = sum(spec.shares[n] for n in ALWAYS) + sum(spec.shares[n] for n in preset)
    total += sum(spec.shares[n] for n in chosen if n not in ALWAYS and n not in preset)
    return {n: _FILL * spec.shares[n] / total for n in chosen}


def _material(name: str, options: InteriorOptions, notes: list) -> int:
    wanted = options.highest if name == "TurretBase" else options.material
    material = usable_material(
        load_data()["components"][name]["materials"], wanted, options.others)
    if material not in options.materials:
        if material < wanted:
            note = (f"{LABELS[name]}: cannot be built in {MATERIALS[wanted]}, "
                    f"{MATERIALS[material]} is used instead.")
        else:
            note = (f"{LABELS[name]}: can only be built from {MATERIALS[material]} on. "
                    f"{MATERIALS[material]}, which has to be unlocked first, is used.")
        if note not in notes:
            notes.append(note)
    return material


def _pack(hull: _Hull, options: InteriorOptions, shares: dict, floors: dict, found: dict,
          level: _Level, modest: bool = False) -> _Packing:
    """One attempt. `modest`: chosen parts and extras stay below the share that the mandatory
    parts keep."""
    packing = _Packing(hull)
    interior = hull.interior
    amount = lambda name: AMOUNTS[options.amounts.get(name, "normal")]
    if not level.optional:
        shares = {n: s for n, s in shares.items() if n in _MANDATORY}
    sizes = {n: s * interior for n, s in shares.items()}
    if level.optional:
        sizes |= {n: _extra_size(n, interior) for n in EXTRAS if n in options.extras}
    targets = {n: v * amount(n) for n, v in sizes.items()}
    # what every mandatory part gets before anything else takes room
    first = {n: min(targets[n], _FIRST * sizes[n]) for n in _MANDATORY}
    # amounts are relative: more of everything than fits would leave crumbs for the last ones
    scale = min(1.0, _FILL * interior / max(sum(targets.values()), 1e-9))
    targets = {n: max(v * scale, first.get(n, 0)) for n, v in targets.items()}
    share = targets["Engine"]
    targets["Engine"] *= _ENGINES
    if modest:
        # a block may get larger than wanted
        targets |= {n: min(v, _KEEP / 1.3 * sizes[n]) for n, v in targets.items() if n not in first}
    packing.keep = {n: v * _KEEP / _FIRST for n, v in first.items()}
    for name, volume in floors.items():
        targets[name] = max(targets[name], volume)
        if name == "Engine":  # wished for, not needed
            continue
        first[name] = max(first[name], volume)
        packing.keep[name] = max(packing.keep[name], volume * _KEEP / _FIRST)
    length = hull.length
    edge = 1.0 * hull.skin

    # the faces for doors first: engines and turret bases would take them
    if "Hangar" in targets:
        size = min(targets["Hangar"], 0.3 * interior)
        for axis, direction, look in ((2, 1, 1), (0, 1, 5), (2, -1, 1), (0, -1, 5)):
            if packing.bay("Hangar", size, axis, direction, 0.2 * length,
                           max(edge, _LEAST_EDGE["Hangar"]), look=look, up=3):
                break
    if "Torpedoes" in targets:
        # torpedoes leave a launcher to the side that lies to the right of its look
        for axis, direction, look, up in ((0, 1, 5, 3), (0, -1, 4, 3), (1, 1, 1, 5), (1, -1, 0, 5)):
            if packing.bay("TorpedoLauncher", min(0.3 * targets["Torpedoes"], 0.1 * interior),
                           axis, direction, 0.15 * length, edge, look=look, up=up):
                break

    placed = packing.engines(targets["Engine"], _REACH * length, level.engines)
    if "TurretBase" in targets:
        packing.turrets(max(0.04 * length, 2 * hull.skin), max(1, round(2 * amount("TurretBase"))))
    if "IntegrityGenerator" in targets:
        packing.field()
    count = lambda n: 1 if level.single else n
    # thrust that the stern has no room for: a few large engines inside, no slivers
    if placed < 0.97 * targets["Engine"]:
        packing.place("Engine", targets["Engine"] - placed, "rear", count(2), crumb=0.1)

    # the walls of a cargo bay take room from it, so one large block holds more than several
    # small ones: it gets its place before the others divide the interior
    if "CargoBay" in targets:
        packing.place("CargoBay", targets["CargoBay"], "centre", crumb=_HOLD)
    order = [("Generator", first["Generator"], "centre", 2),
             ("Quarters", first["Quarters"], "front", 2)]
    order += [("Gyro", first["Gyro"] * packing.turns[look // 2], "centre", 1, {"look": look, "up": up})
              for look, up in _GYRO_AXES]
    order += [("Thruster", first["Thruster"], "out", 4),
              ("EnergyContainer", first["EnergyContainer"], "centre", 2),
              ("InertiaDampener", first["InertiaDampener"], "centre", 1)]
    for name, where, pieces in (
            ("ShieldGenerator", "centre", 1), ("ComputerCore", "centre", 1),
            ("HyperspaceCore", "rear", 1)):
        if name in targets:
            order.append((name, targets[name], where, pieces, {"crumb": _CRUMB}))
    order += [(name, targets[name], "front", 1, {"crumb": _CRUMB})
              for name in EXTRAS if name in targets and name != "TurretBase"]
    if "Torpedoes" in targets:
        order.append(("TorpedoStorage", 0.7 * targets["Torpedoes"], "centre", 2, {"crumb": _CRUMB}))
    for name, target, where, pieces, *kind in order:
        packing.place(name, target, where, count(pieces), **(kind[0] if kind else {}))
    # then the mandatory parts up to their full share
    for name, where, pieces in (
            ("Generator", "centre", 2), ("Quarters", "front", 2),
            ("Thruster", "out", 4), ("EnergyContainer", "centre", 2)):
        missing = targets[name] - packing.volume(name)
        if missing > 0.3 * targets[name] and not level.single:
            packing.place(name, missing, where, pieces)

    fillers = dict(targets)
    if "Torpedoes" in targets:
        fillers["TorpedoStorage"] = 0.7 * targets["Torpedoes"]
    least = None if level.fill is None else (level.fill * hull.skin) ** 3
    if least is not None:
        packing.fill(fillers, least)
    # too small to hold anything, or no way out: better without, the room goes to the others
    hollow = {}
    if "Torpedoes" in targets:
        if not packing.volume("TorpedoLauncher"):
            hollow["Torpedoes"] = "no free side for the launcher"
        elif packing.capacity("TorpedoStorage", found["TorpedoStorage"]) < 1:
            hollow["Torpedoes"] = "no room for a useful size"
    if "Hangar" in targets:
        if not packing.volume("Hangar"):
            hollow["Hangar"] = "no room for a gate with a clear view"
        elif packing.capacity("Hangar", found["Hangar"]) < 1:
            hollow["Hangar"] = "no room for a useful size"
    if hollow:
        gone = [n for key in hollow for n in
                (("TorpedoStorage", "TorpedoLauncher") if key == "Torpedoes" else (key,))]
        packing.remove(tuple(gone))
        if least is not None:
            packing.fill({n: v for n, v in fillers.items() if n not in gone}, least)
    packing.swap_engines({**targets, "Engine": share}, floors)
    packing.hollow = hollow
    return packing


def _extra_size(name: str, interior: float) -> float:
    if name in ("Academy", "CloningPod"):
        # about five places or 5 % of the interior, whichever is less
        unit = load_data()["components"][name]["volume_per_unit"]
        return min(5.05 * unit, 0.05 * interior)
    return {"Transporter": 0.01, "Assembly": 0.02, "TurretBase": 0.01}[name] * interior


def _blocks(hull: _Hull, packing: _Packing, options: InteriorOptions, materials: dict,
            armor_material: int, least: float | None) -> list:
    """All blocks of the ship: the hull around the functional boxes, then these."""
    grid = hull.grid
    hidden = hull.full.copy()
    padded = np.pad(hull.full, 1)
    for axis in range(3):
        for shift in (1, -1):
            hidden &= np.roll(padded, shift, axis)[1:-1, 1:-1, 1:-1]

    plugs = [box for box, _ in packing.plugs]
    cubes = [c.box for c in packing.cubes] + plugs
    blocks, pieces = [], []
    lows, ups = (np.array([c[side] for c in cubes]).reshape(-1, 3) for side in (0, 1))
    # wedges give way to the engines at the stern, and nothing of them stays behind these
    shown = [c.box for c in packing.cubes
             if c.name == "Glow" or c.name == "Engine" and c.color is not None]
    # light in the colour of the engines, also what is left of the glowing hull there
    own = {light.color for light in packing.lights if light.color}
    tints = {color: lights.tint(materials["Engine"], color) for color in (None, *own)}
    sterns = [grid.bounds(box) for box in shown]
    mouths = [((*box[0][:2], 0), box[1]) for box in shown + plugs]
    for block, plain, region in zip(hull.blocks, hull.plain, hull.regions):
        box = tuple(s.start for s in region), tuple(s.stop for s in region)
        if not plain:
            if block.type in LIGHTS and block.color in own and _beside(block, sterns):
                block = replace(block, color=tints[block.color])
            for part, kind in _rest(hull, block, box, mouths):
                type_id = ARMOR_OF.get(kind, ARMOR_TYPE) if hull.armored and (
                    kind in ARMOR_OF or kind != block.type) else kind
                lower, upper = grid.bounds(part)
                blocks.append(replace(
                    block, lower=lower, upper=upper, type=type_id,
                    material=armor_material if type_id != kind
                    else options.highest if type_id == TURRET_BASE else options.material))
            continue
        near = np.flatnonzero(((ups > box[0]) & (lows < box[1])).all(1))
        for part in subtract(box, [cubes[i] for i in near]):
            zones = [(part, False)]
            if hull.armored:
                # without cutting, armour is only what lies in the outer layer entirely
                zones = (split_zone(hull.volumes, hull.armour, part, least) if least is not None
                         else [(part, bool(hull.armour[_slices(part)].all()))])
            for piece, armoured in zones:
                colour = -1 if hidden[_slices(piece)].all() else hull.colors.index(block.color)
                pieces.append((*piece, int(armoured), colour))

    main = Counter()
    for block in hull.blocks:
        main[block.color] += float(np.prod(block.size))
    total = sum(main.values())
    frame = min((c for c, v in main.items() if v >= _FRAME * total), key=_brightness)
    main = main.most_common(1)[0][0]
    for light in lights.styled(packing.lights, zlib.crc32(b"%d" % len(hull.blocks))):
        blocks += lights.build(
            replace(light, color=tints[light.color]), frame, options.material)
    for lower, upper, kind, colour in join(pieces):
        blocks.append(Block(
            0, -1, *grid.bounds((lower, upper)), ARMOR_TYPE if kind else 1,
            armor_material if kind else options.material, 1, 3,
            hull.colors[colour] if colour >= 0 else main))
    for box, colour in packing.plugs:
        blocks.append(Block(0, -1, *grid.bounds(box), 1, options.material, 1, 3, colour or main))
    types = load_data()["components"]
    for cube in packing.cubes:
        if cube.name == "Glow":
            if cube.drawn:
                continue
            type_id, material = GLOW_TYPES["Box"], options.material
        else:
            type_id, material = types[cube.name]["type"], materials[cube.name]
        color = cube.color
        if cube.name in ("Engine", "Glow"):
            color = tints.get(color, color) if color or cube.name == "Glow" else None
        hidden_engine = cube.name == "Engine" and cube.color is None
        for bounds in hull.tiles(cube.box) if hidden_engine else [grid.bounds(cube.box)]:
            blocks.append(Block(
                0, -1, *bounds, type_id, material, cube.look, cube.up, color or main))
    return blocks


def _beside(block: Block, boxes: list) -> bool:
    """Whether the block is so close to one of the boxes that it is part of the same light."""
    return any(
        all(block.upper[k] > low[k] - reach and block.lower[k] < up[k] + reach for k in range(3))
        for low, up in boxes
        for reach in [0.5 * min(up[0] - low[0], up[1] - low[1])])


def _rest(hull: _Hull, block: Block, box: tuple, mouths: list) -> list:
    """(box, type) of what engines leave of a wedge or glowing block."""
    near = [m for m in mouths if all(m[1][a] > box[0][a] and m[0][a] < box[1][a] for a in range(3))]
    if not near or block.type not in ARMOR_OF and block.type not in LIGHTS:
        return [(box, block.type)]
    result = []
    others = [b for b in hull.blocks
              if (b.type, b.look, b.up) != (block.type, block.look, block.up)
              and b.lower == block.lower and b.upper == block.upper]
    for part in subtract(box, near):
        cells = [c[s] for c, s in zip(hull.centres(), _slices(part))]
        solid = float(_inside(block, cells).mean())
        # another wedge that fills the rest of the place, and may become the full box
        if any(_inside(other, cells).mean() >= max(_FULL, solid) for other in others):
            continue
        # smaller wedge or full box, whichever is closer to what was there
        if solid > _GONE:
            kind = block.type if solid < _FULL else 1
            # a cut wedge has another slope, which must not reach into what lies on the old one
            lower, upper = hull.grid.bounds(part)
            changed = replace(block, lower=lower, upper=upper, type=kind)
            if part == box or not any(
                    overlap(block_vertices(changed), block_vertices(other), _TOUCHING) for other in hull.blocks
                    if other is not block and all(
                        other.lower[a] < upper[a] and other.upper[a] > lower[a] for a in range(3))):
                result.append((part, kind))
    return result


def _balanced(hull: _Hull, options: InteriorOptions, shares: dict, found: dict,
              armor_material: int, level: _Level) -> tuple:
    """(packing, blocks), repacked until energy and quarters are enough for the ship, or
    until it turns out that there are too many blocks."""
    spec = CLASSES[options.ship_class]
    data = load_data()["components"]
    floors: dict[str, float] = {}
    best, modest = None, False
    least = None if level.cut is None else (level.cut * hull.skin) ** 3
    for attempt in range(_ROUNDS):
        packing = _pack(hull, options, shares, floors, found, level, modest)
        if packing.lacking > _LACKING and "Engine" not in floors and not level.single:
            # large engines take room from the others, whose multiple falls
            floors["Engine"] = _AGAIN * packing.engines_wanted
            packing = _pack(hull, options, shares, floors, found, level, modest)
        blocks = _blocks(hull, packing, options, found, armor_material, least)
        # a little over the limit: without the smallest blocks it fits
        for _ in range(16):
            if not MAX_BLOCKS < len(blocks) <= _TRIM * MAX_BLOCKS:
                break
            # in steps: the hull around a dropped block needs fewer pieces too
            if not packing.trim(-(-(len(blocks) - MAX_BLOCKS) // 3)):
                if level.optional:
                    break
                # nothing else is left to give way: smaller mandatory parts are better than
                # none, but the thrust stays
                packing.keep = {
                    n: v if n == "Engine" else 0.8 * v for n, v in packing.keep.items()}
                continue
            blocks = _blocks(hull, packing, options, found, armor_material, least)
        values = ship_values(Ship(blocks))
        need = values.energy_use * (1 + spec.reserve)
        lacking_power = need - values.energy_yield
        lacking_places = values.crew_needed - values.crew_places
        score = (max(len(blocks) - MAX_BLOCKS, 0), max(lacking_power, 0) / max(need, 1),
                 max(lacking_places, 0), packing.shortage())
        if best is None or score < best[0]:
            best = score, packing, blocks
        if len(blocks) > MAX_BLOCKS:
            break
        if lacking_power <= 0 and lacking_places <= 0:
            if modest or not level.optional or packing.shortage() < 0.001:
                break
            modest = True
            continue
        if lacking_power > 0:
            k = data["Generator"]["k"][str(found["Generator"])]
            # a little more: a further round takes room from the consumers
            floors["Generator"] = packing.volume("Generator") + (
                1.2 * lacking_power + 0.01 * need) / k
        if lacking_places > 0:
            floors["Quarters"] = packing.volume("Quarters") + max(
                1.3 * lacking_places * data["Quarters"]["volume_per_unit"], (2 * hull.skin) ** 3)
        # a full ship: the consumers have to give room
        if attempt >= 2:
            for name in ("Thruster", "Gyro", "Engine", "InertiaDampener", "CargoBay"):
                if name in shares and (lacking_power > 0 or name == "CargoBay"):
                    shares[name] *= 0.8 if name != "CargoBay" else 0.93
    return best[1], best[2]


def _fewer_colors(blocks: list) -> list:
    """The light of the engines may be one colour too many: then the hull colour that is missed
    least becomes its closest neighbour."""
    area = Counter()
    for b in blocks:
        area[b.color] += float(np.prod(sorted(b.size)[1:]))
    fixed = {b.color for b in blocks if b.type in GLOW_IDS}
    rgb = {c: np.array([int(c[i:i + 2], 16) for i in (2, 4, 6)], float) for c in area}
    renamed = {}
    while len(area) > MAX_COLORS:
        hull = [c for c in area if c not in fixed]
        if len(hull) < 2:
            break
        _, gone, kept = min((area[a] * float(((rgb[a] - rgb[b]) ** 2).sum()), a, b)
                            for a in hull for b in hull if a != b)
        area[kept] += area.pop(gone)
        renamed = {c: kept if k == gone else k for c, k in renamed.items()} | {gone: kept}
    return [replace(b, color=renamed[b.color]) if b.color in renamed else b for b in blocks]


def _without_windows(blocks: list) -> list:
    """The blocks with the hull that has neither windows nor computing power."""
    return [replace(b, type=PLAIN_OF[b.type]) if b.type in PLAIN_OF else b for b in blocks]


def _bare(ship: Ship, notes=()) -> InteriorResult:
    """The hull alone."""
    ship = replace(ship, blocks=_without_windows(ship.blocks))
    return InteriorResult(ship, ship_values(ship), {}, [*notes])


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
    result = _fewer_colors(result)
    # with the same second colour the game shows no camouflage pattern on armour
    return [
        replace(b, secondary_color="ff" + b.color[2:]) if b.type in _ARMOR_TYPES else b
        for b in result
    ]


def _coarser(number: int, blocks: int) -> int:
    """The level to try after one that gave too many blocks."""
    return number + (2 if blocks > 1.25 * MAX_BLOCKS and number + 2 < len(_LEVELS) else 1)


_THIN_ARMOR = "The armor is thinner than usual for the class so that the ship turns faster."
_NO_ARMOR = "No armor, so that the ship turns faster. Set `armor` to have some anyway."


def build_interior(ship: Ship, options: InteriorOptions,
                   analysis: Analysis | None = None) -> InteriorResult:
    """The hull with armour and functional blocks; switched off it stays as it is. A ship that
    turns slowly gets more gyros than its class has, unless the user wants fewer
    or more engines.

    `analysis` is kept between builds of the same hull in other sizes, which saves time.
    """
    analysis = analysis or Analysis()
    best = _build(ship, options, analysis)
    if (not options.enabled or not best.placed.get("Gyro")
            or options.amounts.get("Gyro") == "less" or options.amounts.get("Engine") == "more"):
        return best
    spec = CLASSES[options.ship_class]
    nimble = 2 * np.pi / spec.turn
    first = _liveliness(best.values)
    lively = max(spec.lively * first, min(_LIVELY, first))
    known, gyros = {*best.notes, _THIN_ARMOR, _NO_ARMOR}, 1.0
    thinner = spec.thinner if options.armor is None else None
    own, wanted = options.armor, 0.0
    for _ in range(_GYRO_ROUNDS):
        rate = _turning(best.values)
        if rate >= nimble:
            break
        wanted = wanted or min(1.1 * gyros * nimble / rate, _MOST_GYROS)
        if wanted <= 1.05 * gyros:
            if not thinner:
                break
            options, thinner = replace(options, armor=thinner), None
        found = _build(ship, options, analysis, wanted)
        if options.armor != own:
            found.notes.append(_NO_ARMOR if options.armor == "none" else _THIN_ARMOR)
        if (_liveliness(found.values) >= lively and _turning(found.values) > rate
                and not set(found.notes) - known):
            best, gyros, wanted = found, wanted, 0.0
        elif thinner:  # with less weight and more room it may work
            options, thinner, wanted = replace(options, armor=thinner), None, 0.85 * wanted
        elif wanted > 1.5 * gyros:  # too much for the engines: about halfway
            wanted = float(np.sqrt(wanted * gyros))
        else:
            break
    return best


def _liveliness(values: Values) -> float:
    return min(values.acceleration, values.brake)


def _turning(values: Values) -> float:
    return min(values.yaw, values.pitch)


def _build(ship: Ship, options: InteriorOptions, analysis: Analysis,
           gyros: float = 1.0) -> InteriorResult:
    """gyros: multiple of their share in the class."""
    if not ship.blocks:
        raise ValueError("The ship has no blocks, so it cannot have an interior.")
    if not options.enabled:
        return _bare(ship)
    spec = CLASSES[options.ship_class]
    notes: list[str] = []
    level = options.armor or spec.armor
    armor_material = options.material
    if ARMOR[level] > 0:
        armor_material = _material("Armor", options, notes)
    hull = analysis.hull(ship, level)
    hull.cut = analysis.cut
    shares = _wanted(options, notes)
    before = sum(shares.values())
    shares["Gyro"] *= gyros
    shares = {n: s * before / sum(shares.values()) for n, s in shares.items()}

    names = [n for n in shares if n != "Torpedoes"]
    if "Torpedoes" in shares:
        names += ["TorpedoStorage", "TorpedoLauncher"]
    names += [n for n in EXTRAS if n in options.extras]
    found = {n: _material(n, options, []) for n in names}

    # a hull near the limit leaves no room for fine division
    spare = MAX_BLOCKS - len(ship.blocks)
    number = 5 if spare < 700 else 4 if spare < 1100 else 1 if spare < 1300 else 0
    # without a shield blocks get hit: fewer, larger ones last longer
    robust = not options.offers("ShieldGenerator") and number < _ROBUST
    number = _ROBUST if robust else number
    while number in analysis.crowded and number < len(_LEVELS) - 1:
        number = _coarser(number, analysis.crowded[number])
    while True:
        level = _LEVELS[number]
        packing, blocks = _balanced(hull, options, dict(shares), found, armor_material, level)
        if len(blocks) <= MAX_BLOCKS or number == len(_LEVELS) - 1:
            break
        analysis.note(number, len(blocks))
        number = _coarser(number, len(blocks))
    if len(blocks) > MAX_BLOCKS:
        notes.append(
            f"The hull already has {len(ship.blocks)} blocks, which leaves no room for an "
            f"interior (at most {MAX_BLOCKS}). Use coarser steps for round parts or "
            "leave out details.")
        return _bare(ship, notes)
    if number > (_ROBUST if robust else 0):
        notes.append("The interior is divided more coarsely because of the number of blocks.")
    if not level.optional and (options.extras or any(n not in _MANDATORY for n in shares)):
        notes.append("Only the mandatory parts are built in because of the number of blocks.")

    placed = {}
    for cube in packing.cubes:
        if cube.name != "Glow":
            placed[cube.name] = packing.volume(cube.name)
    for name, reason in packing.hollow.items():
        notes.append(f"{LABELS[name]}: {reason}, left out.")
    for name in names:
        if name in packing.hollow or name.startswith("Torpedo") and "Torpedoes" in packing.hollow:
            continue
        if name in placed:
            _material(name, options, notes)
        elif level.optional or name in _MANDATORY:
            notes.append(f"{LABELS[name]}: no room in the ship.")
        elif name != "TorpedoLauncher":  # goes with its storage
            label = LABELS["Torpedoes" if name == "TorpedoStorage" else name]
            notes.append(f"{label}: left out because of the number of blocks.")
    if placed.get("IntegrityGenerator") and not packing.covered:
        notes.append("The integrity field does not cover the whole ship.")
    stern = _stern(hull, packing)
    if placed.get("Engine") and not stern:
        notes.append("No engine can be seen from behind: the stern has no flat face for one.")

    blocks = centred(blocks, {1: ARMOR_TYPE, **ARMOR_OF} if options.armor != "none" else {})
    blocks = _without_windows(blocks)
    values = ship_values(Ship(blocks))
    if values.energy_yield < values.energy_use * (1 + spec.reserve):
        notes.append("There is not enough energy for the planned reserve.")
    if values.crew_places < values.crew_needed:
        notes.append("Not enough quarters for the crew the ship needs.")
    blocks = _brightened(blocks, options.material)
    shapes = [(b.lower, b.upper, block_vertices(b)) for b in blocks]
    if packing.lights:
        # crumbs of the hull that only touched the stern where the light now lies deeper
        held = {k for k, _ in merge.spanning_tree(shapes)}
        loose = [b for k, b in enumerate(blocks) if k not in held]
        shining = [hull.grid.bounds(c.box) for c in packing.cubes if c.name == "Glow"]
        if loose and len(loose) <= _CRUMBS * len(blocks) and all(
                (b.type in PLAIN_IDS or b.type in _ARMOR_TYPES or b.type in GLOW_IDS) and _beside(b, shining) for b in loose):
            blocks, shapes = ([v for k, v in enumerate(items) if k in held]
                              for items in (blocks, shapes))
    try:
        result = link(blocks, shapes)
    except BuildError:
        if analysis.cut:  # a cut wedge may have held something
            analysis.cut = False
            return _build(ship, options, analysis, gyros)
        notes.append("The blocks of the hull are not properly connected: no interior.")
        return _bare(ship, notes)
    result.accumulate_health, result.convex = ship.accumulate_health, ship.convex
    inside = float(hull.volumes[packing.taken & hull.inner_usable].sum())
    return InteriorResult(
        result, ship_values(result), placed, notes, hull.interior,
        inside / hull.interior if hull.interior else 0.0, stern)


def _stern(hull: _Hull, packing: _Packing) -> float:
    """Share of the ship seen from behind that is engine."""
    engines = np.zeros(hull.grid.shape, bool)
    for cube in packing.cubes:
        if cube.name in ("Engine", "Glow"):
            engines[_slices(cube.box)] = True
    body = hull.back()[0]
    occupied = body.any(2)
    # an engine may stick out a little behind the hull
    seen = occupied & engines.any(2) & (engines.argmax(2) <= body.argmax(2))
    area = np.outer(hull.grid.widths[0], hull.grid.widths[1])
    total = area[occupied].sum()
    return float(area[seen].sum() / total) if total else 0.0
