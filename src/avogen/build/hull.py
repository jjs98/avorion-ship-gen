"""Build a hull from a mesh: fitted block grid, one shape per cell, large blocks, block tree."""

import math
from dataclasses import dataclass, replace
from collections.abc import Sequence
from typing import Literal

import numpy as np
from PIL import Image
from scipy import ndimage, sparse
from scipy.optimize import linprog
from scipy.sparse import csgraph
from scipy.spatial import ConvexHull

from avogen.blockshapes import block_vertices
from avogen.build import colors as coloring
from avogen.build import grid, merge, occupancy, solver
from avogen.build.camera import Camera
from avogen.shipfile import Block, Ship

MAX_BLOCKS = 4000
MAX_COLORS = coloring.MAX_COLORS  # of a ship
# paints of the plates and cells; colour fields may add tones
_PAINTS = 5
# share of the mirrored volume from which a mesh counts as symmetric
SYMMETRY_THRESHOLD = 0.8
# and from which on if orient.align found its mirror plane
MIRROR_THRESHOLD = 0.7
# parts below this share of the volume are dropped
CRUMB_SHARE = 0.002
DEFAULT_COLOR = "ffb8a89c"
# cost of surface relative to volume error, in raster steps at 512 steps
_SURFACE_WEIGHT = 3.0
# largest cut spacing that gives about 800 blocks for a ship, in raster steps at 512 steps;
# the smallest spacing is a third of the largest
_SMAX, _REFERENCE_DETAIL = 12, 800
_RUNS = 8
# share of a cell that must belong to a one-sided part, so that it is solved with the part
_PART_CELL = 0.15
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
# tries to meet the block count of a coloured ship
_COLOR_TRIES = 4
# above this, memory and time get out of hand
MAX_RESOLUTION = 768
# finer grids are not tried: time and memory grow with the number of cells
_MAX_CELLS = 1_500_000


@dataclass
class HullOptions:
    detail: int = 800  # wanted number of blocks
    # never more blocks than this, so that others have room: the least useful colour fields go
    # first, then detail; None: only the limit of a ship
    max_blocks: int | None = None
    symmetry: Literal["auto", "on", "off"] = "auto"
    length: float = 30.0  # length of the ship along z
    resolution: int = 512  # raster steps along the longest side
    glow: bool = True  # bright, saturated colours become glowing blocks
    # "plates": large flat faces (plates.py); "cells": one shape per grid cell
    style: Literal["plates", "cells"] = "plates"
    # plate axis: vertical = y, sideways = x, lengthwise = z
    layers: Literal["auto", "vertical", "sideways", "lengthwise"] = "auto"
    # x of the mirror plane in mesh coordinates as orient.align found it; unseen sides then
    # take the colours of the mirrored place
    mirror: float | None = None
    # colour fields on the plates: none, some or many (see decals.py)
    paint: Literal["off", "normal", "fine"] = "normal"


    @property
    def block_limit(self) -> int:
        return MAX_BLOCKS if self.max_blocks is None else min(self.max_blocks, MAX_BLOCKS)


@dataclass
class Cells:
    labels: np.ndarray  # index in templates per cell, -1 empty
    cuts: list[np.ndarray]  # cut positions per axis in ship coordinates
    templates: list[solver.Template]
    symmetric: bool
    iou: float
    # ship = (mesh - centre) * scale
    centre: np.ndarray
    scale: float
    mirrored: bool = False  # the shape has a known mirror plane at x = 0
    parts: int = 0  # one-sided parts of a symmetric ship
    one_sided: np.ndarray | None = None  # bool per cell: belongs to such a part


@dataclass
class BuildResult:
    ship: Ship
    iou: float
    symmetric: bool
    notes: list[str]
    camera: Camera | None
    analysis: "coloring.ImageColors | None" = None  # can be passed to the next build
    shape: int = 1  # number of the image whose 3D shape was built
    shapes: tuple[int, ...] = (1,)  # numbers of the images that have a shape
    best: int = 1  # the shape that fits all images best
    images: int = 1  # of the job
    parts: int = 0  # one-sided parts of a symmetric ship
    limited: bool = False  # max_blocks took colour fields or detail away


class BuildError(RuntimeError):
    """No ship can be built from this mesh."""


def symmetric_from(options: HullOptions) -> float:
    """The share of the mirrored volume from which the mesh counts as symmetric."""
    return SYMMETRY_THRESHOLD if options.mirror is None else MIRROR_THRESHOLD


def build_cells(mesh, options: HullOptions) -> Cells:
    """Fit a block grid to the mesh with about options.detail blocks after merging."""
    return _Fitter(mesh, options).fit(options.detail)


class _Fitter:
    """Raster of one mesh and the grids already solved, for several block counts."""

    def __init__(self, mesh, options: HullOptions):
        if not 16 <= options.resolution <= MAX_RESOLUTION:
            raise ValueError(f"resolution muss zwischen 16 und {MAX_RESOLUTION} liegen")
        triangles = _triangles(mesh)
        raster = occupancy.rasterise(
            triangles, options.resolution, options.symmetry, symmetric_from(options), options.mirror)
        if not raster.inside.any():
            raise BuildError("Die Form hat kein Volumen (leer, flach oder zu dünn).")

        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        norm = np.linalg.norm(cross, axis=1)
        normals = cross / np.where(norm > 0, norm, 1)[:, None]
        centres = triangles.mean(1)
        self.weights = [
            grid.face_weights(normals, norm / 2, centres, raster, a) for a in range(3)]
        self.raster = self.full = raster
        if raster.parts:
            low, high = raster.sides
            part = np.concatenate([low[::-1], high]).view(np.int8)
            self.part, self.full = part, replace(raster, inside=raster.inside + 2 * part)
        self.scale = options.resolution / 512
        points = triangles.reshape(-1, 3)
        # the middle of the raster: that of the bounds, in x the mirror plane
        self.centre = raster.origin + np.array(raster.inside.shape) * raster.step / 2
        self.mirrored = raster.mirrored
        self.ship_scale = options.length / float(np.ptp(points[:, 2]))
        # cells are about two thirds of the largest spacing wide
        box = ndimage.find_objects((self.full.inside > 0).view(np.int8))[0]
        volume = math.prod(side.stop - side.start for side in box)
        self.finest = max(3, math.ceil(1.5 * (volume / _MAX_CELLS) ** (1 / 3)))
        self.solved: dict[int, tuple] = {}

    def _attempt(self, smax: int):
        if smax not in self.solved:
            raster = self.raster
            smin = max(2, math.ceil(smax / 3))
            cuts = grid.snapped_grid(self.weights, self.full, smin, smax)
            samples = solver.cell_samples(raster.inside, cuts)
            labels = solver.solve(samples, cuts, _SURFACE_WEIGHT * self.scale, raster.symmetric)
            labels = _connect(labels, cuts, raster.symmetric)
            one_sided = None
            if raster.parts:
                labels, samples, one_sided = self._add_parts(labels, samples, cuts)
            count = len(_merged_all(labels, np.zeros_like(labels), raster.symmetric, one_sided))
            self.solved[smax] = count, labels, cuts, samples, one_sided
        return self.solved[smax]

    def _add_parts(self, labels: np.ndarray, samples: np.ndarray, cuts: list):
        """(labels, samples, cells of the parts) with the one-sided parts put back."""
        full = solver.cell_samples(self.full.inside, cuts)
        solved = solver.solve(full, cuts, _SURFACE_WEIGHT * self.scale, False)
        share = solver.cell_samples(self.part, cuts).mean(-1)
        changed = (share > _PART_CELL) & (solved != labels)
        labels = _connect(np.where(changed, solved, labels), cuts, False)
        # cells of bars that join a part count as part of it
        changed |= (share > 0) | (labels != labels[::-1]) & (labels > 0) & (
            labels != solver.tables().mirror[labels[::-1]])
        return labels, np.where(changed[..., None], full, samples), changed

    def fit(self, detail: int) -> Cells:
        # a target at the limit itself would often end above it
        detail = min(max(detail, 1), round(MAX_BLOCKS * 0.95))
        first = max(
            self.finest, round(_SMAX * self.scale * math.sqrt(_REFERENCE_DETAIL / detail)))
        _, labels, cuts, samples, one_sided = _search(self._attempt, first, self.finest, detail)
        unit = self.raster.step * self.ship_scale
        middle = [n / 2 for n in self.raster.inside.shape]
        return Cells(
            labels=labels - 1,
            cuts=[(c - m) * unit for c, m in zip(cuts, middle)],
            templates=solver.tables().templates,
            symmetric=self.raster.symmetric,
            iou=solver.overlap(samples, cuts, labels),
            centre=self.centre,
            scale=self.ship_scale,
            mirrored=self.mirrored,
            parts=_count_parts(labels, one_sided),
            one_sided=one_sided,
        )


def _triangles(mesh) -> np.ndarray:
    triangles = np.asarray(getattr(mesh, "triangles", np.empty((0, 3, 3))), float)
    if len(triangles) == 0:
        raise BuildError("Die Form ist leer.")
    if not np.isfinite(triangles).all():
        raise BuildError("Die Form enthält ungültige Koordinaten.")
    # measured along the principal axes, so that a tilted sheet counts as flat
    points = triangles.reshape(-1, 3)
    centred = points - points.mean(0)
    axes = np.linalg.eigh(centred.T @ centred)[1]
    extent = np.ptp(centred @ axes, axis=0)
    if not (extent.min() > 1e-5 * extent.max() and np.ptp(points, axis=0).min() > 0):
        raise BuildError("Die Form ist flach und hat kein Volumen.")
    return triangles


def _search(attempt, first: int, finest: int, detail: int):
    """Change the largest cut spacing until the number of blocks is close to detail."""
    spacing = first
    exponent = 1.7  # block count ~ spacing ** -exponent
    runs = []  # usable results
    tried: dict[int, int] = {}  # spacing -> block count
    while True:
        run = attempt(spacing)
        count = run[0]
        if 0 < count <= MAX_BLOCKS:
            runs.append(run)
        useless = False
        if tried:
            last, last_count = next(reversed(tried.items()))
            if count and last_count and count != last_count:
                slope = -math.log(count / last_count) / math.log(spacing / last)
                exponent = min(max(slope, 0.5), 3.0)
            # finer cuts did not add blocks: the shape is too simple for this many
            useless = spacing < last and count < min(detail, last_count * 1.1)
        tried[spacing] = count
        if runs and (abs(count / detail - 1) <= 0.1 or useless or len(tried) >= _RUNS):
            break
        if len(tried) >= 2 * _RUNS:
            break

        # the spacing lies between the coarsest with too many and the finest with too few blocks
        finer = max((s for s, n in tried.items() if n > detail), default=finest - 1)
        coarser = min((s for s, n in tried.items() if n <= detail), default=math.inf)
        if not runs:
            finer = max(tried) if count else finest - 1
        ratio = 0.6 if count == 0 else min(max((count / detail) ** (1 / exponent), 0.4), 2.5)
        wanted = round(spacing * ratio)
        low, high = finer + 1, coarser - 1
        if low > high:
            # nothing between them; the bounds themselves may be untried
            open_ends = [s for s in (finer, coarser) if finest <= s < math.inf and s not in tried]
            if not open_ends:
                break
            spacing = open_ends[0]
            continue
        spacing = int(min(max(wanted, low), high))
    if not runs:
        if any(count > MAX_BLOCKS for count in tried.values()):
            raise BuildError(f"Die Form braucht mehr als {MAX_BLOCKS} Blöcke.")
        raise BuildError("Die Form ist zu dünn für Blöcke.")
    return min(runs, key=lambda r: abs(math.log(r[0] / detail)))


def _connect(labels: np.ndarray, cuts: list[np.ndarray], symmetric: bool) -> np.ndarray:
    """Drop crumbs and join the remaining parts with boxes until all cells are connected."""
    data = solver.tables()
    box = next(i for i, t in enumerate(data.templates) if t.shape == "Box") + 1
    dx, dy, dz = np.meshgrid(*(np.diff(c).astype(float) for c in cuts), indexing="ij")
    volumes = data.volumes.mean(1)[labels] * dx * dy * dz
    index = np.arange(labels.size).reshape(labels.shape)
    crumbs_dropped = False
    while True:
        rows, columns = [], []
        for axis in range(3):
            low = [slice(None)] * 3
            high = [slice(None)] * 3
            low[axis], high[axis] = slice(None, -1), slice(1, None)
            low, high = tuple(low), tuple(high)
            joined = data.contact[axis][labels[low], labels[high]]
            rows.append(index[low][joined])
            columns.append(index[high][joined])
        rows, columns = np.concatenate(rows), np.concatenate(columns)
        graph = sparse.coo_matrix((np.ones(len(rows)), (rows, columns)), (labels.size,) * 2)
        _, part = csgraph.connected_components(graph, directed=False)
        part = np.where(labels.ravel() > 0, part + 1, 0)
        ids = np.unique(part[part > 0])
        if len(ids) < 2:
            return labels
        sizes = np.bincount(part, volumes.ravel())[ids]
        part = part.reshape(labels.shape)
        if not crumbs_dropped:
            crumbs_dropped = True
            small = ids[sizes < CRUMB_SHARE * sizes.sum()]
            if len(small):
                labels = np.where(np.isin(part, small), 0, labels)
                volumes = np.where(labels > 0, volumes, 0)
                continue
        main = ids[np.argmax(sizes)]
        distance, nearest = ndimage.distance_transform_cdt(
            part != main, "taxicab", return_indices=True)
        others = np.flatnonzero((part.ravel() > 0) & (part.ravel() != main))
        start = others[np.argmin(distance.ravel()[others])]
        cell = [int(i) for i in np.unravel_index(start, labels.shape)]
        target = [int(nearest[axis][tuple(cell)]) for axis in range(3)]
        path = [tuple(cell)]
        for axis in range(3):
            while cell[axis] != target[axis]:
                cell[axis] += 1 if target[axis] > cell[axis] else -1
                path.append(tuple(cell))
        for x, y, z in path:
            for i in {x, labels.shape[0] - 1 - x} if symmetric else {x}:
                labels[i, y, z] = box
                volumes[i, y, z] = dx[i, y, z] * dy[i, y, z] * dz[i, y, z]


def _merged(labels: np.ndarray, colors: np.ndarray, symmetric: bool) -> list:
    """Blocks ((lower, upper), label, colour); a symmetric ship is merged on one half."""
    data = solver.tables()
    growth: list[tuple[int, ...]] = [()]
    for t in data.templates:
        if t.shape == "Box":
            growth.append((0, 1, 2))
        else:
            # a wedge can be stretched along the axis in which its corners do not differ
            corners = set(t.corners)
            growth.append(tuple(
                a for a in range(3)
                if t.shape == "Edge"
                and {tuple(-v if k == a else v for k, v in enumerate(c)) for c in corners} == corners
            ))
    if not symmetric:
        return merge.merge_cells(labels, colors, growth)

    half = labels.shape[0] // 2
    blocks = []
    for (lower, upper), label, colour in merge.merge_cells(labels[half:], colors[half:], growth):
        right = ([lower[0] + half, *lower[1:]], [upper[0] + half, *upper[1:]])
        left = ([half - upper[0], *lower[1:]], [half - lower[0], *upper[1:]])
        if lower[0] == 0 and data.mirror[label] == label:
            blocks.append(((left[0], right[1]), label, colour))
        else:
            blocks.append((right, label, colour))
            blocks.append((left, int(data.mirror[label]), colour))
    return blocks


def _merged_all(
    labels: np.ndarray, colors: np.ndarray, symmetric: bool, one_sided: np.ndarray | None,
) -> list:
    """_merged; one-sided cells and the cells opposite them are merged without mirroring."""
    if one_sided is None:
        return _merged(labels, colors, symmetric)
    apart = one_sided | one_sided[::-1]
    hull_blocks = _merged(np.where(apart, 0, labels), colors, symmetric)
    return hull_blocks + _merged(np.where(apart, labels, 0), colors, False)


def _count_parts(labels: np.ndarray, one_sided: np.ndarray | None) -> int:
    """Number of separate one-sided parts as built: cells with nothing opposite them."""
    if one_sided is None:
        return 0
    alone = one_sided & (labels > 0) & (labels[::-1] == 0)
    half = len(labels) // 2
    return sum(
        ndimage.label(side, np.ones((3, 3, 3)))[1] for side in (alone[:half], alone[half:]))


def build_ship(
    mesh, image_rgba: Image.Image | None, options: HullOptions,
    analysis: "coloring.ImageColors | None" = None,
) -> BuildResult:
    """_build_once, with less detail until the ship keeps options.max_blocks."""
    if options.max_blocks is None:
        return _build_once(mesh, image_rgba, options, analysis)
    limit = options.block_limit
    detail = max(1, options.detail)
    while True:
        result = _build_once(mesh, image_rgba, replace(options, detail=detail), analysis)
        count = len(result.ship.blocks)
        if count <= limit:
            result.limited |= detail < options.detail
            return result
        if detail == 1:
            raise BuildError(f"Die Form braucht mehr als {limit} Blöcke.")
        analysis = result.analysis
        detail = max(1, min(detail - 1, int(detail * limit / count * 0.95)))


def _build_once(
    mesh, image_rgba: Image.Image | None, options: HullOptions,
    analysis: "coloring.ImageColors | None" = None,
) -> BuildResult:
    """The whole way from mesh and image to a ship with about options.detail blocks.

    Borders between colours split blocks, so the grid is coarsened until the coloured ship
    has about the wanted number of blocks and keeps the limit. analysis is that of an
    earlier result for the same mesh and image.
    """
    if options.style == "plates":
        from avogen.build import plates  # plates imports this module

        return plates.build(mesh, image_rgba, options, analysis)
    fitter = _Fitter(mesh, options)
    if image_rgba is None:
        cells = fitter.fit(options.detail)
        ship = cells_to_ship(cells, None, [DEFAULT_COLOR], options)
        return BuildResult(ship, cells.iou, cells.symmetric, [], None, parts=cells.parts)

    image = analysis or coloring.analyse_image(mesh, image_rgba, _PAINTS)
    wanted = min(max(options.detail, 1), round(MAX_BLOCKS * 0.95))
    request = wanted
    best = None  # (distance to the wanted count, cells, colour result)
    for _ in range(_COLOR_TRIES):
        cells = fitter.fit(request)
        result = coloring.assign_colors(image, cells)
        count = len(_merged_all(
            cells.labels + 1, result.colors, cells.symmetric, cells.one_sided))
        if count <= MAX_BLOCKS:
            distance = abs(math.log(count / wanted))
            if best is None or distance < best[0]:
                best = distance, cells, result
            if abs(count / wanted - 1) <= 0.15:
                break
        request = max(1, round(request * wanted / count))

    notes = list(image.notes)
    if best is None:
        # even coarse grids break into too many colour patches
        cells = fitter.fit(wanted)
        result = coloring.assign_colors(image, cells)
        notes.append("Die Farbflächen brauchen zu viele Blöcke. Das Schiff ist einfarbig.")
        ship = cells_to_ship(cells, None, result.palette[:1], options)
    else:
        _, cells, result = best
        ship = cells_to_ship(cells, result.colors, result.palette, options, result.glow)
    return BuildResult(
        ship, cells.iou, cells.symmetric, notes, result.camera, image, parts=cells.parts)


def cells_to_ship(
    cells: Cells, colors: np.ndarray | None, palette: list[str], options: HullOptions,
    glowing: Sequence[int] = (),
) -> Ship:
    """Merge the cells to hull blocks and link them as a tree.

    colors holds an index into palette ("aarrggbb") per cell, -1 where any colour fits
    (inside). Without colors the whole ship gets the first colour of the palette. A symmetric
    ship takes the colours of its upper x half for both sides. Blocks of the palette entries
    in `glowing` become glowing blocks if options.glow is set.
    """
    labels = cells.labels + 1
    if colors is None:
        colors = np.zeros_like(labels)
    elif (colors.shape != labels.shape or colors.min(initial=-1) < -1
          or colors.max(initial=-1) >= max(len(palette), 1)):
        raise ValueError("colors passt nicht zu den Zellen oder zur Palette")
    merged = _merged_all(labels, colors, cells.symmetric, cells.one_sided)
    if not merged:
        raise BuildError("Die Form ergibt keine Blöcke.")
    if len(merged) > MAX_BLOCKS:
        raise BuildError(
            f"Das Schiff hätte {len(merged)} Blöcke, erlaubt sind {MAX_BLOCKS}. "
            "Bitte weniger Details wählen.")

    blocks, shapes = [], []
    for (lower, upper), label, colour in merged:
        template = cells.templates[label - 1]
        types = GLOW_TYPES if options.glow and colour in glowing else solver.HULL_TYPES
        block = Block(
            id=0, parent=-1,
            lower=tuple(float(cells.cuts[a][lower[a]]) for a in range(3)),
            upper=tuple(float(cells.cuts[a][upper[a]]) for a in range(3)),
            type=types[template.shape], material=0,
            look=template.look, up=template.up,
            color=palette[colour] if palette else DEFAULT_COLOR,
        )
        blocks.append(block)
        shapes.append((block.lower, block.upper, block_vertices(block)))
    return link(blocks, shapes)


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
