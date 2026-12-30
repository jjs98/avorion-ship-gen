"""Build a hull from layered plates: large flat faces and long straight edges.

The ship is cut into plates along one axis, the outline of every plate is a polygon
(see outline.py) and is filled with boxes and wedges. All blocks have corners on a lattice
whose unit is the smallest block size, so nothing is thinner than that. Only large colour
areas split the plates; smaller ones become thin boxes on top (see decals.py).
A symmetric ship is computed on its upper x half and mirrored. Parts that it has on one side
only (see occupancy.py) are added to the mirrored hull: they are cut into the same plates (and
finer ones) and filled where the hull has no block, so the hull stays exactly mirrored.
"""

import contextlib
import math
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import csgraph

from avogen.blockshapes import block_vertices
from avogen.build import colors as coloring
from avogen.build import (
    ball, cockpit, decals, guns, merge, occupancy, outline, panels, ramps, solver, tubes)
from avogen.build import hull
from avogen.shipfile import Block, Ship

# plate axis of the settings, in the order in which "auto" prefers them
AXES = {"vertical": 1, "sideways": 0, "lengthwise": 2}
# "auto" prefers an earlier axis if it is this close to the best overlap
_AXIS_TIE = 0.01
# all as shares of the longest side of the ship, at scale 1:
_PITCH, _MIN_PITCH = 0.0075, 0.0055  # lattice unit
# tolerance of the outlines, and the least one: below it they follow the pixels
_EPS, _MIN_EPS = 0.007, 0.0065
_LEDGE = 0.011  # smaller differences to the plate below are dropped
_HOLE = 0.018  # square of this side: smaller holes and parts of a plate are dropped
# square of this side: smaller colour patches are dropped (glowing: a quarter); the fields show
# them, and borders between plates of two colours cost many blocks
_PATCH = 0.13
# with fields, which show smaller ones more cheaply, only patches from this side on split plates
_PATCH_FIELDS = 0.3
# accents are fields; those this long or with a quarter of that area colour plates and slopes
_STRIPE = 0.12
# if the borders between colours cost too many blocks, the shape gets this much fewer
_SPARE = 1.4
# cost of one more plate, as a share of its area times one lattice layer
_PLATE_COST = 0.2
# share of a plate's thickness below which a pixel is clearly outside
_UNDECIDED = 0.15
# the search ends when the block count is this close to the wanted one
_CLOSE = 0.15
# colour fields: thickness as a share of the length, and their number by setting as a share of
# the blocks of the hull
_FIELD = 0.0012  # nearly flush: thicker ones look like lumps
_FIELDS = {"off": 0.0, "normal": 0.4, "fine": 1.0}
# a hull of few blocks counts as this many for its fields
_FIELD_BASE = 60
# ramps over the steps, as a share of the blocks of the hull
_RAMPS = 1.2
# this share of the blocks that are left under the limit stays for the fields
_KEPT = 0.4
# colour patches that add more than this are made coarser
_TOO_MANY = 1.2
# without fields, the plates may cost this much more for their colours
_TOO_MANY_OFF = 1.5
# share of the volume below which a part far from the rest is dropped
_SMALL_PART = 0.02
# smallest thickness of a plate and of its parts, in lattice units, up to _FINE_FROM blocks
_LAYERS, _THIN = 2, 1.6
_FINE_FROM = 1000
_COARSE = 2.5  # factor on the smallest colour patch then
_RUNS = 7
# blocks with which the plate axes are compared
_COMPARE = 800
# the block count is about proportional to scale ** -_EXPONENT
_EXPONENT = 2.0
_SCALES = (0.15, 8.0)
# overlap that a doubling of the blocks is about worth, to compare plate axes
_WORTH = 0.015
# colours: smoothing over lattice cells, votes a cell needs, and lattice units squared below
# which a patch of one plate is a speck
_COLOR_BLUR, _SEEN, _SPECK = 1.0, 0.05, 6
# masts and the like at the top and bottom: layers with less than this share of the largest cross
# section, at least this high (share of the longest side), and at the same place of the ship if
# they are at most this far apart (share of the length)
_MAST, _MAST_HEIGHT, _MAST_APART = 0.04, 0.02, 0.05
# whole blocks take a tone of the paint that is this much closer (CIELAB) if they are seen by
# this many samples
_TONE_GAIN, _TONE_SEEN = 3.0, 5.0
# slopes cannot carry fields: they become an accent that this share of what they show has
_MARKED = 0.4
# a colourful main colour (CIELAB) takes the place of a tone of its hue, about as bright and more
# colourful: side by side they look like stains
_VIVID, _VIVID_HUE, _VIVID_LIGHT = 25.0, 20.0, 12.0
# side in lattice units of the regions whose mean colours give the main colour
_REGION = 2
# accents on less than this share of the surface get twice the votes
_RARE = 0.02
_COLOR_NOTE = "Die Farbflächen brauchen zu viele Blöcke. Das Schiff ist einfarbig."

# A piece is (lower, upper, wedge, colour) on the lattice; wedge is None for a box, else
# (long axis, sign on the first other axis, sign on the second) of the missing edge. The last
# step, ramps.py, adds pieces with a pointed corner; only what comes after it knows them.


def build(mesh, image_rgba: Image.Image | None, options, analysis=None):
    """hull._build_once for the style "plates"."""
    image = None
    if image_rgba is not None:
        image = analysis or coloring.analyse_image(mesh, image_rgba)
    model = _Model(mesh, options, image.guns if image else ())
    if _FIELDS[options.paint]:
        model.patch, model.too_many = _PATCH_FIELDS, _TOO_MANY
    if image is not None:
        model.paint(image)
    wanted = min(max(options.detail, 1), round(hull.MAX_BLOCKS * 0.95))
    axes = list(AXES.values()) if options.layers == "auto" else [AXES[options.layers]]

    notes = list(image.notes) if image else []
    # the plate axis is chosen by the shape alone; colours then only split the plates.
    # To save time, the axes are compared with at most _COMPARE blocks.
    compare = min(wanted, _COMPARE) if len(axes) > 1 else wanted
    # in threads: numpy does most of the work, and each axis has its own data
    with ThreadPoolExecutor(len(axes)) as pool:
        shapes = [r for r in pool.map(lambda axis: model.fit(axis, compare, 0), axes) if r]
    top = max((r.score for r in shapes), default=0)
    best = next((r for r in shapes if r.score >= top - _AXIS_TIE), None)
    for axis in [a for a in model._stacks if best is None or a != best.axis]:
        del model._stacks[axis]  # large, and only the chosen axis is built on
    if best is not None and compare != wanted:
        best = model.fit(best.axis, wanted, 0) or best
    if best is None:
        raise hull.BuildError(
            f"Die Form braucht mehr als {hull.MAX_BLOCKS} Blöcke oder ist zu dünn für Blöcke.")
    painted = image is not None and len(image.palette) > 1
    coloured = _coloured(model, best, wanted) if painted else None
    best = coloured or best
    uncoloured = painted and coloured is None
    pieces = best.pieces
    if image is not None:
        model.settle_main(best, coloured is not None)
    if image is not None and options.paint != "off":
        pieces, best.layout = model.toned(pieces, best.pitch, best.layout)
    cap = round(_FIELDS[options.paint] * max(len(pieces), min(wanted, _FIELD_BASE)))
    spare = max(options.block_limit - len(pieces), 0)
    pieces, best.layout = model.smoothed(
        pieces, best.pitch, best.layout,
        min(round(_RAMPS * len(pieces)), spare - min(cap, round(_KEPT * spare))))
    if image is not None and options.paint != "off":
        pieces, best.layout = model.toned(pieces, best.pitch, best.layout, slopes=True)
    room = min(cap, options.block_limit - len(pieces) - len(model.bases))
    limited, added = False, []
    if image is not None and len(image.palette) + len(image.tones) > 1 and cap > 0:
        def placed(most):
            return model.fields(
                pieces, best.pitch, options.length, most, options.paint == "fine", best.layout)

        added = placed(room) if room > 0 else []
        limited = room < cap and len(placed(cap)) > len(added)
        pieces = pieces + added
        uncoloured = uncoloured and not added
    if uncoloured:
        notes.append(_COLOR_NOTE)
    ship = model.ship(pieces, best.pitch, image, options, len(added))
    count = sum(b.type == guns.TURRET_BASE for b in ship.blocks)
    if count:
        notes.append("1 Geschütz erkannt: Dort sitzt eine Turmbasis." if count == 1 else
                     f"{count} Geschütze erkannt: Dort sitzen Turmbasen.")
    result = hull.BuildResult(
        ship, best.iou, model.symmetric, notes, image.camera if image else None, image,
        parts=_count_parts(best.layout), limited=limited)
    return result


def _coloured(model, plain, wanted: int):
    """The plates of the shape with borders between colours, or None if that needs too many
    blocks even with coarse patches.

    The coarseness stays that of the shape: a search for the block count would jump between
    ships of another look at the smallest change of a colour.
    """
    limit = min(model.too_many * max(wanted, len(plain.pieces)), hull.MAX_BLOCKS)
    shape = plain
    for spare in (1, _SPARE):
        if spare > 1:
            # a fixed step, so that the block count does not follow every change of a colour
            shape = model.fit(plain.axis, max(1, round(wanted / spare)), 0)
            if shape is None:
                break
        for patches in (1, _COARSE):
            pieces, layout = model.pieces(shape.axis, shape.scale, patches)
            if patches > 1 and len({piece[3] for piece in pieces}) < 2:
                break  # nothing but the main colour is left
            if 0 < len(pieces) <= limit:
                return _Result(
                    shape.axis, pieces, shape.scale, shape.pitch,
                    model.overlap(pieces, shape.pitch), wanted, layout, patches)
    return None


def _count_parts(layout: tuple | None) -> int:
    """Number of separate one-sided parts as built: what was dropped does not count.

    Blocks that touch at all, also in an edge only, look like one part.
    """
    count = 0
    for _, own in layout[1] if layout else ():
        if own:
            lower, upper = (np.array([piece[i] for piece in own]) for i in (0, 1))
            touching = (np.minimum(upper[:, None], upper)
                        >= np.maximum(lower[:, None], lower)).all(-1)
            count += csgraph.connected_components(touching, directed=False)[0]
    return count


class _Result:
    def __init__(self, axis, pieces, scale, pitch, iou, wanted, layout, patches=0):
        self.layout = layout  # see _Model.pieces
        self.patches = patches  # coarseness of its colour patches, 0 without colours
        self.axis, self.pieces, self.pitch, self.iou = axis, pieces, pitch, iou
        self.scale = scale
        count = len(pieces)
        # overlap at equal block counts
        self.score = iou - _WORTH * math.log2(count / wanted)


class _Model:
    """Raster of one mesh on a lattice, and its colours."""

    def __init__(self, mesh, options, found=()):
        if not 16 <= options.resolution <= hull.MAX_RESOLUTION:
            raise ValueError(f"resolution muss zwischen 16 und {hull.MAX_RESOLUTION} liegen")
        triangles = hull._triangles(mesh)
        raster = occupancy.rasterise(
            triangles, options.resolution, options.symmetry, hull.symmetric_from(options),
            options.mirror)
        if not raster.inside.any():
            raise hull.BuildError("Die Form hat kein Volumen (leer, flach oder zu dünn).")
        self.raster = raster
        self.bases = guns.place(raster, found, options.resolution) if found else []
        self.mirrored = raster.mirrored
        self.symmetric = raster.symmetric
        self.size = options.resolution
        points = triangles.reshape(-1, 3)
        self.unit = raster.step * options.length / float(np.ptp(points[:, 2]))

        occupied = raster.inside > 0
        middle = raster.inside.shape[0] // 2
        for part in raster.sides:
            occupied[middle:] |= part
        box = ndimage.find_objects(occupied.view(np.int8))[0]
        self.start = [s.start for s in box]
        self.stop = [s.stop for s in box]
        if self.symmetric:
            self.start[0] = raster.inside.shape[0] // 2
        region = tuple(slice(a, b) for a, b in zip(self.start, self.stop))
        # the raster holds 2 for inside, 1 for inside on one side of the mirror plane only
        self.solid = raster.inside[region].astype(np.float32) / 2
        # (side of the mirror plane, solid) of the one-sided parts, in the upper frame
        upper = (slice(0, self.stop[0] - middle), *region[1:])
        self.parts = [
            (side, part[upper].astype(np.float32))
            for side, part in zip((-1, 1), raster.sides) if part.any()]
        # bounds of every part: it is small, so only they are resampled
        self.part_boxes = {
            side: ndimage.find_objects((part > 0).view(np.int8))[0]
            for side, part in self.parts}
        self.part_samples: dict = {}
        self._part_cells: dict = {}
        self._part_stacks: dict = {}
        self.samples = self.unseen = self.field_samples = self.unseen_fields = None
        self.part_fields: dict = {}
        self.palette: list = []  # paints and tones
        self.accents = ()
        self.told = False
        self.fine = False
        # smallest colour patch in the plates, and what their colours may cost
        self.patch, self.too_many = _PATCH, _TOO_MANY_OFF
        self.glowing = ()
        self.windows = np.empty((0, 3)), np.empty((0, 3))
        self.tubes = tubes.find(self.solid, self.symmetric)
        self._tube_segments: dict = {}
        self._lattices: dict = {}
        self._paints: dict = {}
        self._errors: dict = {}
        self._stacks: dict = {}  # per axis, of the last pitch: it is large

    def paint(self, image) -> None:
        """Positions (raster steps from the start), normals and colours of the seen surface
        points, and of their mirror images for the places that the image does not show."""
        if not len(image.points):
            return
        self.told = image.told
        # a little inwards, so that the point lies behind the surface
        extent = np.ptp(image.points, axis=0).max()
        points = image.points - image.normals * extent * 2 / self.size
        points = (points - self.raster.origin) / self.raster.step
        normals = np.array(image.normals, float)
        labels = image.labels
        colours = len(image.palette)  # of the plates; the fields may use tones too
        self.palette = [*image.palette, *image.tones]
        if image.dense is None:
            # only the labelled points: their colours
            detail = labels if image.detail is None else image.detail
            dense = image.points, image.normals, np.array(self.palette, float)[detail], None
        else:
            dense = image.dense
        seen_at = dense[0] - np.asarray(dense[1]) * extent * 2 / self.size
        seen_at = (seen_at - self.raster.origin) / self.raster.step
        seen_from = np.array(dense[1], float)
        rgb = dense[2]
        weights = np.ones(len(rgb)) if dense[3] is None else dense[3]

        if image.windows:
            at, towards = (np.array(v, float) for v in zip(*image.windows))
            at = (at - towards * extent * 2 / self.size - self.raster.origin) / self.raster.step
            self.windows = at - self.start, towards

        def split(points, normals):
            """(folded to the upper half, its normals, mask of the hull, masks of the parts)"""
            hull_points = np.ones(len(points), bool)
            if not self.symmetric:
                return points, normals, hull_points, []
            middle = self.start[0]
            sides = []
            for (side, _), near in zip(self.parts, nears):
                at = points - self.start
                at[:, 0] = np.abs(points[:, 0] - middle)
                index = tuple(np.clip(at.astype(int), 0, np.array(near.shape) - 1).T)
                own = ((points[:, 0] >= middle) == (side > 0)) & near[index]
                sides.append((side, own))
                hull_points &= ~own
            turned = normals.copy()
            turned[points[:, 0] < middle, 0] *= -1
            folded = points.copy()
            folded[:, 0] = middle + np.abs(points[:, 0] - middle)
            return folded, turned, hull_points, sides

        # the surface of a one-sided part, a little around it
        nears = [ndimage.maximum_filter(solid > 0, 7) for _, solid in self.parts
                 ] if self.symmetric else []
        folded, turned, hull_points, sides = split(points, normals)
        _, _, hull_seen, seen_sides = split(seen_at, seen_from)
        folded_start = folded - self.start
        if self.parts:
            self.part_samples = {
                side: (folded_start[own], turned[own], labels[own], colours)
                for side, own in sides}
            self.part_fields = {}
            for side, own in seen_sides:
                at = seen_at[own] - self.start
                at[:, 0] = np.abs(seen_at[own, 0] - self.start[0])
                towards = seen_from[own].copy()
                towards[:, 0] *= side
                self.part_fields[side] = at, towards, rgb[own], weights[own]
        self.samples = folded_start[hull_points], turned[hull_points], labels[hull_points], colours
        # for the fields every side as it is: they may differ on a symmetric ship
        self.field_samples = (
            seen_at[hull_seen] - self.start, seen_from[hull_seen], rgb[hull_seen],
            weights[hull_seen])
        if self.mirrored and not self.symmetric:
            other = seen_at * (-1, 1, 1) + (self.raster.inside.shape[0], 0, 0)
            self.unseen_fields = other - self.start, seen_from * (-1, 1, 1), rgb, weights
            other = points * (-1, 1, 1) + (self.raster.inside.shape[0], 0, 0)
            self.unseen = other - self.start, normals * (-1, 1, 1)
        self.glowing = image.glow
        self.accents = image.accents

    def lattice(self, pitch: int):
        """Number of lattice units and their size in raster steps, per axis."""
        extent = self.solid.shape
        counts = [max(1, round(e / pitch)) for e in extent]
        return counts, [e / n for e, n in zip(extent, counts)]

    def occupied(self, pitch: int):
        """Share of every lattice cell that is inside the mesh."""
        if pitch not in self._lattices:
            counts, sizes = self.lattice(pitch)
            share = self.solid
            for axis in range(3):
                share = _resample(share, axis, counts[axis], sizes[axis])
            self._lattices[pitch] = share
        return self._lattices[pitch]

    def segments(self, pitch: int) -> list:
        """The round parts on the lattice, see tubes.py."""
        if pitch not in self._tube_segments:
            counts, sizes = self.lattice(pitch)
            self._tube_segments[pitch] = [
                s for tube in self.tubes for s in tubes.segments(tube, sizes, counts)]
        return self._tube_segments[pitch]

    def part_cells(self, side: int, pitch: int):
        """Share of every lattice cell that is inside the part of this side."""
        if (side, pitch) not in self._part_cells:
            counts, sizes = self.lattice(pitch)
            share = next(solid for s, solid in self.parts if s == side)[self.part_boxes[side]]
            for k in range(3):
                start = self.part_boxes[side][k].start
                share = _resample(share, k, counts[k], sizes[k], start)
            self._part_cells[side, pitch] = share
        return self._part_cells[side, pitch]

    def layers(self, axis: int, pitch: int):
        """Pixel images of all lattice layers across the axis, summed up, and the cost
        of every possible plate."""
        if self._stacks.get(axis, (None,))[0] != pitch:
            self._stacks.pop(axis, None)  # free the old one first
            counts, sizes = self.lattice(pitch)
            solid = self.solid
            if self.segments(pitch):
                solid = solid.copy()
                for segment in self.segments(pitch):
                    solid[tuple(slice(max(round(a * n), 0), round(b * n)) for (a, b), n in zip(
                        (segment.x, segment.y, segment.z), sizes))] = 0
            stack = np.moveaxis(
                _resample(solid, axis, counts[axis], sizes[axis]), axis, 0)
            total = np.zeros((len(stack) + 1, *stack.shape[1:]), np.float32)
            np.cumsum(stack, 0, out=total[1:])
            self._stacks[axis] = pitch, total
        total = self._stacks[axis][1]
        if (axis, pitch) not in self._errors:
            self._errors[axis, pitch] = _wrong_cells(np.diff(total, axis=0))
        return (total, *self._errors[axis, pitch])

    def fit(self, axis: int, wanted: int, patches: float, start: float = 1.0):
        """The plate ship across one axis whose block count is closest to wanted; None if
        even coarse ones break the limit."""
        # asked for many blocks: thinner plates and parts are kept
        self.fine = wanted > _FINE_FROM
        scale, runs, tried = start, [], {}
        low, high = _SCALES
        for _ in range(_RUNS):
            pieces, layout = self.pieces(axis, scale, patches)
            count = len(pieces)
            if 0 < count <= hull.MAX_BLOCKS:
                runs.append((
                    abs(math.log(count / wanted)), len(tried), pieces, scale, self.pitch(scale),
                    layout))
                # colours cost a second search per plate, so it is content sooner (time limit)
                if -(2 if patches else 1) * _CLOSE <= count / wanted - 1 <= _CLOSE:
                    break
            tried[scale] = count
            if count > wanted:
                low = max(low, scale)
            else:
                high = min(high, scale)
            # finer cuts add no blocks: the shape is too simple for this many
            if count < wanted / 2 and any(
                    s > scale and n >= 0.97 * count > 0 for s, n in tried.items() if s != scale):
                break
            if high / low < 1.08:
                break
            step = scale * (max(count, 1) / wanted) ** (1 / _EXPONENT)
            if not low < step < high:
                # without any usable ship so far, try the coarsest one
                coarsest = not runs and count > wanted and high == _SCALES[1]
                step = high if coarsest else math.sqrt(low * high)
            scale = step
            if scale in tried:
                break
        if not runs:
            return None
        pieces, scale, pitch, layout = min(runs, key=lambda r: r[:2])[2:]
        return _Result(
            axis, pieces, scale, pitch, self.overlap(pieces, pitch), wanted, layout)

    def pitch(self, scale: float) -> int:
        return max(1, math.ceil(self.size * _MIN_PITCH),
                   round(self.size * _PITCH * math.sqrt(scale)))

    def pieces(self, axis: int, scale: float, patches: float) -> tuple:
        """All blocks of the ship for one plate axis and one coarseness, and its layout:
        None, or (hull blocks, blocks of every side) with one-sided parts."""
        pitch = self.pitch(scale)
        counts, sizes = self.lattice(pitch)
        total, error, columns = self.layers(axis, pitch)
        layers, narrow = (1, 1) if self.fine else (_LAYERS, _THIN)
        cuts = _cuts(error, _PLATE_COST * min(scale ** 1.5, 5) * columns, layers)
        u, v = (k for k in range(3) if k != axis)
        unit = (sizes[u], sizes[v])
        ledge = max(1, round(self.size * _LEDGE * scale))
        hole = (self.size * _HOLE * scale) ** 2
        thin = int(narrow * max(unit)) | 1  # odd, so that the filters have a middle
        paints = self.paints(pitch, patches) if patches and self.samples else None

        pieces, last, below = [], None, None
        for a, b in zip(cuts, cuts[1:]):
            # half of the thickness inside counts as inside; rounding must not decide
            share = (total[b] - total[a]) / (b - a)
            mask = share >= 0.5 - 1e-3
            if last is not None:
                mask = _follow(mask, last, ledge, share)
            mask = _tidy(mask, hole, thin, self.symmetric and axis != 0 and u == 0)
            last = mask
            if not mask.any():
                below = None
                continue
            labels = np.where(mask, 0, -1)
            if paints is not None:
                # one layer beyond the plate: paint of a thin part that is dropped stays
                cells, surface = (np.moveaxis(v, axis, 0)[max(a - 1, 0):b + 1] for v in paints)
                labels = np.where(mask, self.colors(cells, surface, mask, unit, axis == 1), -1)
            # not below a lattice unit: rounding to the lattice would make stairs
            eps = max(self.size * max(_MIN_EPS, _EPS * scale), 1.1 * max(unit))
            shapes = outline.decompose(labels, unit, eps, below)
            below = shapes.vertices
            pieces += _extrude(shapes, axis, a, b)

        pieces = self.even_ends(_join(pieces), pitch)
        if self.segments(pitch):
            pieces = _join(tubes.without(pieces, self.segments(pitch)))
            inside = self.occupied(pitch)
            for segment in self.segments(pitch):
                for lower, upper, wedge in tubes.pieces(segment, inside):
                    colour = 0
                    if paints is not None:
                        region = tuple(slice(a, b) for a, b in zip(lower, upper))
                        colour = int(np.bincount(
                            np.maximum(paints[0][region], 0).ravel(), minlength=1).argmax())
                    pieces.append((lower, upper, wedge, colour))
        if self.symmetric:
            pieces = _mirror(pieces)
        pieces = self.connect(pieces, counts, self.symmetric)
        if not self.parts:
            return pieces, None
        hull_blocks = set(pieces)
        added = []
        for side, solid in self.parts:
            own = self.part_pieces(side, solid, axis, scale, patches, cuts, pieces)
            added.append(own if side > 0 else _reflect(own))
        pieces = self.connect(pieces + [p for own in added for p in own], counts, False)
        kept = set(pieces)
        return pieces, (hull_blocks & kept, [(side, set(own) & kept)
                                            for (side, _), own in zip(self.parts, added)])

    def even_ends(self, pieces: list, pitch: int) -> list:
        """The pieces without a thin remainder, such as a mast, at the top or bottom if the
        ship has the same at the other end, where nothing was built of it: how the plates cut
        through it is chance."""
        if not pieces:
            return pieces
        layers = self.occupied(pitch).sum(0)  # (y, z)
        area = layers.sum(1)
        thin = area < _MAST * area.max()
        count = len(area)
        low, high = int(np.argmin(thin)), count - int(np.argmin(thin[::-1]))
        if min(low, count - high) * self.lattice(pitch)[1][1] < _MAST_HEIGHT * self.size:
            return pieces
        # the same: at about the same place along the ship
        along = np.arange(layers.shape[1])
        below, above = (
            float((part.sum(0) * along).sum() / max(part.sum(), 1e-9))
            for part in (layers[:low], layers[high:]))
        if abs(below - above) > _MAST_APART * len(along):
            return pieces
        reach_low = (low - min(p[0][1] for p in pieces)) / low
        reach_high = (max(p[1][1] for p in pieces) - high) / (count - high)
        if (reach_low >= 0.5) == (reach_high >= 0.5):
            return pieces
        first, last = (low, count) if reach_low > reach_high else (0, high)
        result = []
        for lower, upper, wedge, colour in pieces:
            if upper[1] <= first or lower[1] >= last:
                continue
            if wedge is None or wedge[0] == 1:  # its cross section is the same all along
                lower = lower[0], max(lower[1], first), lower[2]
                upper = upper[0], min(upper[1], last), upper[2]
            result.append((lower, upper, wedge, colour))
        return result

    def part_pieces(
        self, side: int, solid: np.ndarray, axis: int, scale: float, patches: float,
        cuts: list, hull_blocks: list,
    ) -> list:
        """Blocks of the one-sided part of one side, in the upper frame, without overlap with
        the hull blocks."""
        pitch = self.pitch(scale)
        counts, sizes = self.lattice(pitch)
        u, v = (k for k in range(3) if k != axis)
        unit = (sizes[u], sizes[v])
        box = self.part_boxes[side]
        window = box[u], box[v]  # pixels of a plate that the part reaches
        if self._part_stacks.get((axis, side), (None,))[0] != pitch:
            stack = np.moveaxis(
                _resample(solid[box], axis, counts[axis], sizes[axis], box[axis].start), axis, 0)
            total = np.zeros((len(stack) + 1, *stack.shape[1:]), np.float32)
            np.cumsum(stack, 0, out=total[1:])
            filled = np.flatnonzero((stack > 0).any((1, 2)))
            first, last = (filled[0], filled[-1] + 1) if len(filled) else (0, 0)
            error, columns = _wrong_cells(stack[first:last])
            self._part_stacks[axis, side] = pitch, total, int(first), error, columns
        total, first, error, columns = self._part_stacks[axis, side][1:]
        cell_share = self.part_cells(side, pitch)
        if not columns:
            return []
        # finer plates within the hull's: its cross section stays the same in them
        least = 1 if self.fine else _LAYERS
        own = _cuts(error, _PLATE_COST * min(scale ** 1.5, 5) * columns, least)
        cuts = sorted(set(cuts) | {
            c + first for c in own if all(abs(c + first - h) >= least for h in cuts)})

        # how many hull blocks touch every lattice cell
        shape = tuple(n + 4 for n in counts)
        taken = np.zeros(shape, np.int16)
        slopes = []
        for lower, upper, wedge, colour in hull_blocks:
            if upper[0] <= 0:
                continue
            piece = (max(lower[0], 0), *lower[1:]), upper, wedge, colour
            region = _region(piece)
            if wedge:
                taken[region] += _cells(piece)
                slopes.append(piece)
            else:
                taken[region] += 1

        paints = self.paints(pitch, patches, side) if patches and self.samples else None
        boxes = np.full(shape, -1, np.int8)
        slanted = np.zeros(shape, bool)
        wedges = []

        # the other half of a sloped hull block: the part meets the slope without a gap
        for lower, upper, (long, first_sign, second_sign), _ in slopes:
            piece = lower, upper, (long, -first_sign, -second_sign), 0
            region = _region(piece)
            if any(s.stop > n for s, n in zip(region, counts)) or taken[region].max() > 1:
                continue
            cells = _cells(piece)
            only = cells & (taken[region] == 0)
            only = only if only.any() else cells
            if cell_share[region][only].mean() < 0.5:
                continue
            colour = 0
            if paints is not None:
                colour = int(np.bincount(paints[0][region][only], minlength=1).argmax())
            wedges.append((lower, upper, piece[2], colour))
            taken[region] += 1

        hole = (self.size * _HOLE * scale) ** 2
        thin = int(max(unit)) | 1
        eps = max(self.size * max(_MIN_EPS, _EPS * scale), 1.1 * max(unit))
        hull_total = self._stacks[axis][1]
        pixels = hull_total.shape[1:]
        below = None
        for a, b in zip(cuts, cuts[1:]):
            share = np.zeros(pixels, np.float32)
            share[window] = (total[b] - total[a]) / (b - a)
            if share.max() <= _UNDECIDED:
                below = None
                continue
            covered = (taken > 0)[(slice(None),) * axis + (slice(a, b),)].any(axis)
            at = [np.minimum(((np.arange(n) + 0.5) / p).astype(int), c - 1)
                  for n, p, c in zip(pixels, unit, covered.shape)]
            covered = covered[np.ix_(*at)]
            both = share + (hull_total[b] - hull_total[a]) / (b - a)
            mask = (both >= 0.5 - 1e-3) & (share > _UNDECIDED) & ~covered
            mask = _tidy(mask, hole, thin, False) & ~covered
            if not mask.any():
                below = None
                continue
            labels = np.where(mask, 0, -1)
            if paints is not None:
                cells, surface = (np.moveaxis(x, axis, 0)[max(a - 1, 0):b + 1] for x in paints)
                labels = np.where(mask, self.colors(cells, surface, mask, unit, axis == 1), -1)
            shapes = outline.decompose(labels, unit, eps, below)
            below = shapes.vertices
            for piece in _extrude(shapes, axis, a, b):
                lower, upper, wedge, colour = piece
                if any(x < 0 for x in lower) or any(x > n for x, n in zip(upper, counts)):
                    continue
                region = _region(piece)
                free = taken[region] == 0
                if wedge:
                    cells = _cells(piece)
                    if free[cells].all():
                        wedges.append(piece)
                        slanted[region] |= cells
                        continue
                    # it reaches into the hull: boxes for the cells that are mostly inside it
                    free &= _cells(piece, centres=True)
                boxes[region][free] = colour

        boxes[slanted] = -1
        filled = boxes >= 0
        if filled.any():
            wedges += [
                (tuple(low), tuple(high), None, int(colour))
                for (low, high), _, colour in merge.merge_cells(
                    filled.astype(np.int8), np.where(filled, boxes, 0), [(), (0, 1, 2)])]
        return _join(wedges)

    def paints(self, pitch: int, patches: float, side: int = 0):
        """(colour, surface) per lattice cell. The patches are cleaned on the surface as a
        whole, so that they stay calm however the plates cut through them."""
        key = pitch, patches, side
        if key not in self._paints:
            points, _, labels, colours = (self.part_samples[side] if side else self.samples)[:4]
            counts, sizes = self.lattice(pitch)
            # small accents would lose every vote against the surface around them
            rare = np.bincount(labels, minlength=colours) < _RARE * len(labels)
            weights = np.where(np.isin(labels, self.accents) & rare[labels], 2.0, 1.0)

            def blurred(points):
                index = [
                    np.clip((points[:, k] / sizes[k]).astype(int), 0, counts[k] - 1)
                    for k in range(3)]
                votes = np.zeros((colours, *counts), np.float32)
                np.add.at(votes, (labels, *index), weights)
                return np.stack(
                    [ndimage.gaussian_filter(v, _COLOR_BLUR, mode="nearest") for v in votes])

            # beyond the mirror plane lies the other half, not the outside
            first = 1 if self.symmetric else 0
            occupied = self.occupied(pitch)
            if side:
                occupied = occupied + self.part_cells(side, pitch)
            solid = np.pad(occupied >= 0.5, ((first, 0), (0, 0), (0, 0)), "symmetric")
            surface = (solid & ~ndimage.binary_erosion(solid))[first:]

            votes = blurred(points)
            if self.unseen:
                votes = np.where(votes.sum(0) > _SEEN, votes, blurred(self.unseen[0]))
            seen = votes.sum(0) > _SEEN
            cells = np.where(seen & surface, votes.argmax(0), 0)
            # ragged borders: every surface cell takes the colour of most of its neighbours
            near = np.stack([
                ndimage.uniform_filter(((cells == k) & surface).astype(np.float32), 3)
                for k in range(colours)])
            cells = np.where(surface, near.argmax(0), 0)

            # parts as well: their fields show what is smaller
            area = (self.size * self.patch / pitch) ** 2 * patches
            length = self.size * _STRIPE / pitch
            for k in range(1, colours):
                parts, _ = ndimage.label(cells == k, np.ones((3, 3, 3)))
                members = np.bincount(parts.ravel())
                # accents and lights get no smaller ones with fields: these cost little
                least = (self.size * _PATCH / pitch) ** 2 * patches / 4
                # a frequent accent has many patches: they split the plates only if they are
                # as large as those of other paints
                small_mark = k in self.accents and rare[k]
                limit = least if k in self.glowing or small_mark else area
                small = members < limit
                if small_mark:
                    for n, box in enumerate(ndimage.find_objects(parts), 1):
                        if max(s.stop - s.start for s in box) >= length and members[n] >= limit / 4:
                            small[n] = False
                cells[(parts > 0) & small[parts]] = 0
            self._paints[key] = cells, surface
        return self._paints[key]

    def settle_main(self, plates, coloured: bool) -> None:
        """The main colour covers all that got no paint of its own, such as small patches of
        others: it becomes the typical colour of that, without the accents, which are fields.
        Typical is the median of small regions, each with its mean colour: a texture of black
        and grey reads as dark grey, though the median of its pixels is nearly black."""
        if not self.samples or self.told:
            return  # images of all sides: the paint of the hull is known
        points, _, colours, weights = self.field_samples
        plain = coloring.accent_of(colours, [self.palette[k] for k in self.accents]) < 0
        counts, sizes = self.lattice(plates.pitch)
        if coloured:
            at = points.copy()
            if self.symmetric:
                at[:, 0] = np.abs(at[:, 0])
            index = tuple(
                np.clip((at[:, k] / sizes[k]).astype(int), 0, counts[k] - 1) for k in range(3))
            cells = self.paints(plates.pitch, plates.patches)[0]
            plain &= cells[index] == 0
        if not plain.any():
            return
        colours, weights = colours[plain], weights[plain]
        regions = np.floor(points[plain] / sizes / _REGION).astype(int)
        _, region = np.unique(regions, axis=0, return_inverse=True)
        region = region.ravel()
        total = np.maximum(np.bincount(region, weights), 1e-9)
        middle = []
        for channel in colours.T:
            means = np.bincount(region, weights * channel) / total
            order = np.argsort(means)
            covered = np.cumsum(total[order])
            middle.append(int(round(means[order][np.searchsorted(covered, covered[-1] / 2)])))
        self.palette[0] = tuple(middle)
        lab = coloring._lab(np.array(self.palette, float))
        chroma, hue = np.hypot(lab[:, 1], lab[:, 2]), np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
        alike = [k for k in range(1, len(lab))
                 if k not in self.accents and k not in self.glowing and chroma[k] > chroma[0]
                 and abs((hue[k] - hue[0] + 180) % 360 - 180) <= _VIVID_HUE
                 and abs(lab[k, 0] - lab[0, 0]) <= _VIVID_LIGHT]
        if chroma[0] > _VIVID and alike:
            vivid = self.palette[max(alike, key=lambda k: chroma[k])]
            for k in (0, *alike):  # of equal colours the main one is chosen
                self.palette[k] = vivid

    def toned(self, pieces: list, pitch: int, layout: tuple | None, slopes: bool = False) -> tuple:
        """(pieces, layout) with the steps of the paints, such as lighter and darker grey, on
        whole blocks where most of what shows of a block is closer to one. This costs no
        blocks, unlike a field. Both sides of a symmetric ship stay alike.

        slopes: only the slopes, which may become accents as well, and a slope that was an
        accent without showing it takes a plain colour."""
        if not self.samples or len(self.palette) < 2:
            return pieces, layout
        plain = [k for k in range(len(self.palette))
                 if k not in self.accents and k not in self.glowing]
        counts, sizes = self.lattice(pitch)
        paints = coloring._lab(np.array([self.palette[k] for k in plain], float))
        shift = np.array([counts[0] if self.symmetric else 0, 0, 0])
        shape = np.array(counts) + shift
        owner = np.full(shape, -1)
        for number, piece in enumerate(pieces):
            region = tuple(slice(a, b) for a, b in zip(piece[0] + shift, piece[1] + shift))
            owner[region][_cells(piece, centres=True)] = number

        # what every block shows: weights and the sum of its colours
        seen, shown = np.zeros(len(pieces)), np.zeros((len(pieces), 3))
        marked = np.zeros((len(pieces), len(self.accents)))
        dark = [n for n, k in enumerate(self.accents) if k not in self.glowing]
        views = [self.field_samples]
        for side, (points, normals, *rest) in self.part_fields.items():
            views.append((points * (side, 1, 1), normals * (side, 1, 1), *rest))
        if self.unseen_fields:
            views.append(self.unseen_fields)
        for number, (points, normals, colours, weights) in enumerate(views):
            mark = coloring.accent_of(colours, [self.palette[k] for k in self.accents])
            if slopes:  # a light has the hue of its reflections: slopes do not light up
                mark = np.where(np.isin(mark, dark), mark, -1)
            lab = coloring._lab(colours)
            block = np.full(len(points), -1)
            for depth in (0, 1):  # the block may lie a little behind the surface
                at = np.floor(points / sizes - normals * depth).astype(int) + shift
                inside = ((at >= 0) & (at < shape)).all(1)
                here = np.full(len(points), -1)
                here[inside] = owner[tuple(at[inside].T)]
                block = np.where(block < 0, here, block)
            hit = block >= 0
            if self.unseen_fields and number == len(views) - 1:
                # the mirrored side only where nothing else is seen
                hit &= (seen + marked.sum(1))[block] == 0
            for k in range(len(self.accents)):
                own = hit & (mark == k)
                marked[:, k] += np.bincount(block[own], weights[own], len(pieces))
            hit &= mark < 0
            seen += np.bincount(block[hit], weights[hit], len(pieces))
            for k in range(3):
                shown[:, k] += np.bincount(block[hit], (weights * lab[:, k])[hit], len(pieces))

        if self.symmetric:
            numbers = {piece[:3]: n for n, piece in enumerate(pieces)}
            twins = np.array([
                numbers.get(image[:3], n)
                for n, image in enumerate(_reflect(pieces))])
            pairs = twins != np.arange(len(pieces))
            seen = seen + np.where(pairs, seen[twins], 0)
            shown = shown + np.where(pairs[:, None], shown[twins], 0)
            marked = marked + np.where(pairs[:, None], marked[twins], 0)
        # the mean colour: see decals._decide
        mean = shown / np.maximum(seen, 1e-9)[:, None]
        error = np.linalg.norm(mean[:, None] - paints, axis=2)
        best = error.argmin(1)
        result, changed = [], {}
        for number, piece in enumerate(pieces):
            colour = piece[3]
            every = seen[number] + marked[number].sum()
            if slopes and piece[2] and every >= _TONE_SEEN:
                share = marked[number] / every
                if len(share) and share.max() >= _MARKED:
                    colour = self.accents[int(share.argmax())]
                elif colour in self.accents and colour not in self.glowing:
                    colour = plain[best[number]]
            if slopes and not piece[2]:
                pass
            elif colour in plain and seen[number] >= _TONE_SEEN:
                gain = error[number, plain.index(colour)] - error[number, best[number]]
                if gain >= _TONE_GAIN:
                    colour = plain[best[number]]
            changed[piece] = (*piece[:3], colour)
            result.append(changed[piece])
        if layout:
            layout = ({changed[p] for p in layout[0]},
                      [(side, {changed[p] for p in own}) for side, own in layout[1]])
        return result, layout

    def smoothed(self, pieces: list, pitch: int, layout: tuple | None, most: int) -> tuple:
        """(pieces, layout) with slopes over the steps of the hull, see ramps.py."""
        added, changed = ramps.smooth(
            pieces, self.symmetric, most, layout[0] if layout else None, self.occupied(pitch))
        if layout:
            layout = ({changed.get(p, p) for p in layout[0]} | set(added), layout[1])
        result = [changed.get(p, p) for p in pieces] + added
        # a corner on a ramp that was left out hangs in the air
        held = set(next(part for part in _components(result) if 0 in part))
        loose = {result[i] for i in range(len(pieces), len(result)) if i not in held}
        if layout:
            layout = (layout[0] - loose, layout[1])
        return [p for p in result if p not in loose], layout

    def fields(
        self, pieces: list, pitch: int, length: float, limit: int, fine: bool,
        layout: tuple | None = None,
    ) -> list:
        """At most limit colour fields on top of the pieces, see decals.py."""
        if not self.samples:
            return []
        windows = []
        if len(self.windows[0]):
            sizes = np.array(self.lattice(pitch)[1])
            windows = decals.windows(
                pieces, self.windows[0] / sizes, self.windows[1], len(self.palette),
                self.symmetric, self._thickness(sizes, length), limit)
            limit -= len(windows)
        if layout is None:
            return self._fields(pieces, pitch, length, limit, fine, 0, windows) + windows
        hull_blocks, sides = layout

        def surface(blocks):
            return sum(
                2 * (a * b + b * c + a * c)
                for a, b, c in (np.subtract(p[1], p[0]) for p in blocks))

        total = surface(pieces)
        result = []
        # the parts first, but each only with its share of the surface
        for side, own in sides:
            hosts = [p for p in pieces if p in own]
            if hosts:
                others = [p for p in pieces if p not in own] + result + windows
                share = min(round(limit * surface(hosts) / total), limit - len(result))
                result += self._fields(hosts, pitch, length, share, fine, side, others)
        others = [p for p in pieces if p not in hull_blocks] + result
        result += self._fields(
            [p for p in pieces if p in hull_blocks], pitch, length, limit - len(result),
            fine, 0, others + _reflect(others) + windows)
        return result + windows

    def _thickness(self, sizes, length: float) -> tuple:
        """Of a field in lattice units per axis."""
        # a binary fraction: both sides of a symmetric ship round the same way
        return tuple(np.minimum(
            np.ceil(_FIELD * length / (self.unit * sizes) * 4096) / 4096, 0.9).tolist())

    def _fields(self, pieces, pitch, length, limit, fine, side, blockers) -> list:
        sizes = np.array(self.lattice(pitch)[1])
        if side:
            views = [self.part_fields[side]]
        else:
            views = [self.field_samples]
            if self.unseen_fields:
                views.append(self.unseen_fields)
        views = [(p / sizes, *rest) for p, *rest in views]
        if side < 0:
            views = [(p * (-1, 1, 1), n * (-1, 1, 1), *rest) for p, n, *rest in views]
        return decals.place(
            pieces, views, self.palette, self.accents, self.symmetric and not side,
            tuple(sizes), self._thickness(sizes, length), fine, limit, blockers)

    def colors(self, cells, surface, mask, unit, upright: bool):
        """Colour of every pixel of a plate; cells and surface are the plate's lattice layers."""
        present = np.unique(cells[surface])
        if len(present) < 2:
            return np.full(mask.shape, present[0] if len(present) else 0)
        # plates seen from above: of two faces the upper one shows, so it wins a tie
        weight = np.linspace(1, 1.01 if upright else 1, len(cells))[:, None, None]
        votes = np.stack([(((cells == k) & surface) * weight).sum(0) for k in present])
        seen = votes.sum(0) > 0
        # over the neighbours, or two faces that differ by a cell make a jagged border
        votes = ndimage.uniform_filter(votes, (1, 3, 3))
        near = ndimage.distance_transform_edt(~seen, return_distances=False, return_indices=True)
        flat = present[votes.argmax(0)][tuple(near)]
        # linear between the cell centres, so that borders do not follow the lattice
        at = np.meshgrid(
            *((np.arange(n) + 0.5) / p - 0.5 for n, p in zip(mask.shape, unit)), indexing="ij")
        fields = np.stack([
            ndimage.map_coordinates((flat == k).astype(np.float32), at, order=1, mode="nearest")
            for k in present])
        labels = present[fields.argmax(0)]

        # specks take the colour around them
        dropped = np.zeros(mask.shape, bool)
        for k in present:
            parts, _ = ndimage.label((labels == k) & mask)
            members = np.bincount(parts.ravel())
            dropped |= (parts > 0) & (members[parts] < _SPECK * unit[0] * unit[1])
        kept = mask & ~dropped
        if not kept.any():
            return labels
        near = ndimage.distance_transform_edt(
            ~kept, return_distances=False, return_indices=True)
        return labels[tuple(near)]

    def connect(self, pieces: list, counts, mirrored: bool) -> list:
        """Drop crumbs and join the remaining parts with bars of boxes."""
        offset = np.array([counts[0] + 1 if self.symmetric else 1, 1, 1])
        shape = (offset[0] + counts[0] + 1, counts[1] + 2, counts[2] + 2)
        limit = None
        while True:  # every pass joins or drops at least one part
            parts = _components(pieces)
            if len(parts) < 2:
                return pieces
            volumes = [sum(_volume(pieces[i]) for i in part) for part in parts]
            if limit is None:
                limit = hull.CRUMB_SHARE * sum(volumes)
                pieces = [pieces[i] for part, volume in zip(parts, volumes)
                          if volume >= limit for i in part]
                continue
            joined = _cap(pieces, parts)
            if joined:
                pieces = joined
                continue
            main = int(np.argmax(volumes))
            others = [n for n in range(len(parts)) if n != main]
            free = np.ones(shape, bool)
            own = np.zeros(shape, bool)
            goal = np.zeros(shape, np.int32)  # 1 + the part that can be reached there
            for n in [main, *others]:
                touch = np.zeros(shape, bool)
                for i in parts[n]:
                    _mark(pieces[i], offset, free, touch)
                if n == main:
                    own = touch
                else:
                    goal[touch] = n + 1
            paths = _paths(free, own & free, np.where(free, goal, 0))
            # a part and its mirror image are kept or dropped together
            twins = _twins(pieces, parts) if mirrored else list(range(len(parts)))
            if not paths:  # walled in: the parts cannot be reached
                worst = min(others, key=volumes.__getitem__)
                lost = {*parts[worst], *parts[twins[worst]]}
                pieces = [p for i, p in enumerate(pieces) if i not in lost]
                continue
            # a small part far from the rest would hang on a long thin bar: better without it,
            # but only once nothing is near any more, for the rest still grows
            far = {
                n for n, path in paths.items()
                if volumes[n] < _SMALL_PART * sum(volumes) and len(path) > 2 * volumes[n] ** (1 / 3)}
            near = [n for n in paths if n not in far and twins[n] not in far]
            if not near:
                near = [n for n in paths if n not in far]  # its mirror image is near
            if not near:
                lost = {i for n in far for i in parts[n] + parts[twins[n]]}
                pieces = [p for i, p in enumerate(pieces) if i not in lost]
                continue
            paths = {n: paths[n] for n in near}
            bar = np.zeros(shape, bool)
            bar[tuple(np.array([cell for path in paths.values() for cell in path]).T)] = True
            bar = ndimage.binary_dilation(bar, np.ones((2, 2, 2))) & free
            cells = np.argwhere(bar) - offset
            if mirrored:
                # cell i covers [i, i + 1], its mirror image is cell -i - 1
                image = cells * (-1, 1, 1) - (1, 0, 0)
                bar[tuple((image + offset).T)] = True
            start = offset * (1, 0, 0) if mirrored else offset * 0
            upper = bar[start[0]:]
            bars = [
                (tuple((np.array(low) + start - offset).tolist()),
                 tuple((np.array(high) + start - offset).tolist()), None, 0)
                for (low, high), _, _ in merge.merge_cells(
                    upper.astype(np.int8), np.zeros(upper.shape, int), [(), (0, 1, 2)])]
            pieces = pieces + (_mirror(bars) if mirrored else bars)

    def overlap(self, pieces: list, own_pitch: int) -> float:
        """Intersection over union of the blocks and the mesh, on the finest lattice."""
        own_sizes = self.lattice(own_pitch)[1]
        pitch = self.pitch(1.0)
        solid = self.occupied(pitch)
        counts, sizes = self.lattice(pitch)
        shift = 0
        if self.parts:
            # both halves: they differ
            halves = [
                np.minimum(solid + self.part_cells(side, pitch), 1)
                if side in self.part_boxes else solid
                for side in (-1, 1)]
            solid = np.concatenate([halves[0][::-1], halves[1]])
            shift = counts[0]
            counts = [2 * counts[0], *counts[1:]]
        built = np.zeros([4 * n for n in counts], bool)  # four samples per unit
        for lower, upper, wedge, _ in pieces:
            if lower[0] < 0 and not shift:
                if upper[0] <= 0:
                    continue
                lower = (0, lower[1], lower[2])
            index = []
            for k in range(3):
                # the piece may be on a coarser lattice: positions in raster steps
                own = own_sizes[k]
                a, b = (round(v * own / sizes[k] * 4) for v in (lower[k], upper[k]))
                if k == 0:
                    a, b = a + 4 * shift, b + 4 * shift
                index.append(slice(max(a, 0), min(b, built.shape[k])))
            inside = np.ones([max(s.stop - s.start, 0) for s in index], bool)
            if wedge:
                axis, *signs = wedge
                grids = []
                for k, sign in zip((k for k in range(3) if k != axis), signs):
                    n = index[k].stop - index[k].start
                    t = (np.arange(n) + 0.5) / max(n, 1)
                    shape = [1, 1, 1]
                    shape[k] = n
                    grids.append((t if sign > 0 else 1 - t).reshape(shape))
                inside &= grids[0] + grids[1] <= 1
            built[tuple(index)] |= inside
        share = built.reshape([v for n in counts for v in (n, 4)]).mean((1, 3, 5), np.float32)
        union = np.maximum(share, solid).sum()
        return float(np.minimum(share, solid).sum() / union) if union else 0.0

    def cockpits(self, found) -> tuple[list, list]:
        """(cockpits, fronts of the one-sided parts) in ship coordinates, see cockpit.build."""
        shape = np.array(self.raster.inside.shape)
        places = [
            (best, score, ((np.asarray(point, float) - self.raster.origin) / self.raster.step
                     - shape / 2) * self.unit, size / self.raster.step * self.unit)
            for best, score, point, size in cockpit.spots(found, self.size * self.raster.step)]
        fronts = []
        for side, box in self.part_boxes.items():
            solid = dict(self.parts)[side] > 0
            front = box[2].stop
            end = solid[:, :, max(front - round(cockpit.END * self.size), 0):front].any(2)
            x, y = (np.flatnonzero(end.any(1 - a)) for a in (0, 1))
            low = np.array([x[0], y[0] + self.start[1], box[2].start + self.start[2]], float)
            high = np.array([x[-1] + 1, y[-1] + 1 + self.start[1], front + self.start[2]], float)
            low[1:] -= shape[1:] / 2
            high[1:] -= shape[1:] / 2
            if side < 0:
                low[0], high[0] = -high[0], -low[0]
            low[2] = high[2] - (high[0] - low[0])
            fronts.append((low * self.unit, high * self.unit))
        return places, fronts

    def placed(self, points: np.ndarray) -> np.ndarray:
        """Points of the mesh in ship coordinates."""
        return ((points - self.raster.origin) / self.raster.step
                - np.array(self.raster.inside.shape) / 2) * self.unit

    def ship(self, pieces: list, pitch: int, image, options, fields: int = 0) -> Ship:
        """fields: how many of the last pieces are colour fields."""
        sizes = self.lattice(pitch)[1]
        middle = [n / 2 for n in self.raster.inside.shape]
        lines = [
            lambda k, a=a: (self.start[a] + k * sizes[a] - middle[a]) * self.unit
            for a in range(3)]
        used = sorted({0} | {p[3] for p in pieces})
        if image:
            # the windows have the number after those of the paints
            colours = [*(self.palette or image.palette), coloring.WINDOW_COLOR]
            palette = ["ff%02x%02x%02x" % colours[k] for k in used]
            glowing = {used.index(k) for k in (*image.glow, len(colours) - 1) if k in used}
        else:
            palette, glowing = [hull.DEFAULT_COLOR], set()
        blocks = []
        for lower, upper, wedge, colour in pieces:
            colour = used.index(colour)
            types = hull.GLOW_TYPES if options.glow and colour in glowing else solver.HULL_TYPES
            shape = "Box"
            look, up = 1, 3
            if ramps.is_corner(wedge):
                shape, (look, up) = wedge[0], ramps.orientation(wedge)
            elif wedge:
                shape, (look, up) = "Edge", _orientations()[wedge]
            block = Block(
                id=0, parent=-1,
                lower=tuple(float(lines[a](lower[a])) for a in range(3)),
                upper=tuple(float(lines[a](upper[a])) for a in range(3)),
                type=types[shape], material=0, look=look, up=up,
                color=palette[colour])
            blocks.append(block)

        def linked(blocks):
            return hull.link(blocks, [(b.lower, b.upper, block_vertices(b)) for b in blocks])

        rounded = False
        if image and image.dome and self.symmetric:
            found = ball.find(self.solid > 0.5)
            if found:
                centre, radii = (np.array(v) for v in found)
                centre[1:] += np.array(self.start[1:]) - np.array(self.raster.inside.shape[1:]) / 2
                made = ball.build(blocks, fields, centre * self.unit, radii * self.unit)
                with contextlib.suppress(hull.BuildError):
                    linked(made[0])
                    rounded = made[0] is not blocks
                    blocks, fields = made
        if image and image.told and image.dense:
            points, *rest = image.dense
            if self.symmetric:
                sided = panels.build(
                    blocks, fields, (self.placed(points), *rest), _FIELD * options.length)
                firm = len(sided[0]) - sided[1]
                sided = cockpit.connected(sided[0][:firm], sided[0][firm:])
                with contextlib.suppress(hull.BuildError):
                    linked(sided[0])
                    blocks, fields = sided
        if image and image.dome:
            _, point, _, wide, colour = image.dome
            point = self.placed(np.array(point, float))
            if self.symmetric:
                point[0] = 0.0
            glazed = cockpit.dome(
                blocks, fields, point, wide / 2 / self.raster.step * self.unit,
                "ff%02x%02x%02x" % colour, rounded)
            with contextlib.suppress(hull.BuildError):
                linked(glazed[0])
                blocks, fields = glazed
        elif image and image.cockpits:
            glazed, loose = cockpit.build(blocks, fields, *self.cockpits(image.cockpits))
            with contextlib.suppress(hull.BuildError):
                linked(glazed)
                blocks, fields = glazed, loose
        if self.bases:
            seated = guns.seat([guns.Base(
                tuple(float(v - m) * self.unit for v, m in zip(centre, middle)),
                float(edge) * self.unit, axis, direction)
                for centre, edge, axis, direction in self.bases], blocks, fields)
            with contextlib.suppress(hull.BuildError):  # something hung on what was cut away
                return linked(seated)
        return linked(blocks)


@cache
def _orientations() -> dict:
    """(look, up) of a wedge by its long axis and the signs of its missing edge."""
    found = {}
    for look in range(6):
        for up in range(6):
            if look // 2 == up // 2:
                continue
            block = Block(0, -1, (-1,) * 3, (1,) * 3, solver.HULL_TYPES["Edge"], 0, look, up, "")
            corners = {tuple(int(v) for v in p) for p in block_vertices(block)}
            missing = [
                (x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)
                if (x, y, z) not in corners]
            long = [k for k in range(3) if missing[0][k] != missing[1][k]]
            signs = (missing[0][k] for k in range(3) if k != long[0])
            found.setdefault((long[0], *signs), (look, up))
    return found


def _resample(
    values: np.ndarray, axis: int, count: int, size: float, start: int = 0,
) -> np.ndarray:
    """Mean over `count` equal ranges of `size` steps along the axis. values begin at step
    `start`; what lies before and after them is empty."""
    values = np.moveaxis(values, axis, 0)
    total = np.zeros((len(values) + 1, *values.shape[1:]), np.float32)
    np.cumsum(values, 0, out=total[1:])
    edges = np.clip(np.arange(count + 1) * size - start, 0, len(values))
    whole = np.minimum(edges.astype(int), len(values) - 1)
    part = (edges - whole).astype(np.float32).reshape(-1, *[1] * (values.ndim - 1))
    at = total[whole] + part * values[whole]
    return np.moveaxis(np.diff(at, axis=0) / np.float32(size), 0, axis)


def _wrong_cells(stack: np.ndarray):
    """(wrong cells of every possible plate [from, to], number of pixel columns) of the layers."""
    filled = (stack[:, ::2, ::2] >= 0.5 - 1e-3).reshape(len(stack), -1)
    filled = filled[:, filled.any(0)]
    sums = np.zeros((len(stack) + 1, filled.shape[1]), np.int16)
    np.cumsum(filled, 0, dtype=np.int16, out=sums[1:])
    error = np.zeros((len(stack) + 1,) * 2)
    for b in range(1, len(stack) + 1):
        inside = sums[b] - sums[:b]
        length = (b - np.arange(b))[:, None].astype(np.int16)
        error[:b, b] = np.minimum(inside, length - inside).sum(1, dtype=np.int64)
    return error, filled.shape[1]


def _cuts(error: np.ndarray, cost: float, layers: int) -> list[int]:
    """Plate borders with the least wrong cells plus cost per plate (dynamic programming)."""
    n = len(error) - 1
    best = np.zeros(n + 1)
    previous = np.zeros(n + 1, int)
    for b in range(1, n + 1):
        total = best[:b] + error[:b, b] + cost
        # no plate thinner than `layers` lattice units, or its faces are hairline ledges
        if b >= layers:
            total[b - layers + 1:] = np.inf
            total[1:layers] = np.inf  # the first plate as well
        previous[b] = int(np.argmin(total))
        best[b] = total[previous[b]]
    cuts = [n]
    while cuts[-1]:
        cuts.append(int(previous[cuts[-1]]))
    return cuts[::-1]


def _follow(mask: np.ndarray, below: np.ndarray, reach: int, share: np.ndarray) -> np.ndarray:
    """Take over the plate below where both differ only by thin strips, so walls line up.

    Only where the plate itself is undecided: what is clearly there or clearly missing stays,
    or a thin rod would be carried on through all following plates.
    """
    size = max(3, (reach + 1) | 1)  # odd, so that the filters have a middle
    for part, value in ((mask & ~below, False), (below & ~mask, True)):
        part = part & ((share > _UNDECIDED) & (share < 1 - _UNDECIDED))
        if not part.any():
            continue
        parts, count = ndimage.label(part)
        # a difference counts if a square of this side fits in it
        core = ndimage.minimum_filter(part, size, mode="constant")
        wide = ndimage.maximum_filter(core, size, mode="constant")
        keep = np.zeros(count + 1, bool)
        keep[np.unique(parts[wide])] = True
        mask = np.where((parts > 0) & ~keep[parts], value, mask)
    return mask


def _tidy(mask: np.ndarray, area: float, thin: int, half: bool) -> np.ndarray:
    """Close cracks, drop ribs and spikes thinner than `thin` pixels, and tiny parts and holes.
    A half mask continues mirrored at u = 0."""
    if half:
        mask = np.concatenate([mask[::-1], mask])
    closed = ndimage.maximum_filter(np.pad(mask, 2), 3)
    mask = ndimage.minimum_filter(closed, 3)[2:-2, 2:-2]
    core = ndimage.minimum_filter(mask, thin, mode="constant")
    mask = ndimage.maximum_filter(core, thin, mode="constant")
    for value in (True, False):
        parts, _ = ndimage.label(np.pad(mask == value, 1, constant_values=not value))
        sizes = np.bincount(parts.ravel())
        small = (parts > 0) & (sizes[parts] < area)
        mask = np.where(small[1:-1, 1:-1], not value, mask)
    return mask[len(mask) // 2:] if half else mask


def _extrude(shapes, axis: int, a: int, b: int) -> list:
    def point(position, pair):
        values = list(pair)
        values.insert(axis, position)
        return tuple(values)

    pieces = [(point(a, low), point(b, high), None, label) for low, high, label in shapes.rects]
    pieces += [
        (point(a, low), point(b, high), (axis, *signs), label)
        for low, high, signs, label in shapes.triangles]
    return pieces


def _join(pieces: list) -> list:
    """Join boxes with equal cross section, and wedges along their long axis."""
    count = 0
    while count != len(pieces):
        count = len(pieces)
        for axis in range(3):
            rows: dict = {}
            result = []
            for piece in pieces:
                lower, upper, wedge, colour = piece
                if wedge and wedge[0] != axis:
                    result.append(piece)
                    continue
                key = (wedge, colour, *(v for k in range(3) if k != axis
                                        for v in (lower[k], upper[k])))
                rows.setdefault(key, []).append(piece)
            for row in rows.values():
                row.sort(key=lambda p: p[0][axis])
                current = row[0]
                for piece in row[1:]:
                    if piece[0][axis] == current[1][axis]:
                        current = (current[0], piece[1], current[2], current[3])
                    else:
                        result.append(current)
                        current = piece
                result.append(current)
            pieces = result
    return pieces


def _mirror(pieces: list) -> list:
    """Both halves of a ship from the upper one; equal pieces at the middle become one."""
    result = []
    for lower, upper, wedge, colour in pieces:
        image = wedge
        if wedge and wedge[0] != 0:
            image = (wedge[0], -wedge[1], wedge[2])
        if lower[0] == 0 and image == wedge:
            result.append(((-upper[0], *lower[1:]), upper, wedge, colour))
        else:
            result.append((lower, upper, wedge, colour))
            result.append(((-upper[0], *lower[1:]), (-lower[0], *upper[1:]), image, colour))
    return result


def _reflect(pieces: list) -> list:
    """The pieces mirrored in x."""
    result = []
    for lower, upper, wedge, colour in pieces:
        wedge = ramps.flipped(wedge)
        result.append(((-upper[0], *lower[1:]), (-lower[0], *upper[1:]), wedge, colour))
    return result


def _region(piece) -> tuple:
    return tuple(slice(a, b) for a, b in zip(piece[0], piece[1]))


def _cells(piece, centres: bool = False) -> np.ndarray:
    """Which lattice cells of its box a piece touches; with centres, those whose centre it has."""
    lower, upper, wedge, _ = piece
    size = np.array(upper) - np.array(lower)
    cells = np.ones(size, bool)
    if wedge and not ramps.is_corner(wedge):
        axis, *signs = wedge
        u, v = (k for k in range(3) if k != axis)
        # distance of each cell from the solid corner, as shares of the sides
        shares = []
        for k, sign in zip((u, v), signs):
            t = (np.arange(size[k]) + (0.5 if centres else 0)) / size[k]
            if sign < 0:
                t = (np.arange(size[k])[::-1] + (0.5 if centres else 0)) / size[k]
            shape = [1, 1, 1]
            shape[k] = size[k]
            shares.append(t.reshape(shape))
        cells &= shares[0] + shares[1] < 1 - 1e-9
    return cells


def _twins(pieces: list, parts: list) -> list[int]:
    """For every part of a symmetric ship the part that is its mirror image."""
    def key(part, sign):
        return tuple(sorted(
            tuple(sorted((sign * x, y, z) for x, y, z in _vertices(pieces[i]))) for i in part))

    numbers = {key(part, 1): n for n, part in enumerate(parts)}
    return [numbers.get(key(part, -1), n) for n, part in enumerate(parts)]


def _cap(pieces: list, parts: list) -> list | None:
    """Join parts that only meet in a slope: two wedges that make up a box get a common box
    at one end, instead of a bar outside the ship. None if there is no such pair."""
    part_of = {i: n for n, part in enumerate(parts) for i in part}
    halves: dict = {}
    capped: dict = {}
    for i, (lower, upper, wedge, _) in enumerate(pieces):
        if not wedge or upper[wedge[0]] - lower[wedge[0]] < 2:
            continue
        axis, u, v = wedge
        other = halves.get((lower, upper, axis, -u, -v))
        if other is None:
            halves[lower, upper, axis, u, v] = i
        elif part_of[i] != part_of[other] and not {i, other} & set(capped):
            capped[i] = capped[other] = other
    if not capped:
        return None
    result = []
    for i, (lower, upper, wedge, colour) in enumerate(pieces):
        if i not in capped:
            result.append(pieces[i])
            continue
        axis = wedge[0]
        low, high = lower[axis], upper[axis]
        # where the box goes; along x in the mirror image on the other side of the middle
        if axis == 0 and low == -high:
            box, rest = (-1, 1), ((low, -1), (1, high))
        elif axis == 0 and high <= 0:
            box, rest = (high - 1, high), ((low, high - 1),)
        else:
            box, rest = (low, low + 1), ((low + 1, high),)
        along = lambda corner, v: tuple(v if k == axis else c for k, c in enumerate(corner))
        result += [(along(lower, a), along(upper, b), wedge, colour) for a, b in rest if a < b]
        if capped[i] == i:  # one box for both
            result.append((along(lower, box[0]), along(upper, box[1]), None, colour))
    return result


def _volume(piece) -> float:
    lower, upper, wedge, _ = piece
    return math.prod(b - a for a, b in zip(lower, upper)) * (0.5 if wedge else 1)


def _vertices(piece):
    lower, upper, wedge, _ = piece
    corners = [(x, y, z) for x in (lower[0], upper[0]) for y in (lower[1], upper[1])
               for z in (lower[2], upper[2])]
    if not wedge:
        return corners
    if ramps.is_corner(wedge):
        return [tuple((lower, upper)[c > 0][k] for k, c in enumerate(p)) for p in wedge[1]]
    axis, *signs = wedge
    u, v = (k for k in range(3) if k != axis)
    missing = (upper[u] if signs[0] > 0 else lower[u], upper[v] if signs[1] > 0 else lower[v])
    return [c for c in corners if (c[u], c[v]) != missing]


def _components(pieces: list) -> list[list[int]]:
    """Indices of the pieces that hang together by common faces."""
    lower = np.array([p[0] for p in pieces])
    upper = np.array([p[1] for p in pieces])
    shapes: dict = {}

    def shape(i):
        if i not in shapes:
            shapes[i] = (pieces[i][0], pieces[i][1], _vertices(pieces[i]))
        return shapes[i]

    # pairs whose bounds share an area of a face
    near: list[list[int]] = [[] for _ in pieces]
    for first in range(0, len(pieces), 256):
        common = (np.minimum(upper[first:first + 256, None], upper)
                  - np.maximum(lower[first:first + 256, None], lower))
        close = (common >= 0).all(-1) & ((common > 0).sum(-1) >= 2)
        for i, j in zip(*(v.tolist() for v in np.nonzero(close))):
            if i + first != j:
                near[i + first].append(j)

    free = [True] * len(pieces)
    parts = []
    for start in range(len(pieces)):
        if not free[start]:
            continue
        free[start] = False
        part = [start]
        for i in part:
            for other in near[i]:
                if not free[other]:
                    continue
                boxes = not (pieces[i][2] or pieces[other][2])
                if boxes or merge.touches(shape(i), shape(other)):
                    free[other] = False
                    part.append(other)
        parts.append(part)
    return parts


def _mark(piece, offset, free: np.ndarray, touch: np.ndarray) -> None:
    """Take the cells of a piece out of `free` and put the cells behind its faces in `touch`."""
    lower, upper, wedge, _ = piece
    low = np.array(lower) + offset
    size = np.array(upper) - np.array(lower)
    cells = _cells(piece)
    region = tuple(slice(a, a + n) for a, n in zip(low, size))
    free[region] &= ~cells
    for axis in range(3):
        for side in (-1, 1):
            # a wedge has no face on the side of its missing edge
            if wedge and axis != wedge[0]:
                if side == wedge[1 if axis == min(k for k in range(3) if k != wedge[0]) else 2]:
                    continue
            face = [slice(None)] * 3
            face[axis] = slice(0, 1) if side < 0 else slice(int(size[axis]) - 1, int(size[axis]))
            beside = list(region)
            position = low[axis] - 1 if side < 0 else low[axis] + size[axis]
            beside[axis] = slice(position, position + 1)
            touch[tuple(beside)] |= cells[tuple(face)]


def _paths(free: np.ndarray, start: np.ndarray, goal: np.ndarray) -> dict:
    """Shortest chains of free cells from the start cells to the goals, one per goal number.

    Only goals about as near as the nearest one: once it is joined, the others are often
    closer to it than to the start.
    """
    reached = [start]
    seen = start.copy()
    found: dict[int, tuple] = {}  # goal number -> (steps, cell)
    front, last = start, None
    wanted = goal > 0
    while front.any():
        for cell in np.argwhere(front & wanted) if (front & wanted).any() else ():
            cell = tuple(cell.tolist())
            found.setdefault(int(goal[cell]), (len(reached) - 1, cell))
        if found and last is None:
            last = 2 * len(reached) + 2
        if last is not None and len(reached) >= last:
            break
        front = ndimage.binary_dilation(front) & free & ~seen
        seen |= front
        reached.append(front)

    paths = {}
    for number, (steps, cell) in found.items():
        path = [cell]
        for before in reached[:steps][::-1]:
            for axis, side in ((a, s) for a in range(3) for s in (-1, 1)):
                other = list(cell)
                other[axis] += side
                if 0 <= other[axis] < before.shape[axis] and before[tuple(other)]:
                    break
            cell = tuple(other)
            path.append(cell)
        paths[number - 1] = path
    return paths
