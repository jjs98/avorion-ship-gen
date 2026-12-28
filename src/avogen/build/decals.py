"""Colour fields as thin boxes on top of the flat faces of the plate blocks.

Works on the pieces of plates.py: boxes and wedges on the lattice. A field lies on the faces of
boxes in one plane and is thinner than a lattice unit. It is placed only where it brings the
faces closer to the images, and the most useful fields come first. Of two fields that would
meet, as around an inner corner, only the more useful one is placed.
"""

import numpy as np
from scipy import ndimage

from avogen.build.colors import _lab, accent_of

# cells are decided in squares of this side, which lie on a fixed raster: what a slightly
# different view shifts by a fraction of a cell then stays where it was
_BLOCK = 2
# smoothing of the samples over these squares of a face
_BLUR = 0.8
# entries (a head-on look counts 1) per face cell: fewer and a square is unseen
_SEEN = 0.5
# share of the entries of a square that must be of an accent, so that it becomes one
_ACCENT_SHARE = 0.35
# a square gets another colour than its box only if that is this much closer (CIELAB),
# without and with fine detail
_MARGIN = {False: 6.0, True: 4.0}
# what a field must be worth: cells times the gain in them, without and with fine detail
_WORTH = {False: 40.0, True: 24.0}
# smoothing of the accent samples over the cells
_ACCENT_BLUR = 0.6
# what a cell of an accent is worth
_ACCENT_GAIN = 25.0
# least cells of a field
_CELLS = 3
# shortest side of a field in cells that is not of an accent
_SIDE = 2
# a region that fills this much of its bounding rectangle becomes that rectangle
_FULL = 0.85
# lattice units between a sample and the face it belongs to, nearest first
_OFFSETS = (0, 1, -1, 2, -2, 3, -3)


def place(
    pieces: list, views: list, palette: list, accents, symmetric: bool, units: tuple,
    thickness: tuple, fine: bool, limit: int, blockers: list = (),
) -> list:
    """At most `limit` fields as pieces (lower, upper, None, colour), the most useful first;
    the lower and upper bounds across the face are no whole numbers.

    views are (points in lattice units, normals, colours, weights) of the surface; a view only
    counts for the faces that the ones before it do not show. palette holds the colours, units
    are the sizes of a lattice unit per axis, thickness the thickness of a field in lattice
    units. blockers are further pieces in the way of fields, but without fields of their own.

    On a symmetric ship equal marks of both sides give equal fields, and each side keeps what
    only it shows.
    """
    if limit <= 0 or len(palette) < 2:
        return []
    everything = [*pieces, *blockers]
    # on a multiple of the squares, so that these stay where they are
    low = np.floor(np.min([p[0] for p in everything], 0)).astype(int) - 3
    low -= low % _BLOCK
    high = np.ceil(np.max([p[1] for p in everything], 0)).astype(int) + 3
    high += -high % _BLOCK
    if symmetric:  # so that flipping the arrays in x is the mirror image
        high[0] = max(high[0], -low[0])
        low[0] = -high[0]
    # host: colour of the box in a cell, -1 none; blocked: anything at all is there
    host = np.full(high - low, -1, np.int8)
    blocked = np.zeros(host.shape, bool)
    for lower, upper, wedge, colour in pieces:
        region = tuple(slice(a, b) for a, b in zip(lower - low, upper - low))
        blocked[region] = True
        if not wedge:
            host[region] = colour
    for lower, upper, _, _ in blockers:  # fields have bounds between the cells
        blocked[tuple(
            slice(a, b) for a, b in zip(np.floor(lower).astype(int) - low,
                                        np.ceil(upper).astype(int) - low))] = True

    paints = _lab(np.array(palette, float))
    marks = [palette[k] for k in accents]
    views = [(points, normals, _channels(colours, marks) * weights[:, None], weights)
             for points, normals, colours, weights in views if len(points)]
    sides = [(axis, side) for axis in range(3) for side in (1, -1)]
    owners, takens, exposed = {}, {}, {}
    for axis, side in sides:
        owners[axis] = np.moveaxis(host, axis, 0)
        takens[axis] = np.moveaxis(blocked, axis, 0)
        # two free cells in front, so that fields facing each other never meet
        exposed[axis, side] = ((owners[axis] >= 0) & ~np.roll(takens[axis], -side, 0)
                               & ~np.roll(takens[axis], -2 * side, 0))
    sums = {key: _sums(views, 3 + len(accents) + 1, faces, low, *key)
            for key, faces in exposed.items()}

    fields = []  # (-worth, order, pieces)
    for axis, side in sides:
        faces = exposed[axis, side]
        if not faces.any():
            continue
        u, v = (k for k in range(3) if k != axis)
        owner = owners[axis]

        def decide(total, where=faces):
            return _decide(total, where, owner, paints, accents, fine)

        label, gain = decide(sums[axis, side])
        mirrored = np.zeros(faces.shape, bool)
        if symmetric:
            # the samples of the mirrored faces, at the places of these
            def flipped(side, axis=axis):
                grid = sums[axis, -side if axis == 0 else side]
                return grid[:, ::-1] if axis == 0 else grid[:, :, ::-1]

            theirs = decide(flipped(side))[0]
            unlike = ((label != theirs) & (sums[axis, side][-1] > 0)
                      & (flipped(side)[-1] > 0))
            # single cells are noise; what touches a larger difference belongs to it
            differ = ndimage.binary_propagation(
                ndimage.binary_opening(unlike, np.ones((1, 2, 2), bool)),
                structure=ndimage.generate_binary_structure(2, 2)[None], mask=unlike)
            shared, both = decide(sums[axis, side] + flipped(side))
            label = np.where(differ, label, shared)
            gain = np.where(differ, gain, both)
            flip = (slice(None, None, -1),) if axis == 0 else (slice(None), slice(None, None, -1))
            mirrored = faces & (label == label[flip]) if axis else faces & ~differ
        for index in np.flatnonzero((label >= 0).any((1, 2))):
            plane = int(index + low[axis]) + (side > 0)
            for colour in np.unique(label[index][label[index] >= 0]):
                mask = _closed(label[index] == colour, faces[index] & (label[index] < 0))
                # (cells, whether the field has a mirror image)
                groups = [(mask & ~mirrored[index], False)]
                pair = mask & mirrored[index]
                if axis == 0:
                    if plane > 0:
                        groups.append((pair, True))
                else:
                    pair[:-low[0]] = False  # u is x: only the upper half
                    groups.append((pair, True))
                for cells, twin in groups:
                    for first, second in _rectangles(cells, 1 if colour in accents else _SIDE):
                        a = [first[0] + int(low[u]), second[0] + int(low[v])]
                        b = [first[1] + int(low[u]), second[1] + int(low[v])]
                        double = twin
                        if twin and axis != 0 and a[0] == 0:
                            a[0], double = -b[0], False  # across the middle: one field
                        area = (b[0] - a[0]) * (b[1] - a[1])
                        if area < _CELLS or min(b[0] - a[0], b[1] - a[1]) < 1:
                            continue
                        worth = float(gain[index][first[0]:first[1], second[0]:second[1]].sum())
                        if worth < _WORTH[fine]:
                            continue
                        lower, upper = [0, 0, 0], [0, 0, 0]
                        lower[u], lower[v] = a
                        upper[u], upper[v] = b
                        lower[axis], upper[axis] = sorted((plane, plane + side * thickness[axis]))
                        added = [(tuple(lower), tuple(upper), None, int(colour))]
                        if double:
                            added.append((
                                (-upper[0], *lower[1:]), (-lower[0], *upper[1:]), None,
                                int(colour)))
                        fields.append((-worth * units[u] * units[v], len(fields), added))

    result = []
    lows, highs = np.empty((limit, 3)), np.empty((limit, 3))
    for *_, added in sorted(fields):
        count = len(result)
        if count + len(added) > limit:
            continue
        if any((np.minimum(highs[:count], piece[1]) - np.maximum(lows[:count], piece[0])
                > 1e-9).all(1).any() for piece in added):
            continue
        for number, piece in enumerate(added, count):
            lows[number], highs[number] = piece[:2]
        result += added
    return result


def _channels(colours: np.ndarray, marks: list) -> np.ndarray:
    """Per sample: its colour (CIELAB), whether it is of each accent, and 1."""
    result = np.zeros((len(colours), 3 + len(marks) + 1), np.float32)
    result[:, :3] = _lab(colours)
    mark = accent_of(colours, marks)
    for n in range(len(marks)):
        result[:, 3 + n] = mark == n
    result[:, -1] = 1
    return result


def _sums(views, channels: int, exposed, low, axis: int, side: int) -> np.ndarray:
    """The weighted channels (channel, face axis, u, v) of the samples that face this way,
    summed up per exposed face cell."""
    u, v = (k for k in range(3) if k != axis)
    result = np.zeros((channels, *exposed.shape), np.float32)
    done = np.zeros(exposed.shape, bool)
    for points, normals, values, _ in views:
        facing = np.flatnonzero(normals[:, axis] * side > 0.55)
        at = points[facing] - low
        cells = [np.clip(np.floor(at[:, k]).astype(int), 0, exposed.shape[n] - 1)
                 for n, k in ((1, u), (2, v))]
        # the cell behind the nearest exposed face
        nearest = np.round(at[:, axis]).astype(int) - (side > 0)
        behind = np.full(len(at), -1)
        for offset in _OFFSETS:
            index = np.clip(nearest + offset, 0, len(exposed) - 1)
            found = (behind < 0) & exposed[index, cells[0], cells[1]]
            behind[found] = index[found]
        hit = (behind >= 0)
        hit[hit] = ~done[behind[hit], cells[0][hit], cells[1][hit]]
        flat = np.ravel_multi_index(
            (behind[hit], cells[0][hit], cells[1][hit]), exposed.shape)
        for k in range(channels):
            result[k] += np.bincount(
                flat, values[facing[hit], k], exposed.size).reshape(exposed.shape)
        done |= result[-1] > 0
    return result


def _decide(sums, faces, owner, paints: np.ndarray, accents, fine: bool) -> tuple:
    """(colour of a field per face cell or -1, what it is worth there)."""
    label = np.full(faces.shape, -1)
    gain = np.zeros(faces.shape, np.float32)
    planes = np.flatnonzero(faces.any((1, 2)))
    if not len(planes):
        return label, gain
    where = faces[planes]
    smooth = np.array([
        ndimage.gaussian_filter(_squares(np.where(where, channel[planes], 0)), (0, _BLUR, _BLUR))
        for channel in sums])
    spread = ndimage.gaussian_filter(_squares(where.astype(np.float32)), (0, _BLUR, _BLUR))
    total = smooth[-1]
    smooth = np.array([_cells(channel, where.shape) for channel in smooth])
    total, spread = _cells(total, where.shape), _cells(spread, where.shape)
    seen = where & (total > _SEEN * spread)
    cells = smooth[:, seen] / total[seen]
    hosts = owner[planes][seen]
    # the distance of the mean colour, not the mean distance of the samples: a texture of black
    # and grey reads as dark grey, while most of its samples are closer to black
    error = np.stack([np.linalg.norm(cells[:3] - paint[:, None], axis=0) for paint in paints])
    owned = error.copy()
    error[list(accents)] = np.inf  # accents are chosen by their hue
    best = error.argmin(0)
    at = np.arange(len(best))
    better = owned[hosts, at] - error[best, at]
    better = np.where(np.isin(hosts, accents), np.inf, better)
    chosen = np.where((better >= _MARGIN[fine]) & (best != hosts), best, -1)
    worth = np.where(chosen >= 0, np.minimum(better, 60), 0)
    if len(accents):
        close = np.array([
            ndimage.gaussian_filter(np.where(where, channel[planes], 0), (0, _ACCENT_BLUR, _ACCENT_BLUR))
            for channel in sums[3:]])
        shares = close[:-1, seen] / np.maximum(close[-1, seen], 1e-9)
        mark = shares.argmax(0)
        strong = shares[mark, at] >= _ACCENT_SHARE
        colour = np.array(accents)[mark]
        chosen = np.where(strong, np.where(colour == hosts, -1, colour), chosen)
        worth = np.where(strong, np.where(colour == hosts, 0, _ACCENT_GAIN), worth)
        # a box of an accent keeps it
        keeps = np.isin(hosts, accents) & ~strong
        chosen, worth = np.where(keeps, -1, chosen), np.where(keeps, 0, worth)
    found, value = np.full(seen.shape, -1), np.zeros(seen.shape, np.float32)
    found[seen], value[seen] = chosen, worth
    label[planes], gain[planes] = found, value
    return label, gain


def _squares(values: np.ndarray) -> np.ndarray:
    """Sums over squares of _BLOCK cells in the last two axes."""
    pad = [(0, 0)] + [(0, -n % _BLOCK) for n in values.shape[1:]]
    values = np.pad(values, pad)
    planes, u, v = values.shape
    return values.reshape(planes, u // _BLOCK, _BLOCK, v // _BLOCK, _BLOCK).sum((2, 4))


def _cells(values: np.ndarray, shape: tuple) -> np.ndarray:
    """The squares spread over their cells again."""
    return values.repeat(_BLOCK, 1).repeat(_BLOCK, 2)[:, :shape[1], :shape[2]]


def _closed(mask: np.ndarray, free: np.ndarray) -> np.ndarray:
    """With small holes filled: free cells that are mostly surrounded by the mask, and the
    missing corners of near rectangles."""
    around = ndimage.uniform_filter(mask.astype(np.float32), 3, mode="constant") * 9
    mask = mask | (free & (around > 5.5))
    # nearly a rectangle: one field instead of several
    parts, _ = ndimage.label(mask)
    for number, box in enumerate(ndimage.find_objects(parts), 1):
        if (parts[box] == number).mean() >= _FULL and (mask | free)[box].all():
            mask[box] = True
    return mask


def _rectangles(mask: np.ndarray, side: int):
    """Rectangles ((u0, u1), (v0, v1)) of set cells with sides of at least side, without
    overlap, largest first within every connected region."""
    parts, _ = ndimage.label(mask)
    for number, box in enumerate(ndimage.find_objects(parts), 1):
        left = parts[box] == number
        while left.any():
            area, first, second = _largest(left, side)
            if not area:
                break
            left[first[0]:first[1], second[0]:second[1]] = False
            yield (
                (first[0] + box[0].start, first[1] + box[0].start),
                (second[0] + box[1].start, second[1] + box[1].start))


def _largest(mask: np.ndarray, side: int) -> tuple:
    """(area, (u0, u1), (v0, v1)) of the largest rectangle of set cells with sides of at
    least side."""
    best = 0, (0, 0), (0, 0)
    heights = [0] * mask.shape[1]
    for u, row in enumerate(mask.tolist()):
        heights = [h + 1 if cell else 0 for h, cell in zip(heights, row)]
        stack: list[tuple[int, int]] = []  # (first column, height), rising
        for column, height in enumerate([*heights, 0]):
            start = column
            while stack and stack[-1][1] >= height:
                start, tall = stack.pop()
                width = column - start
                if tall * width > best[0] and min(tall, width) >= side:
                    best = tall * width, (u + 1 - tall, u + 1), (start, column)
            if height:
                stack.append((start, height))
    return best
