"""Colour fields as thin boxes on top of the flat faces of the plate blocks.

Works on the pieces of plates.py: boxes and wedges on the lattice. A field lies on the faces of
boxes in one plane and is thinner than a lattice unit. Of two fields that would meet, as around
an inner corner, only the more important one is placed.
"""

import numpy as np
from scipy import ndimage

from avogen.build.colors import _lab

# of the surface samples around a face cell, after smoothing: fewer and the cell is unseen
_SEEN = 0.1
# rare colours would lose every vote against the surface around them
_ACCENT_WEIGHT = 2.0
# accents are more important than their area says
_ACCENT_RANK = 5.0
# smoothing of the votes over the cells of a face
_BLUR = 0.5
# shortest side of a field in cells without fine detail; accents may be thinner
_SIDE = 2
# lattice units between a sample and the face it belongs to, nearest first
_OFFSETS = (0, 1, -1, 2, -2, 3, -3)


def place(
    pieces: list, views: list, palette: list, accents, symmetric: bool, units: tuple,
    thickness: tuple, fine: bool, limit: int, blockers: list = (),
) -> list:
    """At most `limit` fields as pieces (lower, upper, None, colour), the most important first;
    the lower and upper bounds across the face are no whole numbers.

    views are (points in lattice units, normals, palette labels) of the surface; a view only
    counts for the faces that the ones before it do not show. palette holds the colours, units
    are the sizes of a lattice unit per axis, thickness the thickness of a field in lattice
    units. blockers are further pieces in the way of fields, but without fields of their own.

    On a symmetric ship equal marks of both sides give equal fields, and each side keeps what
    only it shows.
    """
    if limit <= 0 or len(palette) < 2:
        return []
    everything = [*pieces, *blockers]
    low = np.floor(np.min([p[0] for p in everything], 0)).astype(int) - 3
    high = np.ceil(np.max([p[1] for p in everything], 0)).astype(int) + 3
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

    lab = _lab(np.array(palette, float))
    apart = np.linalg.norm(lab[:, None] - lab, axis=-1)
    fields = []  # (-importance, order, pieces)
    sides = [(axis, side) for axis in range(3) for side in (1, -1)]
    owners, takens, exposed = {}, {}, {}
    for axis, side in sides:
        owners[axis] = np.moveaxis(host, axis, 0)
        takens[axis] = np.moveaxis(blocked, axis, 0)
        # two free cells in front, so that fields facing each other never meet
        exposed[axis, side] = ((owners[axis] >= 0) & ~np.roll(takens[axis], -side, 0)
                               & ~np.roll(takens[axis], -2 * side, 0))
    votes = {
        key: _votes(views, len(palette), accents, faces, low, *key)
        for key, faces in exposed.items()}

    for axis, side in sides:
        faces = exposed[axis, side]
        if not faces.any():
            continue
        u, v = (k for k in range(3) if k != axis)
        cell = units[u] * units[v]
        own = votes[axis, side]
        label = _labels(own, faces)
        mirrored = np.zeros(faces.shape, bool)
        if symmetric:
            # the votes of the mirrored faces, at the places of these
            other = _mirrored(votes, axis, side)
            theirs = _labels(other, faces)
            differ = (label >= 0) & (theirs >= 0) & (label != theirs)
            differ = ndimage.binary_opening(differ, np.ones((1, 2, 2), bool))
            shared = _labels(own + other, faces)
            label = np.where(differ, label, shared)
            # the same for the mirrored faces, to see where both sides get the same field
            if axis == 0:
                opposite = exposed[axis, -side]
                their = _labels(votes[axis, -side], opposite)
                both = _labels(votes[axis, -side] + _mirrored(votes, axis, -side), opposite)
                mirrored = faces & (label == np.where(differ[::-1], their, both)[::-1])
            else:
                mirrored = faces & (label == label[:, ::-1])
        usable = faces & (label >= 0) & (label != owners[axis])
        for index in np.flatnonzero(usable.any((1, 2))):
            plane = int(index + low[axis]) + (side > 0)
            for colour in np.unique(label[index][usable[index]]):
                mask = usable[index] & (label[index] == colour)
                # no teeth along a border between plates, which runs between these cells
                host_of = faces[index] & (owners[axis][index] == colour)
                mask &= ~ndimage.binary_dilation(host_of, np.ones((3, 3), bool))
                if not mask.any():
                    continue
                accent = colour in accents
                shortest = 1 if fine or accent else _SIDE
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
                    for first, second in _rectangles(cells, shortest):
                        a = [first[0] + int(low[u]), second[0] + int(low[v])]
                        b = [first[1] + int(low[u]), second[1] + int(low[v])]
                        double = twin
                        if twin and axis != 0 and a[0] == 0:
                            a[0], double = -b[0], False  # across the middle: one field
                        area = (b[0] - a[0]) * (b[1] - a[1])
                        lower, upper = [0, 0, 0], [0, 0, 0]
                        lower[u], lower[v] = a
                        upper[u], upper[v] = b
                        lower[axis], upper[axis] = sorted((plane, plane + side * thickness[axis]))
                        added = [(tuple(lower), tuple(upper), None, int(colour))]
                        if double:
                            added.append((
                                (-upper[0], *lower[1:]), (-lower[0], *upper[1:]), None,
                                int(colour)))
                        under = np.bincount(
                            owners[axis][index][first[0]:first[1], second[0]:second[1]].ravel(),
                            minlength=1).argmax()
                        rank = area * cell * apart[colour, under] * (_ACCENT_RANK if accent else 1)
                        fields.append((-float(rank), len(fields), added))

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


def _mirrored(votes, axis: int, side: int) -> np.ndarray:
    """The votes of the faces that are the mirror images in x of these, at the places of these."""
    return votes[0, -side][:, ::-1] if axis == 0 else votes[axis, side][:, :, ::-1]


def _labels(votes: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The colour with the most votes of every face cell, -1 unseen."""
    found = votes[:, faces]  # few of all cells: much faster
    label = np.full(faces.shape, -1)
    label[faces] = np.where(found.sum(0) > _SEEN, found.argmax(0), -1)
    return label


def _votes(views, colours: int, accents, exposed, low, axis: int, side: int) -> np.ndarray:
    """Votes (colour, face axis, u, v) of the samples that face this way for the exposed face
    cells."""
    u, v = (k for k in range(3) if k != axis)
    result = np.zeros((colours, *exposed.shape), np.float32)
    done = np.zeros(exposed.shape, bool)
    for points, normals, labels in views:
        facing = normals[:, axis] * side > 0.55
        at = points[facing] - low
        kind = labels[facing]
        cells = [np.clip(np.floor(at[:, k]).astype(int), 0, exposed.shape[n] - 1)
                 for n, k in ((1, u), (2, v))]
        # the cell behind the nearest exposed face
        nearest = np.round(at[:, axis]).astype(int) - (side > 0)
        behind = np.full(len(at), -1)
        for offset in _OFFSETS:
            index = np.clip(nearest + offset, 0, len(exposed) - 1)
            found = (behind < 0) & exposed[index, cells[0], cells[1]]
            behind[found] = index[found]
        hit = behind >= 0
        counts = np.bincount(
            np.ravel_multi_index(
                (kind[hit], behind[hit], cells[0][hit], cells[1][hit]), result.shape),
            minlength=result.size).astype(np.float32).reshape(result.shape)
        for k in np.flatnonzero(counts.any((1, 2, 3))):
            counts[k] = ndimage.gaussian_filter(counts[k], (0, _BLUR, _BLUR))
        for k in accents:
            counts[k] *= _ACCENT_WEIGHT
        counts = np.where(done, 0, counts)
        done |= counts.sum(0) > _SEEN
        result += counts
    return result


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
