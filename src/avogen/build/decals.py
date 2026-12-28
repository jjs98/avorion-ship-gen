"""Small colour fields as thin boxes on top of the flat faces of the plate blocks.

Works on the pieces of plates.py: boxes and wedges on the lattice. A field lies on the faces of
boxes in one plane, one cell away from where the free face ends, and is thinner than a lattice
unit. So it never reaches over an edge, into a wall or into a field around an inner corner.
"""

import numpy as np
from scipy import ndimage

# of the surface samples around a face cell, after smoothing: fewer and the cell is unseen
_SEEN = 0.1
# rare colours would lose every vote against the surface around them
_ACCENT_WEIGHT = 3.0
# share of the cells around that must have the same colour
_CALM = 0.4
# side of the square with the smallest area of a field, as shares of the longest side
_BASE_AREA, _ACCENT_AREA = 0.019, 0.011
_MIN_SIDE = 2  # lattice units
# lattice units between a sample and the face it belongs to, nearest first
_OFFSETS = (0, 1, -1, 2, -2, 3, -3)


def place(
    pieces: list, views: list, colours: int, accents, symmetric: bool,
    units: tuple, thickness: tuple, size: float, limit: int, blockers: list = (),
) -> list:
    """At most `limit` fields as pieces (lower, upper, None, colour); the lower and upper
    bounds across the face are no whole numbers.

    views are (points in lattice units, normals, palette labels) of the surface; a view only
    counts for the faces that the ones before it do not show. units are the sizes of a lattice
    unit per axis, thickness the thickness of a field in lattice units, size the longest side
    of the ship in the measure of units. blockers are further pieces in the way of fields, but
    without fields of their own.
    """
    if limit <= 0 or colours < 2:
        return []
    everything = [*pieces, *blockers]
    low = np.floor(np.min([p[0] for p in everything], 0)).astype(int) - 3
    high = np.ceil(np.max([p[1] for p in everything], 0)).astype(int) + 3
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

    fields = []  # (not an accent, -area, order, pieces)
    for axis in range(3):
        u, v = (k for k in range(3) if k != axis)
        cell = units[u] * units[v]
        smallest = {True: (size * _ACCENT_AREA) ** 2 / cell, False: (size * _BASE_AREA) ** 2 / cell}
        owner = np.moveaxis(host, axis, 0)
        taken = np.moveaxis(blocked, axis, 0)
        for side in (1, -1):
            # two free cells in front, so that fields facing each other never meet
            exposed = (owner >= 0) & ~np.roll(taken, -side, 0) & ~np.roll(taken, -2 * side, 0)
            if not exposed.any():
                continue
            colour_of = _colours(views, colours, accents, exposed, low, axis, side)
            inner = ndimage.binary_erosion(exposed, np.ones((1, 3, 3), bool))
            for colour in accents:
                # few samples hit a small mark: give it a field of a visible size. Only into
                # cells without another colour, or two fields would share them
                grown = ndimage.binary_dilation(colour_of == colour, np.ones((1, 3, 3), bool))
                colour_of[grown & (colour_of <= 0)] = colour
            for colour in range(1, colours):
                like = colour_of == colour
                wanted = like & inner & (owner != colour)
                if not wanted.any():
                    continue
                wanted &= ndimage.uniform_filter(like.astype(np.float32), (1, 3, 3)) > _CALM
                for index in np.flatnonzero(wanted.any((1, 2))):
                    plane = int(index + low[axis]) + (side > 0)
                    mask = wanted[index].copy()
                    half = False  # only the upper x half of a face across the middle
                    if symmetric:
                        # the other half is the mirror image, added below
                        if axis == 0:
                            if plane <= 0:
                                continue
                        else:
                            half = True  # u is x
                            mask[:-low[0]] = False
                    least = smallest[colour in accents]
                    for first, second in _rectangles(mask, least / (2 if half else 1)):
                        a = [first[0] + int(low[u]), second[0] + int(low[v])]
                        b = [first[1] + int(low[u]), second[1] + int(low[v])]
                        mirrored = symmetric and axis == 0
                        if half and a[0] == 0:
                            a[0] = -b[0]  # across the middle: one field
                        elif half:
                            mirrored = True
                        area = (b[0] - a[0]) * (b[1] - a[1])
                        if area < least:
                            continue
                        lower, upper = [0, 0, 0], [0, 0, 0]
                        lower[u], lower[v] = a
                        upper[u], upper[v] = b
                        ends = sorted((plane, plane + side * thickness[axis]))
                        lower[axis], upper[axis] = ends
                        added = [(tuple(lower), tuple(upper), None, colour)]
                        if mirrored:
                            added.append((
                                (-upper[0], *lower[1:]), (-lower[0], *upper[1:]), None, colour))
                        fields.append(
                            (colour not in accents, -area * cell, len(fields), added))

    result = []
    for *_, added in sorted(fields):
        if len(result) + len(added) <= limit:
            result += added
    return result


def _colours(views, colours: int, accents, exposed, low, axis: int, side: int) -> np.ndarray:
    """Colour of every exposed face cell from the samples that face this way, -1 unseen.

    Arrays have the face axis first.
    """
    u, v = (k for k in range(3) if k != axis)
    result = np.full(exposed.shape, -1)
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
        votes = np.zeros((colours, *exposed.shape), np.float32)
        np.add.at(votes, (kind[hit], behind[hit], cells[0][hit], cells[1][hit]), 1)
        for k in range(colours):
            votes[k] = ndimage.gaussian_filter(votes[k], (0, 0.8, 0.8))
        seen = votes.sum(0) > _SEEN
        for k in accents:
            votes[k] *= _ACCENT_WEIGHT
        result = np.where((result < 0) & seen, votes.argmax(0), result)
    return result


def _rectangles(mask: np.ndarray, least: float):
    """Largest rectangles first, as ((u0, u1), (v0, v1)), one cell apart from each other."""
    mask = mask.copy()
    while True:
        rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        if not len(rows):
            return
        u0, v0 = int(rows[0]), int(columns[0])
        area, first, second = _largest(mask[u0:rows[-1] + 1, v0:columns[-1] + 1])
        if area < max(least, _MIN_SIDE ** 2):
            return
        first = (first[0] + u0, first[1] + u0)
        second = (second[0] + v0, second[1] + v0)
        mask[max(first[0] - 1, 0):first[1] + 1, max(second[0] - 1, 0):second[1] + 1] = False
        yield first, second


def _largest(mask: np.ndarray) -> tuple:
    """(area, (u0, u1), (v0, v1)) of the largest rectangle of set cells with sides of at
    least _MIN_SIDE."""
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
                if tall * width > best[0] and min(tall, width) >= _MIN_SIDE:
                    best = tall * width, (u + 1 - tall, u + 1), (start, column)
            if height:
                stack.append((start, height))
    return best
