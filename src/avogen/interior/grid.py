"""The hull on a grid of its own block faces: depth, block growth, cutting and joining."""

import itertools

import numpy as np
from scipy import ndimage

# coordinates closer than this are the same face
_SAME = 1e-4


class Grid:
    """Cells between all faces of the blocks, mirrored in x and at most `step` wide."""

    def __init__(self, blocks: list, step: float):
        self.lines = []
        for axis in range(3):
            values = [v for b in blocks for v in (b.lower[axis], b.upper[axis])]
            if axis == 0:
                values += [-v for v in values] + [0.0]
            self.lines.append(_lines(values, step, mirrored=axis == 0))
        self.widths = [np.diff(line) for line in self.lines]
        self.shape = tuple(len(w) for w in self.widths)

    def index(self, axis: int, value: float) -> int:
        """Number of the grid line at a block face."""
        line = self.lines[axis]
        i = int(np.searchsorted(line, value))
        if i and (i == len(line) or value - line[i - 1] < line[i] - value):
            i -= 1
        return i

    def region(self, lower, upper) -> tuple:
        return tuple(slice(self.index(a, lower[a]), self.index(a, upper[a])) for a in range(3))

    def volumes(self) -> np.ndarray:
        x, y, z = self.widths
        return x[:, None, None] * y[None, :, None] * z[None, None, :]

    def bounds(self, box) -> tuple[tuple, tuple]:
        """(lower, upper) coordinates of a box of cell indices."""
        return tuple(tuple(float(self.lines[a][box[side][a]]) for a in range(3)) for side in (0, 1))


def _lines(values: list, step: float, mirrored: bool) -> np.ndarray:
    if mirrored:
        positive = _lines([abs(v) for v in values], step, False)
        return np.concatenate([-positive[:0:-1], positive])
    faces = []
    for value in sorted(values):
        if not faces or value - faces[-1] > _SAME:
            faces.append(value)
    lines = faces[:1]
    for value in faces[1:]:
        parts = int(np.ceil((value - lines[-1]) / step - 1e-9))
        lines += np.linspace(lines[-1], value, max(parts, 1) + 1)[1:-1].tolist() + [value]
    return np.array(lines)


def eroded(grid: Grid, full: np.ndarray, distance: float, open_side: tuple | None = None) -> np.ndarray:
    """Cells with nothing but full cells within `distance` along all axes, a box around them.

    open_side = (axis, direction) is not looked at.
    """
    result = full
    for axis in range(3):
        line = grid.lines[axis]
        low = np.full(len(line) - 1, distance)
        high = np.full(len(line) - 1, distance)
        if open_side and open_side[0] == axis:
            (high if open_side[1] > 0 else low)[:] = 0
        first = np.searchsorted(line, line[:-1] - low + _SAME, "right") - 1
        last = np.searchsorted(line, line[1:] + high - _SAME, "left")
        # beyond the grid is empty
        outside = (line[:-1] - low < line[0] - _SAME) | (line[1:] + high > line[-1] + _SAME)
        first, last = np.clip(first, 0, len(line) - 1), np.clip(last, 0, len(line) - 1)
        missing = np.moveaxis(~result, axis, 0)
        total = np.zeros((len(missing) + 1, *missing.shape[1:]), np.int32)
        np.cumsum(missing, 0, out=total[1:])
        found = (total[last] - total[first] == 0) & ~outside.reshape(-1, 1, 1)
        result = np.moveaxis(found, 0, axis) & result
    return result


def thickness(grid: Grid, full: np.ndarray) -> np.ndarray:
    """Per cell the shortest of the three straight runs of full cells through it."""
    result = np.full(full.shape, np.inf)
    for axis in range(3):
        cells = np.moveaxis(full, axis, 0)
        widths = grid.widths[axis]
        forward, backward = np.zeros(cells.shape), np.zeros(cells.shape)
        for run, order in ((forward, range(len(widths))), (backward, range(len(widths) - 1, -1, -1))):
            length = np.zeros(cells.shape[1:])
            for i in order:
                length = np.where(cells[i], length + widths[i], 0)
                run[i] = length
        total = forward + backward - widths.reshape(-1, 1, 1)
        result = np.minimum(result, np.moveaxis(np.where(cells, total, 0), 0, axis))
    return result


def grow(grid: Grid, free: np.ndarray, seed: tuple, target: float) -> tuple | None:
    """A box of free cells around the seed with about the target volume, as cube-like as it
    can be: (lower, upper) cell indices."""
    if not free[seed]:
        return None
    lower, upper = list(seed), [i + 1 for i in seed]
    size = [float(grid.widths[a][seed[a]]) for a in range(3)]
    blocked = set()
    while size[0] * size[1] * size[2] < target and len(blocked) < 6:
        # the side of the shortest edge that can still grow
        axis, side = min(
            (key for key in itertools.product(range(3), (1, -1)) if key not in blocked),
            key=lambda key: (size[key[0]], -key[1]))
        layer = upper[axis] if side > 0 else lower[axis] - 1
        if not 0 <= layer < free.shape[axis]:
            blocked.add((axis, side))
            continue
        region = [slice(a, b) for a, b in zip(lower, upper)]
        region[axis] = layer
        if not free[tuple(region)].all():
            blocked.add((axis, side))
            continue
        width = float(grid.widths[axis][layer])
        volume = size[0] * size[1] * size[2]
        if volume * (size[axis] + width) / size[axis] > 1.3 * target:
            blocked.add((axis, side))
            continue
        size[axis] += width
        if side > 0:
            upper[axis] += 1
        else:
            lower[axis] -= 1
    return tuple(lower), tuple(upper)


def largest_boxes(volumes: np.ndarray, mask: np.ndarray, count: int, least: float) -> list:
    """Up to `count` disjoint large boxes (lower, upper) of set cells, the largest first."""
    free = mask.copy()
    boxes = []
    while len(boxes) < count and free.any():
        depth = ndimage.distance_transform_cdt(np.pad(free, 1), "chessboard")[1:-1, 1:-1, 1:-1]
        cells = np.argwhere(free)
        cells = cells[np.argsort(-depth[free], kind="stable")]
        seeds = []
        for cell in cells[:: max(len(cells) // 600, 1)]:
            if all(np.abs(cell - other).max() > 5 for other in seeds):
                seeds.append(cell)
                if len(seeds) == 24:
                    break
        volume, box = max(
            (float(volumes[_slices(box)].sum()), box)
            for seed in seeds for way in ((0, 2, 1), (2, 0, 1), (1, 2, 0))
            for box in [_extend(tuple(seed.tolist()), free, way)])
        if volume < least:
            break
        free[_slices(box)] = False
        boxes.append(box)
    return boxes


def subtract(box: tuple, cutters: list) -> list:
    """What is left of a box (lower, upper) without the cutters, as boxes."""
    pieces = [box]
    for cut_low, cut_up in cutters:
        rest = []
        for lower, upper in pieces:
            if any(upper[a] <= cut_low[a] or lower[a] >= cut_up[a] for a in range(3)):
                rest.append((lower, upper))
                continue
            low, up = list(lower), list(upper)
            # whole layers first along z and x, which keeps long pieces
            for axis in (1, 0, 2):
                if low[axis] < cut_low[axis]:
                    rest.append((tuple(low), (*up[:axis], cut_low[axis], *up[axis + 1:])))
                    low[axis] = cut_low[axis]
                if up[axis] > cut_up[axis]:
                    rest.append(((*low[:axis], cut_up[axis], *low[axis + 1:]), tuple(up)))
                    up[axis] = cut_up[axis]
        pieces = rest
    return pieces


def join(pieces: list) -> list:
    """Join pieces (lower, upper, kind, colour) of one kind that share a whole face.

    A colour of -1 (not visible) goes with any other.
    """
    while True:
        before = len(pieces)
        for axis in (0, 2, 1):
            a, b = (k for k in range(3) if k != axis)
            key = lambda p, at: (p[2], p[0][a], p[1][a], p[0][b], p[1][b], at)
            pieces = sorted(pieces, key=lambda p: (p[0][axis], p[0], p[1]))
            starts = {key(p, p[0][axis]): i for i, p in enumerate(pieces)}
            used, joined = set(), []
            for i, piece in enumerate(pieces):
                if i in used:
                    continue
                lower, upper, kind, colour = piece
                while True:
                    j = starts.get(key(piece, upper[axis]))
                    if j is None or j in used or -1 not in (colour, pieces[j][3]) and pieces[j][3] != colour:
                        break
                    used.add(j)
                    upper = pieces[j][1]
                    colour = max(colour, pieces[j][3])
                joined.append((lower, upper, kind, colour))
            pieces = joined
        if len(pieces) == before:
            return pieces


def _slices(box) -> tuple:
    return tuple(slice(a, b) for a, b in zip(*box))


def _extend(seed: tuple, allowed: np.ndarray, way: tuple) -> tuple:
    """The box from the seed, extended as far as possible along the axes in turn."""
    lower, upper = list(seed), [i + 1 for i in seed]
    for axis in way:
        region = [slice(a, b) for a, b in zip(lower, upper)]
        region[axis] = slice(None)
        good = allowed[tuple(region)].all(tuple(a for a in range(3) if a != axis))
        before, after = good[:lower[axis]][::-1], good[upper[axis]:]
        lower[axis] -= len(before) if before.all() else int(before.argmin())
        upper[axis] += len(after) if after.all() else int(after.argmin())
    return tuple(lower), tuple(upper)
