"""Round parts along the ship, such as nacelles, as prisms with twelve sides.

Plates (see plates.py) are too coarse for the curve of a slim tube: it would become a box. So
tubes are found in the raster by their cross sections, left out of the plates, and built from
boxes and wedges along the ship. Where the hull meets a tube, its corner is a box, so that
no gap is left.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

# a cross section is round if it is this much like the ellipse of its bounds, and no wider than
# this many times its height (or the other way round)
_ROUND, _OBLONG = 0.92, 1.7
# shares of the longest side of the ship: distance of the cross sections that are looked at, and
# the largest one: larger parts are well done by the plates
_STEP, _MOST = 0.006, 0.16
# a tube is at least this many times as long as wide, and so much of it is clearly round
_LONG, _CLEAR = 2.0, 0.5
# cross sections of the same tube overlap by this much
_SAME = 0.65
# a tube goes on inside a part it touches while it is filled and this much around it is free
_FILLED, _FREE = 0.95, 0.45
# at its ends a tube may be less round: this much of it is still there, and nothing further than
# this share of its width beside it
_LEFT, _BESIDE = 0.3, 0.1
# smallest width in lattice units, and the one from which on it gets twelve sides, not eight
_LEAST, _TWELVE = 4, 8
# where the corners of the polygon are, as shares of the width: the end of the flat side, and
# the one between two flat sides (with twelve sides)
_FLAT, _INSET, _EIGHT = 0.366, 0.134, 0.293
# a corner that is this full belongs to a part that meets the tube there
_JOINED = 0.85
# what a further segment along the tube has to gain, in lattice units, and its least length
_SEGMENT, _SHORTEST = 5.0, 2


@dataclass
class Tube:
    """Bounds (x0, x1, y0, y1) of the cross sections at places along z, in raster steps. x0 is
    negative if the tube is in the middle of a symmetric ship."""

    places: np.ndarray
    bounds: np.ndarray


@dataclass
class Segment:
    """A part of a tube with the same cross section, on the lattice."""

    x: tuple[int, int]
    y: tuple[int, int]
    z: tuple[int, int]


def find(solid: np.ndarray, symmetric: bool) -> list[Tube]:
    """solid: share of every cell inside the ship; only the half from x = 0 on if symmetric."""
    size = max(solid.shape)
    step = max(1, round(size * _STEP))
    middle = solid.shape[0] if symmetric else 0

    def section(at):
        half = solid[:, :, at] > 0.5
        return np.concatenate([half[::-1], half]) if symmetric else half

    places = list(range(step // 2, solid.shape[2], step))
    sections = [section(at) for at in places]
    chains: list[dict] = []
    for number, cells in enumerate(sections):
        for bounds in _round_parts(cells, _MOST * size):
            if symmetric and bounds[1] <= middle:
                continue  # the image of another one
            chain = next((c for c in chains if number - 1 in c
                          and _alike(c[number - 1], bounds) > _SAME), None)
            if chain is None:
                chains.append({number: bounds})
            else:
                chain[number] = bounds
    chains.sort(key=len, reverse=True)
    result = []
    while chains:
        chain = chains.pop(0)
        if len(chain) < 3:
            break
        clear = len(chain) + sum(_extend(chain, way, sections, chains) for way in (-1, 1))
        numbers = sorted(chain)
        bounds = np.array([chain[n] for n in numbers], float)
        width = np.median(np.maximum(bounds[:, 1] - bounds[:, 0], bounds[:, 3] - bounds[:, 2]))
        if len(numbers) * step < _LONG * width or clear < _CLEAR * len(numbers):
            continue
        bounds[:, :2] -= middle
        if symmetric:  # in the middle: the same on both sides
            central = bounds[:, 0] < 0
            if central.any() and not central.all():
                continue
            if central.all():
                bounds[:, 0] = -bounds[:, 1]
        result.append(Tube(np.array([places[n] + 0.5 for n in numbers]), bounds))
    return result


def _round_parts(cells: np.ndarray, most: float) -> list[tuple]:
    labels, _ = ndimage.label(cells)
    found = []
    for number, (across, up) in enumerate(ndimage.find_objects(labels), 1):
        width, height = across.stop - across.start, up.stop - up.start
        if min(width, height) < 6 or max(width, height) > min(
                most, _OBLONG * min(width, height)):
            continue
        part = labels[across, up] == number
        ellipse = _ellipse(part.shape, (0, width, 0, height))
        if (part & ellipse).sum() >= _ROUND * (part | ellipse).sum():
            found.append((across.start, across.stop, up.start, up.stop))
    return found


def _ellipse(shape, bounds, scale: float = 1.0) -> np.ndarray:
    x0, x1, y0, y1 = bounds
    x, y = np.ogrid[:shape[0], :shape[1]]
    return (((2 * x + 1 - x0 - x1) / (x1 - x0)) ** 2
            + ((2 * y + 1 - y0 - y1) / (y1 - y0)) ** 2) <= scale ** 2


def _alike(first, second) -> float:
    """Intersection over union of two rectangles."""
    a, b = np.array(first), np.array(second)
    common = np.maximum(np.minimum(a[1::2], b[1::2]) - np.maximum(a[::2], b[::2]), 0).prod()
    return common / ((a[1::2] - a[::2]).prod() + (b[1::2] - b[::2]).prod() - common)


def _extend(chain: dict, way: int, sections: list, others: list) -> int:
    """Go on where another part touches the tube, up to its next free piece. Returns how many
    round cross sections that adds."""
    added = 0
    number = (max if way > 0 else min)(chain)
    bounds = chain[number]
    while 0 <= number + way < len(sections):
        number += way
        again = next((c for c in others if number in c
                      and _alike(c[number], bounds) > _SAME), None)
        if again is not None:
            others.remove(again)
            more = {n: b for n, b in again.items() if (n - number) * way >= 0}
            chain.update(more)
            added += len(more)
            number = (max if way > 0 else min)(chain)
            bounds = chain[number]
            continue
        cells = sections[number]
        inner = _ellipse(cells.shape, bounds, 0.95)
        around = _ellipse(cells.shape, bounds, 1.25) & ~_ellipse(cells.shape, bounds, 1.08)
        if not _ends(cells, bounds) and (
                cells[inner].mean() < _FILLED or (~cells[around]).mean() < _FREE):
            break
        chain[number] = bounds
    return added


def _ends(cells: np.ndarray, bounds) -> bool:
    """Whether this is the end of the tube, no longer round but nothing else."""
    labels, _ = ndimage.label(cells)
    ellipse = _ellipse(cells.shape, bounds)
    own = np.isin(labels, np.setdiff1d(labels[ellipse], [0]))
    x0, x1, y0, y1 = bounds
    spare = round(_BESIDE * max(x1 - x0, y1 - y0))
    beside = own.copy()
    beside[max(x0 - spare, 0):x1 + spare, max(y0 - spare, 0):y1 + spare] = False
    return not beside.any() and own[ellipse].mean() >= _LEFT


def segments(tube: Tube, sizes, counts) -> list[Segment]:
    """The tube on a lattice with cells of these sizes, as few pieces along it as it needs."""
    half = np.diff(tube.places).min() / 2 if len(tube.places) > 1 else 0.5
    first = max(round((tube.places[0] - half) / sizes[2]), 0)
    last = min(round((tube.places[-1] + half) / sizes[2]), counts[2])
    layers = (np.arange(first, last) + 0.5) * sizes[2]
    if len(layers) < _SHORTEST:
        return []
    wanted = np.stack([np.interp(layers, tube.places, tube.bounds[:, k]) / sizes[k // 2]
                       for k in range(4)], 1)
    if tube.bounds[0, 0] >= 0:
        wanted = np.maximum(wanted, 0)
    # the best cuts: cost of the first n layers
    count = len(layers)
    best, before = [0.0] + [np.inf] * count, [0] * (count + 1)
    for end in range(_SHORTEST, count + 1):
        for start in range(0, end - _SHORTEST + 1):
            if not np.isfinite(best[start]):
                continue
            part = wanted[start:end]
            cost = best[start] + _SEGMENT + np.abs(part - np.round(np.median(part, 0))).sum()
            if cost < best[end]:
                best[end], before[end] = cost, start
    result, end = [], count
    while end > 0:
        start = before[end]
        x0, x1, y0, y1 = (int(v) for v in np.round(np.median(wanted[start:end], 0)))
        if tube.bounds[0, 0] < 0:
            x0 = -x1
        x1, y0, y1 = min(x1, counts[0]), max(y0, 0), min(y1, counts[1])
        if min(x1 - x0, y1 - y0) >= _LEAST:
            result.append(Segment((x0, x1), (y0, y1), (first + start, first + end)))
        end = start
    return result[::-1]


def pieces(segment: Segment, inside: np.ndarray) -> list:
    """(lower, upper, wedge) of the segment, from x = 0 on if it is in the middle. inside: share
    of every lattice cell that is inside the ship."""
    (x0, x1), (y0, y1), (z0, z1) = segment.x, segment.y, segment.z
    width, height = x1 - x0, y1 - y0
    if min(width, height) >= _TWELVE:
        flat = [max(round(_FLAT * n), 2) for n in (width, height)]
        inset = [max(round(_INSET * n), 1) for n in (width, height)]
    else:
        flat = inset = [max(round(_EIGHT * n), 1) for n in (width, height)]
    result = []

    def add(xs, ys, zs, wedge=None):
        low = max(xs[0], 0)
        if low < xs[1] and ys[0] < ys[1] and zs[0] < zs[1]:
            result.append(((low, ys[0], zs[0]), (xs[1], ys[1], zs[1]), wedge))

    fx, fy = flat
    ix, iy = inset
    add((x0 + ix, x1 - ix), (y0 + iy, y1 - iy), (z0, z1))
    add((x0 + fx, x1 - fx), (y0, y0 + iy), (z0, z1))
    add((x0 + fx, x1 - fx), (y1 - iy, y1), (z0, z1))
    add((x0, x0 + ix), (y0 + fy, y1 - fy), (z0, z1))
    add((x1 - ix, x1), (y0 + fy, y1 - fy), (z0, z1))
    for right in (False, True):
        if x0 < 0 and not right:
            continue
        for top in (False, True):
            across = lambda a, b: (x1 - b, x1 - a) if right else (x0 + a, x0 + b)
            up = lambda a, b: (y1 - b, y1 - a) if top else (y0 + a, y0 + b)
            wedge = 2, 1 if right else -1, 1 if top else -1
            corner = inside[slice(*across(0, ix)), slice(*up(0, iy)), z0:z1]
            joined = corner.mean((0, 1)) > _JOINED if corner.size else np.zeros(z1 - z0, bool)
            # single layers do not count
            joined = ndimage.median_filter(joined.astype(np.uint8), 3, mode="nearest") > 0
            edges = [0, *(np.flatnonzero(np.diff(joined)) + 1).tolist(), len(joined)]
            for a, b in zip(edges, edges[1:]):
                zs = z0 + a, z0 + b
                if joined[a]:
                    add(across(0, ix), up(0, fy), zs)
                    add(across(ix, fx), up(0, iy), zs)
                    continue
                if flat == inset:
                    add(across(0, ix), up(0, iy), zs, wedge)
                    continue
                add(across(0, ix), up(iy, fy), zs, wedge)
                add(across(ix, fx), up(0, iy), zs, wedge)
    return result


def without(pieces: list, taken: list[Segment]) -> list:
    """The pieces (lower, upper, wedge, colour) without the bounds of the segments."""
    for segment in taken:
        low = np.array([max(segment.x[0], 0), segment.y[0], segment.z[0]])
        high = np.array([segment.x[1], segment.y[1], segment.z[1]])
        result = []
        for piece in pieces:
            lower, upper, wedge, colour = piece
            if (np.minimum(upper, high) <= np.maximum(lower, low)).any():
                result.append(piece)
                continue
            lower, upper = list(lower), list(upper)
            # a wedge only can be cut along its long axis
            for axis in range(3) if wedge is None else (wedge[0],):
                if lower[axis] < low[axis]:
                    end = [*upper[:axis], int(low[axis]), *upper[axis + 1:]]
                    result.append((tuple(lower), tuple(end), wedge, colour))
                    lower[axis] = int(low[axis])
                if upper[axis] > high[axis]:
                    start = [*lower[:axis], int(high[axis]), *lower[axis + 1:]]
                    result.append((tuple(start), tuple(upper), wedge, colour))
                    upper[axis] = int(high[axis])
        pieces = result
    return pieces
