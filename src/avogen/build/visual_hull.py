"""One shape from drawings of several sides: what lies inside all their outlines (visual hull).

The images have to be straight views from the side, from above or below AND from the front or
back: without one of them the shape gets parts that the ship does not have. Which image shows
what follows from the outlines: the views from above and front are their own mirror images,
length, width and height have to agree, and every outline has to be found again in the shape.
Outlines of other views or ships can fulfil all that by chance. So one of the shapes that were
made from single images has to confirm it: seen from the two sides that its image does not
show, it has to resemble the drawings that are taken for these views. Images that do
not belong to such a set, like photos, are left out.

Outlines alone make a box of every tube that is thinner than what the front shows. So the shapes
of the single images also tell how round the cross sections are. And outlines fill places where
two parts only seem to meet, such as the one above a disc at the height of its bridge, where
the front shows engines that are far behind. There the shape of the side view tells how wide
the ship is at every height.

The user can also say which side an image shows (sides.LABELS). Such an image is taken as that
view only, and if all three kinds are told, nothing has to be proven any more.

The shape has x as width, y as height and z as length, like a TripoSG shape.
"""

import itertools

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage, sparse
from scipy.spatial import ConvexHull, cKDTree
from scipy.special import gamma

from avogen.build.sides import BACK, BOTTOM, FRONT, LABELS, LEFT, RIGHT, TOP
from avogen.build.views import Stopped

# cells along the longest side: of the shape, and to find out what the images show
_CELLS, _FEW_CELLS = 256, 96
# share of a cell that has to be covered: below half, as pylons are thin
_COVERED = 0.4
# the outline is its own mirror image from this overlap on: needed from above and the front
_SYMMETRIC = 0.85
# length, width and height may differ by this factor between the images
_AGREE = 1.08
# two images of the same kind of view (above and below, front and back) overlap this much
_SAME = 0.8
# every outline has to be found again in the shape at least this well
_REPRODUCED = 0.85
# the same if the user says what the images show: they may be drawn less exactly
_TOLD_AGREE, _TOLD_REPRODUCED = 1.25, 0.6
# an image is rather drawn upright, and a view from above with the bow up or to the right: other
# ways have to agree, or fit, this much better
_UPRIGHT, _BOW_FIRST = 0.05, 0.01
# drawings of opposite sides overlap at least this much: less than _SAME, for thin parts
_OPPOSITE, _ALIKE_SIZE = 0.6, (80, 80)
# the shape made from one image has to show its own outline this well, and to confirm each of
# the two others: of what a plain round or square body would miss of it, it shows this share,
# and its widths along the common axis go up and down with those of the outline (correlation).
# Measured on all sets of three from eight ships: 0.19 and 0.85 for the right ones with a
# good shape, the best wrong ones had 0.13 and 0.35, or 0.10 and 0.71
_OWN, _CONFIRMED, _ALONG = 0.8, 0.15, 0.8
_POINTS = 20_000
# loose pieces below this share of the largest one are dropped, others are joined to it, the
# largest ones only
_CRUMB, _PIECES = 0.01, 20
_SMOOTHING = 8
# cross sections are rounded that fill their box more than this, as far as the shapes of the
# single images fill theirs less than _SQUARE; both as shares of the box
_BOXY, _SQUARE = 0.8, 0.93
# points of the surface this far before and behind a cross section tell its shape (share of the
# length), at least so many; and the cells before and behind it whose median counts
_SLAB, _LEAST_POINTS, _AROUND = 0.02, 25, 8
# cross sections thinner than so many cells, or wider than this multiple of their height (or the
# other way round), stay as they are: a disc or a wing is no tube
_THIN, _FLAT = 5, 1.5
# the shape of a side view tells the width at a height if its widest place there is as wide as in
# the outlines up to this factor; what reaches this much further than it is cut off
# (only cross sections this many times wider than high: a disc or wings)
_ALIKE, _SPARE, _WIDE = 1.5, 1.05, 2.5

_SIDE, _TOP, _FRONT = range(3)
# (axis along the columns, axis up the rows) of each kind of view, of (length, width, height)
_AXES = {_SIDE: (0, 2), _TOP: (0, 1), _FRONT: (1, 2)}
_KINDS = {FRONT: _FRONT, BACK: _FRONT, LEFT: _SIDE, RIGHT: _SIDE, TOP: _TOP, BOTTOM: _TOP}


def _cropped(mask: np.ndarray) -> np.ndarray:
    rows, columns = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
    return mask[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]


def _resized(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Share of every new pixel that is covered."""
    image = Image.fromarray(mask.astype(np.float32))
    return np.asarray(image.resize((width, height), Image.BOX))


def _overlap(first: np.ndarray, second: np.ndarray) -> float:
    union = np.count_nonzero(first | second)
    return np.count_nonzero(first & second) / union if union else 0.0


def _readings(number: int, mask: np.ndarray):
    """(kind, image number, the mask as that view, whether it was turned, cost) for every kind
    of view the mask can be. Turned ones had what is to the right now at the top."""
    high = mask.shape[0] > mask.shape[1]
    turned = np.rot90(mask, -1)
    lengthwise = turned if high else mask
    # a view from the side is rather not its own mirror image from top to bottom
    alike = _overlap(lengthwise, lengthwise[::-1])
    yield _SIDE, number, lengthwise, high, max(alike - _SYMMETRIC, 0)
    if alike >= _SYMMETRIC:
        yield _TOP, number, lengthwise, high, 1 - alike
    # the front of a drawing may be drawn a quarter turned, like its view from above
    for view, was_turned in ((mask, False), (turned, True)):
        alike = _overlap(view, view[:, ::-1])
        if alike >= _SYMMETRIC:
            yield _FRONT, number, view, was_turned, 1 - alike


def _told_readings(number: int, mask: np.ndarray, label: str):
    """The same for an image of which the user says what it shows. The bow is to the right then,
    and the port side at the right of the front and at the top of the view from above."""
    kind = _KINDS[label]
    turned = np.rot90(mask, -1)
    if kind == _TOP:
        high = mask.shape[0] > mask.shape[1]
        # a ship may be wider than long
        ways = (turned if high else mask, high, 0.0), (mask if high else turned, not high, _UPRIGHT)
    else:
        ways = (mask, False, 0.0), (turned, True, _UPRIGHT)
    for view, was_turned, cost in ways:
        if label == LEFT and not was_turned or label == BACK:
            view = view[:, ::-1]
        elif label == BOTTOM:
            view = view[::-1]
        yield kind, number, view, was_turned, cost


def _ratio(view: np.ndarray) -> float:
    return float(np.log(view.shape[1] / view.shape[0]))


def all_told(labels) -> bool:
    """Whether the user named an image for every kind of view."""
    return {_KINDS[label] for label in labels} == set(_AXES)


def _contradiction(readings: tuple) -> float:
    """See completed."""
    rows = np.zeros((len(readings), 3))
    for row, reading in zip(rows, readings):
        row[list(_AXES[reading[0]])] = 1, -1
    ratios = np.array([_ratio(reading[2]) for reading in readings])
    sizes = np.linalg.lstsq(rows, ratios, rcond=None)[0]
    wrong = float(np.abs(rows @ sizes - ratios).max())
    if wrong > np.log(_AGREE):
        return np.inf
    for one, other in itertools.combinations(readings, 2):
        if one[0] == other[0]:
            first, second = (_resized(own[2], *_ALIKE_SIZE) >= _COVERED for own in (one, other))
            if max(_overlap(first, m) for m in _mirrorings(second)) < _OPPOSITE:
                return np.inf
    return wrong


def completed(masks: dict[int, np.ndarray], told: dict[int, str]) -> dict[int, str]:
    """told with the sides of the other images, so far as length, width and height only agree
    in one way; told itself if they do not tell. Of opposite sides that nobody named, the one
    named first in LABELS goes to the first image."""
    left = [n for n in sorted(masks) if n not in told and masks[n].any()]
    if not told or not left or any(n not in masks for n in told):
        return told
    views = {n: _cropped(mask) for n, mask in masks.items() if mask.any()}

    def possible(number):
        for label in LABELS:
            if label in told.values():
                continue
            if _KINDS[label] == _SIDE or _overlap(
                    views[number], views[number][:, ::-1]) >= _SYMMETRIC:
                yield label

    def off(labels):
        """How far the images contradict each other in the sizes that fit them all best (a
        logarithm); inf if they do too much, or if opposite sides are not alike."""
        # drawn upright, but from above the bow may be at the top or at the right
        ways = [list(_told_readings(n, views[n], label))[:1 + (_KINDS[label] == _TOP)]
                for n, label in labels.items()]
        return min(_contradiction(readings) for readings in itertools.product(*ways))

    found = {}  # by the kinds of view: the first of alike distributions
    for labels in itertools.product(*(list(possible(n)) for n in left)):
        if len(set(labels)) < len(labels):
            continue
        every = {**told, **dict(zip(left, labels))}
        kinds = tuple(_KINDS[label] for label in labels)
        if all_told(every.values()) and kinds not in found:
            found[kinds] = off(every), every
    ranked = sorted(found.values(), key=lambda own: own[0])
    # any other way that is possible as well: the user has to tell
    if not ranked or ranked[0][0] == np.inf or len(ranked) > 1 and ranked[1][0] < np.inf:
        return told
    return dict(sorted(ranked[0][1].items()))


def _sets(masks: dict[int, np.ndarray], told: dict[int, str]) -> list[tuple]:
    """(readings, (length, width, height)) of all sets of images with every kind of view that
    agree on the sizes, the most plausible first."""
    if all_told(told.values()):
        masks = {n: mask for n, mask in masks.items() if n in told}
    agree = _TOLD_AGREE if all_told(told.values()) else _AGREE
    readings = [
        own for n, mask in masks.items()
        for own in (_told_readings(n, mask, told[n]) if n in told else _readings(n, mask))]
    kinds = [[own for own in readings if own[0] == kind] for kind in (_SIDE, _TOP, _FRONT)]
    found = {}
    for chosen in itertools.product(*kinds):
        if len({own[1] for own in chosen}) < 3:
            continue
        side, top, front = (_ratio(own[2]) for own in chosen)
        off = side - top - front  # the logarithms of length / height, length / width, ...
        if abs(off) > np.log(agree):
            continue
        width, height = -top - off / 3, -side + off / 3
        sizes = np.exp([0.0, width, height])
        used = list(chosen)
        for number in masks.keys() - {own[1] for own in chosen}:
            same = [own for own in readings if own[1] == number and _belongs(own, chosen, sizes)]
            used += sorted(same, key=lambda own: own[4])[:1]
        # ships are rather wider than high
        cost = abs(off) + sum(own[4] for own in used) / len(used) + 0.01 * (height > width)
        key = frozenset((own[0], own[1], own[3]) for own in used)
        if key not in found or cost < found[key][0]:
            found[key] = cost, used, sizes
    ranked = sorted(found.values(), key=lambda own: (-len(own[1]), own[0]))
    return [(used, sizes) for _, used, sizes in ranked]


def _belongs(reading: tuple, chosen: tuple, sizes: np.ndarray) -> bool:
    """Whether an image shows the same as the one of its kind in the set."""
    kind, _, view, *_ = reading
    across, up = _AXES[kind]
    if abs(_ratio(view) - np.log(sizes[across] / sizes[up])) > np.log(_AGREE):
        return False
    first, own = (_on_cells(kind, v, sizes, _FEW_CELLS) for v in (chosen[kind][2], view))
    return max(_overlap(first, m) for m in _mirrorings(own)) >= _SAME


def _mirrorings(mask: np.ndarray):
    return (mask, mask[:, ::-1], mask[::-1], mask[::-1, ::-1])


def _on_cells(kind: int, view: np.ndarray, sizes: np.ndarray, cells: int) -> np.ndarray:
    """A view on the cells, indexed (column axis, row axis upwards)."""
    width, height = (_count(sizes, axis, cells) for axis in _AXES[kind])
    return (_resized(view, width, height) >= _COVERED)[::-1].T


def _count(sizes: np.ndarray, axis: int, cells: int) -> int:
    return max(2, round(float(sizes[axis] / sizes.max() * cells)))


def _outlines(readings: list, sizes: np.ndarray, cells: int) -> dict:
    """The outline of every kind of view: all that its images show."""
    result = {}
    for kind, _, view, *_ in readings:
        own = _on_cells(kind, view, sizes, cells)
        if kind in result:  # bottom to top, back to front: mirrored as it fits best
            first = result[kind]
            own = first | max(_mirrorings(own), key=lambda m: _overlap(m, first))
        result[kind] = own
    return result


def _filled(outlines: dict) -> np.ndarray:
    """Cells (length, width, height) inside all outlines."""
    return (outlines[_SIDE][:, None, :] & outlines[_TOP][:, :, None]) & outlines[_FRONT][None]


def _reproduced(outlines: dict) -> float:
    """How well the worst outline is found again."""
    cells = _filled(outlines)
    found = {_SIDE: cells.any(1), _TOP: cells.any(2), _FRONT: cells.any(0)}
    return min(_overlap(found[kind], outline) for kind, outline in outlines.items())


def _seen(points: np.ndarray, kind: int, sizes: np.ndarray) -> np.ndarray:
    """The outline of points (length, width, height) around 0, on cells with a margin."""
    shape = [_count(sizes, axis, _FEW_CELLS) for axis in _AXES[kind]]
    result = np.zeros([n + 2 * _FEW_CELLS for n in shape], bool)
    index = [
        np.floor((points[:, axis] / sizes[axis] + 0.5) * n).astype(int) + _FEW_CELLS
        for axis, n in zip(_AXES[kind], shape)]
    inside = np.all([(i >= 0) & (i < n) for i, n in zip(index, result.shape)], axis=0)
    result[tuple(i[inside] for i in index)] = True
    return ndimage.binary_erosion(ndimage.binary_dilation(result))


def _plain(outline: np.ndarray) -> float:
    """How well a plain ellipse, rectangle or something between them fits an outline."""
    x, y = (np.abs(np.linspace(-1, 1, n)) for n in outline.shape)
    return max(
        _overlap(x[:, None]**power + y[None]**power <= 1, outline) for power in (1, 2, 4, 50))


def _placed(reading: tuple, points: np.ndarray, outlines: dict, sizes: np.ndarray) -> tuple:
    """(overlap with the outline of its image, points as (length, width, height), signs that
    mirror them) for the shape made from this image, whose x and y are those of the image."""
    kind, _, _, turned, _ = reading
    x, y, depth = points.T
    if turned:
        x, y = y, -x
    across, up = _AXES[kind]
    away = 3 - across - up
    wide = {own: np.pad(outline, _FEW_CELLS) for own, outline in outlines.items()}
    scales = sizes[[across, up]] / np.maximum((np.ptp(x), np.ptp(y)), 1e-12)
    placed = np.zeros((len(points), 3))
    placed[:, across], placed[:, up] = x * scales[0], y * scales[1]
    placed[:, away] = depth * np.sqrt(scales.prod())
    own, signs = 0.0, np.ones(3)
    for flips in itertools.product((1, -1), repeat=2):  # the outline may be mirrored
        mirrored = np.ones(3)
        mirrored[[across, up]] = flips
        fits = _overlap(_seen(placed * mirrored, kind, sizes), wide[kind])
        if fits > own:
            own, signs = fits, mirrored
    return own, placed, signs


def _confirms(reading: tuple, points: np.ndarray, outlines: dict, sizes: np.ndarray) -> bool:
    """Whether the shape made from this image shows the two other outlines from its other
    sides."""
    if not len(points):
        return False
    own, placed, signs = _placed(reading, points, outlines, sizes)
    if own < _OWN:
        return False
    kind = reading[0]
    away = 3 - sum(_AXES[kind])
    wide = {own: np.pad(outline, _FEW_CELLS) for own, outline in outlines.items()}

    def shows(other: int) -> bool:
        outline, seen = outlines[other], _seen(placed * signs, other, sizes)
        plain = _plain(outline)
        if _overlap(seen, wide[other]) < plain + _CONFIRMED * (1 - plain):
            return False
        axis = _AXES[other].index(away)
        widths = [v.sum(axis)[_FEW_CELLS:-_FEW_CELLS] for v in (seen, wide[other])]
        return min(map(np.ptp, widths)) > 0 and np.corrcoef(*widths)[0, 1] >= _ALONG

    for towards in (1, -1):  # the image may show either of two opposite sides
        signs[away] = towards
        if all(shows(other) for other in outlines if other != kind):
            return True
    return False


def _told_arranged(readings: list, sizes: np.ndarray) -> tuple[float, tuple]:
    """(how well the outlines fit each other, _arranged) for images of which the user said what
    they show: only the end of the view from above where the bow is may be another one than
    usual."""
    outlines = _outlines(readings, sizes, _FEW_CELLS)
    usual, other = ((1, 1), (1, 1)), ((-1, -1), (1, 1))
    fits, better = (_reproduced(_mirrored(outlines, way)) for way in (usual, other))
    return (better, other) if better > fits + _BOW_FIRST else (fits, usual)


def _arranged(readings: list, sizes: np.ndarray, points) -> tuple | None:
    """How the views from above and front have to be mirrored to fit the side (each: along its
    columns, along its rows); None if this is not a proven set of views of one ship."""
    outlines = _outlines(readings, sizes, _FEW_CELLS)
    flips = tuple(itertools.product((1, -1), repeat=2))
    proven = []
    for along in (1, -1):  # with the bow of the view from above at either end
        fits, way = max(
            (_reproduced(_mirrored(outlines, way)), way)
            for way in itertools.product(((along, 1), (along, -1)), flips))
        own = _mirrored(outlines, way)
        if fits >= _REPRODUCED and any(
                _confirms(reading, points(reading[1]), own, sizes) for reading in readings):
            proven.append((fits, way))
    alike = _overlap(outlines[_TOP], outlines[_TOP][::-1]) >= _SYMMETRIC
    if not proven or len(proven) > 1 and not alike:
        return None  # nothing confirms it, or not at which end the bow is
    return max(proven)[1]


def _mirrored(outlines: dict, way: tuple) -> dict:
    (along, across), (sideways, upwards) = way
    return {
        _SIDE: outlines[_SIDE], _TOP: outlines[_TOP][::along, ::across],
        _FRONT: outlines[_FRONT][::sideways, ::upwards]}


def _drawn_backwards(readings: list, outlines: dict, sizes: np.ndarray) -> bool:
    """Whether most drawings show the bow at the other end than the outlines have it: ships
    are mostly drawn with the bow to the right, or upwards."""
    votes = 0
    for kind, _, view, *_ in readings:
        if kind != _FRONT:
            own = _on_cells(kind, view, sizes, len(outlines[_SIDE]))
            fits = [_overlap(m, outlines[kind]) for m in _mirrorings(own)]
            votes += 1 if max(fits[2:]) > max(fits[:2]) else -1
    return votes > 0


def _slimmed(cells: np.ndarray, shapes: list, sizes: np.ndarray) -> np.ndarray:
    """The cells (length, width, height) without what stands out at heights where the shapes of
    side views are narrow, as far as all outlines stay. shapes: as for _rounded."""
    result = cells.copy()
    _, wide, high = cells.shape
    away = np.abs((np.arange(wide) + 0.5) / wide - 0.5)  # from the middle, share of the width
    for kind, points in shapes:
        if kind != _SIDE:
            continue
        points = points[np.argsort(points[:, 0])] / sizes
        height = np.clip(((points[:, 2] + 0.5) * high).astype(int), 0, high - 1)
        for at in range(len(cells)):
            place = (at + 0.5) / len(cells) - 0.5
            near = slice(*np.searchsorted(points[:, 0], (place - _SLAB, place + _SLAB)))
            reach = np.zeros(high)
            np.maximum.at(reach, height[near], np.abs(points[near, 1]))
            reach = ndimage.maximum_filter1d(reach, 3)
            labels, _ = ndimage.label(cells[at])
            # the engines beside the middle are not judged
            middle = [n for n in np.unique(labels[wide // 2 - 1:wide // 2 + 1]) if n and
                      _spread(labels == n, sizes) > _WIDE]
            own = np.isin(labels, middle)
            rows = own.any(0) & (reach > 0)
            if not rows.any():
                continue
            widest = away[own.any(1)].max()
            factor = widest / reach[rows].max()
            if not 1 / _ALIKE < factor < _ALIKE:
                continue
            allowed = np.where(rows, factor * reach * _SPARE + 1 / wide, np.inf)
            result[at] &= ~(own & (away[:, None] > allowed))
    return _shown(result, cells)


def _spread(section: np.ndarray, sizes: np.ndarray) -> float:
    """How many times wider than high a cross section (width, height) is."""
    wide, high = (np.count_nonzero(section.any(axis)) / section.shape[1 - axis] * sizes[2 - axis]
                  for axis in (1, 0))
    return wide / high


def _shown(result: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """The result with those of the cells that an outline needs."""
    for axis in range(3):
        gone = ndimage.binary_opening(cells.any(axis) & ~result.any(axis), np.ones((2, 2)))
        result = result | cells & np.expand_dims(gone, axis)
    return result


def _rounded(cells: np.ndarray, shapes: list, sizes: np.ndarray) -> np.ndarray:
    """The cells (length, width, height) with round cross sections where the shapes have them.
    shapes: (kind of view, points around 0) of single images seen from the side or above."""
    count = np.array(cells.shape)
    shapes = [(_AXES[kind][1], points[np.argsort(points[:, 0])] / sizes) for kind, points in shapes]
    tubes, last = [], []  # the cross sections of every tube: [slice, box, share or None]
    for at in range(len(cells)):
        labels, _ = ndimage.label(cells[at])
        now = []
        for n, box in enumerate(ndimage.find_objects(labels), 1):
            own = labels[box] == n
            if (min(own.shape) < _THIN or max(own.shape) > _FLAT * min(own.shape)
                    or own.mean() < _BOXY):
                continue
            tube = next((t for t, b in last if _boxes_overlap(b, box) > 0.5), None)
            if tube is None:
                tubes.append(tube := [])
            tube.append((at, box, _share(shapes, (at + 0.5) / count[0] - 0.5, box, count)))
            now.append((tube, box))
        last = now
    result = cells.copy()
    for tube in tubes:
        known = [(at, share) for at, _, share in tube if share is not None]
        for at, box, _ in tube:
            near = [share for other, share in known if abs(other - at) <= _AROUND]
            if not near and known:
                near = [min(known, key=lambda k: abs(k[0] - at))[1]]
            if not near or (share := float(np.median(near))) >= _SQUARE:
                continue
            u, v = (np.abs((np.arange(s.stop - s.start) + 0.5) * 2 / (s.stop - s.start) - 1)
                    for s in box)
            power = _power(share)
            result[at][box] &= u[:, None] ** power + v[None] ** power <= 1
    return _shown(result, cells)


def _boxes_overlap(one: tuple, other: tuple) -> float:
    shared = np.prod([max(min(a.stop, b.stop) - max(a.start, b.start), 0)
                      for a, b in zip(one, other)])
    areas = [np.prod([s.stop - s.start for s in box]) for box in (one, other)]
    return shared / (sum(areas) - shared)


def _share(shapes: list, at: float, box: tuple, count: np.ndarray) -> float | None:
    """The share of its box that this cross section fills in the shapes; None if none has it
    on its own. at: along the length, from -0.5 to 0.5."""
    found = []
    for axis, points in shapes:
        near = points[slice(*np.searchsorted(points[:, 0], (at - _SLAB, at + _SLAB)))][:, 1:]
        span = box[axis - 1]
        low, high = span.start / count[axis] - 0.5, span.stop / count[axis] - 0.5
        margin = 0.15 * (high - low)
        across = near[:, axis - 1]
        inside = (across > low - margin) & (across < high + margin)
        beside = ((across > low - 2 * margin) & (across < high + 2 * margin)).sum() - inside.sum()
        own = near[inside]
        if len(own) < _LEAST_POINTS or beside > 0.03 * len(own):
            continue
        extent = np.ptp(own, 0)
        if extent[axis - 1] < 0.7 * (high - low) or extent.min() <= 0:
            continue
        found.append(ConvexHull(own).volume / extent.prod())
    return float(np.mean(found)) if found else None


def _power(share: float) -> float:
    """The exponent of the rounded box (2: an ellipse) that fills this share of its box."""
    powers = np.linspace(2, 12, 101)
    return float(np.interp(share, gamma(1 + 1 / powers) ** 2 / gamma(1 + 2 / powers), powers))


def _joined(cells: np.ndarray, check=lambda: None) -> np.ndarray:
    """One piece: crumbs are dropped, larger loose parts get the shortest bridge."""
    labels, count = ndimage.label(cells)
    if count < 2:
        return cells
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    order = np.argsort(-sizes)[:_PIECES]
    order = [int(n) for n in order if sizes[n] >= max(1, _CRUMB * sizes.max())]
    # the shortest way between two pieces is one between their surfaces
    surface = np.argwhere(cells & ~ndimage.binary_erosion(cells))
    owner = labels[tuple(surface.T)]
    loose = {n: surface[owner == n] for n in order}
    newest, bridges = loose.pop(order[0]), np.zeros_like(cells)
    ways = {n: (np.inf, None, None) for n in loose}  # (length, from, to) the joined pieces
    while loose:
        tree = cKDTree(newest)
        for n, points in loose.items():
            check()
            distance, nearest = tree.query(points)
            at = int(distance.argmin())
            if distance[at] < ways[n][0]:
                ways[n] = float(distance[at]), points[at], newest[nearest[at]]
        number = min(loose, key=lambda n: ways[n][0])
        newest = loose.pop(number)
        _, start, end = ways[number]
        steps = int(np.abs(end - start).max()) * 2 + 1
        bridges[tuple(np.rint(np.linspace(start, end, steps)).astype(int).T)] = True
    return np.isin(labels, order) | ndimage.binary_dilation(bridges, iterations=2)


def _surface(cells: np.ndarray) -> trimesh.Trimesh:
    """The faces between filled and empty cells, smoothed; cells indexed (x, y, z)."""
    filled = np.pad(cells, 1)
    faces = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        step = np.diff(filled.astype(np.int8), axis=axis)
        for sign in (-1, 1):  # -1: the cell below the face is filled, it looks up the axis
            below = np.argwhere(step == sign)
            corners = np.repeat(below[:, None], 4, 1)
            corners[..., axis] += 1
            corners[:, [1, 2], u] += 1
            corners[:, [2, 3], v] += 1
            faces.append(corners if sign < 0 else corners[:, ::-1])
    corners = np.concatenate(faces).reshape(-1, 3)
    shape = np.array(filled.shape) + 1
    keys, index = np.unique(np.ravel_multi_index(corners.T, shape), return_inverse=True)
    vertices = np.stack(np.unravel_index(keys, shape), 1).astype(float)
    quads = index.reshape(-1, 4)
    triangles = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])

    edges = np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)])
    edges = np.concatenate([edges, edges[:, ::-1]])
    near = sparse.csr_matrix(
        (np.ones(len(edges)), tuple(edges.T)), (len(vertices),) * 2)
    near.data[:] = 1
    near = sparse.diags(1 / np.asarray(near.sum(1)).ravel()) @ near
    for _ in range(_SMOOTHING):  # Taubin: smooth without shrinking
        for factor in (0.5, -0.53):
            vertices = vertices + factor * (near @ vertices - vertices)
    return trimesh.Trimesh(vertices, triangles, process=False)


def shape(
    masks: dict[int, np.ndarray], meshes: dict[int, object], stop=None,
    told: dict[int, str] | None = None,
) -> trimesh.Trimesh | None:
    """The shape of the straight views among these images of one ship; None if there is no
    proven set of them. masks, and the shapes (mesh or file) that were made from single images,
    by image number. told: which side an image shows, if the user said so; with one for every
    kind of view the bow is at +z and the port side at +x. Raises Stopped if stop says so."""
    def check():
        if stop and stop():
            raise Stopped()

    sampled = {}

    def points(number):
        if number not in sampled:
            check()
            sampled[number] = _sampled(meshes.get(number))
        return sampled[number]

    cropped = {n: _cropped(mask) for n, mask in sorted(masks.items()) if mask.any()}
    told = {n: label for n, label in (told or {}).items() if n in cropped}
    known = all_told(told.values())
    way = None
    if known:
        # a square view from above does not tell by itself where the bow is
        found = []
        for readings, sizes in _sets(cropped, told):
            check()
            fits, way = _told_arranged(readings, sizes)
            unusual = sum(reading[4] for reading in readings) / len(readings)
            found.append((len(readings), fits - unusual, fits, readings, sizes, way))
        found = [own for own in found if own[2] >= _TOLD_REPRODUCED]
        if not found:
            return None
        *_, readings, sizes, way = max(found, key=lambda own: own[:2])
    else:
        for readings, sizes in _sets(cropped, told):
            check()
            way = _arranged(readings, sizes, points)
            if way:
                break
        if not way:
            return None
    outlines = _mirrored(_outlines(readings, sizes, _CELLS), way)
    shapes = []
    for reading in readings:
        if reading[0] != _FRONT and len(points(reading[1])):
            few = _mirrored(_outlines(readings, sizes, _FEW_CELLS), way)
            own, placed, signs = _placed(reading, points(reading[1]), few, sizes)
            if own >= _OWN:
                shapes.append((reading[0], placed * signs))
    cells = _rounded(_slimmed(_filled(outlines), shapes, sizes), shapes, sizes)
    cells = _joined(cells, check).transpose(1, 2, 0)  # (x, y, z)
    if not known and _drawn_backwards(readings, outlines, sizes):
        cells = cells[::-1, :, ::-1]
    check()
    mesh = _surface(cells)
    mesh.apply_translation(-mesh.bounds.mean(0))
    mesh.apply_scale(2 / mesh.extents.max())
    return mesh


def _sampled(mesh) -> np.ndarray:
    """Points of the surface around the middle of the bounds; none if there is no shape."""
    if mesh is not None and not isinstance(mesh, trimesh.Trimesh):
        mesh = trimesh.load(mesh, force="mesh")
    if mesh is None or not len(mesh.faces) or not mesh.area > 0:
        return np.zeros((0, 3))
    points = np.asarray(trimesh.sample.sample_surface(mesh, _POINTS, seed=0)[0])
    return points - (points.min(0) + points.max(0)) / 2
