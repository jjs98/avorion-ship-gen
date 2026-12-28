"""One shape from drawings of several sides: what lies inside all their outlines (visual hull).

The images have to be straight views: from a side, from above or below and possibly from the
front or back. Which is which follows from the outlines alone: the views from above and front
are their own mirror images, and length, width and height have to agree between them. Views
with a perspective rarely agree, and what they give reproduces their outlines badly.

The shape has x as width, y as height and z as length, like a TripoSG shape.
"""

import itertools

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage, sparse

# cells along the longest side
_CELLS = 256
# share of a cell that has to be covered: below half, as pylons are thin
_COVERED = 0.4
# the outline is its own mirror image from this overlap on: needed from above and the front
_SYMMETRIC = 0.85
# lengths, widths and heights of the images may differ by this factor
_AGREE = 1.08
# every outline has to be found again in the shape at least this well
_REPRODUCED = 0.8
# loose pieces below this share of the largest one are dropped, others are joined to it
_CRUMB = 0.01
_SMOOTHING = 8

_SIDE, _TOP, _FRONT = range(3)
# (axis along the columns, axis up the rows) of each kind of view, of (length, width, height)
_AXES = {_SIDE: (0, 2), _TOP: (0, 1), _FRONT: (1, 2)}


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


def _readings(mask: np.ndarray):
    """(kind, the mask as that view, cost) for every kind of view the mask can be."""
    lengthwise = np.rot90(mask) if mask.shape[0] > mask.shape[1] else mask
    # a view from the side is rather not its own mirror image from top to bottom
    yield _SIDE, lengthwise, max(_overlap(lengthwise, lengthwise[::-1]), _SYMMETRIC) - _SYMMETRIC
    # the front of a drawing may be drawn a quarter turned, like its view from above
    for kind, view, mirrored in (
            (_TOP, lengthwise, lengthwise[::-1]), (_FRONT, mask, mask[:, ::-1]),
            (_FRONT, np.rot90(mask), np.rot90(mask)[:, ::-1])):
        alike = _overlap(view, mirrored)
        if alike >= _SYMMETRIC:
            yield kind, view, 1 - alike


def _roles(masks: list) -> tuple[list, np.ndarray] | None:
    """((kind, mask as that view) of every mask, (length, width, height)); None if they do
    not agree."""
    best = None
    for readings in itertools.product(*(list(_readings(mask)) for mask in masks)):
        kinds = [kind for kind, _, _ in readings]
        if _SIDE not in kinds or _TOP not in kinds:
            continue
        rows = np.zeros((len(kinds), 2))  # of log width and log height; the length is 1
        values = np.zeros(len(kinds))
        for k, (kind, view, _) in enumerate(readings):
            across, up = _AXES[kind]
            for axis, sign in ((across, 1), (up, -1)):
                if axis:
                    rows[k, axis - 1] += sign
            values[k] = np.log(view.shape[1] / view.shape[0])
        sizes = np.linalg.lstsq(rows, values, rcond=None)[0]
        off = float(np.abs(rows @ sizes - values).max())
        if off > np.log(_AGREE):
            continue
        # ships are rather wider than high
        cost = off + sum(c for _, _, c in readings) + 0.01 * (sizes[1] > sizes[0])
        if best is None or cost < best[0]:
            best = cost, [(kind, view) for kind, view, _ in readings], np.exp([0.0, *sizes])
    return best and best[1:]


def _mirrorings(mask: np.ndarray):
    return (mask, mask[:, ::-1], mask[::-1], mask[::-1, ::-1])


def _outline(kind: int, views: list, sizes: np.ndarray) -> np.ndarray:
    """The views of one kind on the cells, indexed (column axis, row axis upwards)."""
    across, up = _AXES[kind]
    scale = _CELLS / sizes.max()
    width, height = (max(2, round(float(sizes[axis] * scale))) for axis in (across, up))
    small = [_resized(view, width, height) >= _COVERED for view in views]
    result = small[0]
    for other in small[1:]:  # bottom to top, back to front: mirrored as it fits best
        result = result | max(_mirrorings(other), key=lambda m: _overlap(m, small[0]))
    return result[::-1].T


def _combined(outlines: dict) -> tuple[float, np.ndarray]:
    """(how well the worst outline is found again, cells (length, width, height))."""
    side, top = outlines[_SIDE], outlines[_TOP]
    cells = side[:, None, :] & top[:, :, None]
    if _FRONT in outlines:
        cells = cells & outlines[_FRONT][None]
    found = {_SIDE: cells.any(1), _TOP: cells.any(2), _FRONT: cells.any(0)}
    return min(_overlap(found[kind], outline) for kind, outline in outlines.items()), cells


def _rounded(cells: np.ndarray) -> np.ndarray:
    """Without a view along the length the cross sections would be rectangles: superellipses."""
    result = np.zeros_like(cells)
    for z, section in enumerate(cells):
        labels, count = ndimage.label(section)
        for number, box in enumerate(ndimage.find_objects(labels), 1):
            x, y = (np.linspace(-1, 1, s.stop - s.start + 2)[1:-1] for s in box)
            oval = np.abs(x[:, None])**3 + np.abs(y[None, :])**3 <= 1
            result[z][box] |= oval & (labels[box] == number)
    return result


def _joined(cells: np.ndarray) -> np.ndarray:
    """One piece: crumbs are dropped, larger loose parts get the shortest bridge."""
    labels, count = ndimage.label(cells)
    if count < 2:
        return cells
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    main = labels == sizes.argmax()
    loose = [n for n in np.argsort(-sizes)[1:] if sizes[n] >= _CRUMB * sizes.max()]
    while loose:
        distance, nearest = ndimage.distance_transform_edt(~main, return_indices=True)
        gaps = ndimage.minimum(distance, labels, loose)
        number = loose.pop(int(np.argmin(gaps)))
        points = np.argwhere(labels == number)
        start = points[distance[tuple(points.T)].argmin()]
        end = nearest[(slice(None), *start)]
        steps = int(np.abs(end - start).max()) * 2 + 1
        line = np.rint(np.linspace(start, end, steps)).astype(int)
        bridge = np.zeros_like(main)
        bridge[tuple(line.T)] = True
        main |= ndimage.binary_dilation(bridge, iterations=2) | (labels == number)
    return main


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


def shape(masks: dict[int, np.ndarray]) -> trimesh.Trimesh | None:
    """The shape of these views of one ship, by image number; None if they are no straight
    views that agree with each other."""
    cropped = [_cropped(mask) for _, mask in sorted(masks.items()) if mask.any()]
    found = _roles(cropped) if len(cropped) > 1 else None
    if not found:
        return None
    readings, sizes = found
    views = {
        kind: [view for own, view in readings if own == kind]
        for kind in sorted({kind for kind, _ in readings})}
    outlines = {kind: _outline(kind, own, sizes) for kind, own in views.items()}

    # the side view stays; the others are mirrored as they fit it and each other best
    def mirrored(outline):
        return (outline, outline[::-1], outline[:, ::-1], outline[::-1, ::-1])

    others = [kind for kind in outlines if kind != _SIDE]
    reproduced, cells = max(
        (_combined({_SIDE: outlines[_SIDE], **dict(zip(others, choice))})
         for choice in itertools.product(*(mirrored(outlines[kind]) for kind in others))),
        key=lambda found: found[0])
    if reproduced < _REPRODUCED:
        return None
    cells = cells.transpose(1, 2, 0)  # (x, y, z)
    if _FRONT not in outlines:
        cells = _rounded(cells.transpose(2, 0, 1)).transpose(1, 2, 0)
    mesh = _surface(_joined(cells))
    mesh.apply_translation(-mesh.bounds.mean(0))
    mesh.apply_scale(2 / mesh.extents.max())
    return mesh
