"""Choose one block shape per grid cell: volume error plus surface area as cost."""

import functools
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from avogen.blockshapes import block_vertices
from avogen.build.merge import common_area, face_polygon
from avogen.shipfile import Block

# hull block types; the order decides between equally good templates
HULL_TYPES = {
    "Box": 1,
    "Edge": 100,
    "Corner": 101,
    "InnerCorner": 102,
    "OuterCorner": 103,
    "FlatCorner": 112,
    "TwistedCorner1": 108,
    "TwistedCorner2": 109,
}
# samples per cell and axis
SAMPLES = 6
_ITERATIONS = 12
# cells whose energies are computed at once
_BATCH = 20_000


@dataclass(frozen=True, eq=False)
class Template:
    """A shape in one orientation, in the cube -1..1."""

    shape: str
    look: int
    up: int
    corners: tuple[tuple[int, int, int], ...]
    volume: np.ndarray  # SAMPLES^3 values 0, 0.5, 1
    cover: np.ndarray  # 6 faces (-x, +x, -y, ...) x SAMPLES^2
    slants: np.ndarray  # area vectors of the slanted faces, as shares of a cube face


@dataclass(frozen=True, eq=False)
class Tables:
    """Data of all templates; index 0 is the empty cell, index i the template i - 1."""

    templates: list[Template]
    volumes: np.ndarray
    mismatch: list[np.ndarray]  # per axis [lower cell, upper cell]
    contact: list[np.ndarray]  # per axis [lower cell, upper cell]: a common area
    slants: np.ndarray  # templates x faces x 3, squared
    mirror: np.ndarray


def _template(shape: str, look: int, up: int, corners) -> Template:
    hull = ConvexHull(np.array(corners, float))
    normals, offsets = hull.equations[:, :3], hull.equations[:, 3]
    grid = (np.arange(SAMPLES) + 0.5) / SAMPLES * 2 - 1

    def coverage(points, inner):
        distance = (points @ normals.T + offsets).max(1)
        return np.where(distance < -inner, 1.0, np.where(distance > 1e-6, 0.0, 0.5))

    points = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), -1).reshape(-1, 3)
    volume = coverage(points, 1e-6).astype(np.float32)

    cover = np.zeros((6, SAMPLES**2), np.float32)
    face = np.stack(np.meshgrid(grid, grid, indexing="ij"), -1).reshape(-1, 2)
    for axis in range(3):
        for index, side in enumerate((-1, 1)):
            if sum(corner[axis] == side for corner in corners) < 3:
                continue
            on_face = np.insert(face, axis, side * 0.999999, axis=1)
            cover[2 * axis + index] = coverage(on_face, 1e-9)

    slants: dict[tuple, float] = {}
    for simplex, normal in zip(hull.simplices, normals):
        if np.abs(normal).max() < 0.999:
            a, b, c = hull.points[simplex]
            key = tuple(np.round(normal, 4))
            slants[key] = slants.get(key, 0.0) + np.linalg.norm(np.cross(b - a, c - a)) / 2 / 4
    vectors = np.array([np.array(k) * v for k, v in slants.items()]).reshape(-1, 3)
    return Template(shape, look, up, corners, volume, cover, vectors)


@functools.cache
def tables() -> Tables:
    """Templates of all shapes in all distinct orientations and what the solver needs of them."""
    templates: list[Template] = []
    seen: set[tuple] = set()
    for shape, type_id in HULL_TYPES.items():
        for look in range(6):
            for up in range(6):
                if look // 2 == up // 2:
                    continue
                cube = Block(0, -1, (-1, -1, -1), (1, 1, 1), type_id, 0, look, up, "")
                corners = tuple(sorted(tuple(int(x) for x in v) for v in block_vertices(cube)))
                if corners not in seen:
                    seen.add(corners)
                    templates.append(_template(shape, look, up, corners))

    empty = np.zeros(SAMPLES**3, np.float32)
    volumes = np.stack([empty] + [t.volume for t in templates])
    cover = np.stack([np.zeros((6, SAMPLES**2), np.float32)] + [t.cover for t in templates])
    mismatch = [
        np.abs(cover[:, None, 2 * a + 1] - cover[None, :, 2 * a]).mean(-1).astype(np.float64)
        for a in range(3)
    ]

    contact = []
    for axis in range(3):
        sides = []
        for side in (1, -1):
            polygons = [()] + [face_polygon(t.corners, axis, side) for t in templates]
            sides.append(polygons)
        unique = {p for polygons in sides for p in polygons}
        touching = {(a, b): common_area(a, b) > 1e-9 for a in unique for b in unique}
        contact.append(np.array([[touching[a, b] for b in sides[1]] for a in sides[0]]))

    faces = max(len(t.slants) for t in templates)
    slants = np.zeros((len(templates) + 1, faces, 3))
    for i, t in enumerate(templates):
        slants[i + 1, : len(t.slants)] = t.slants**2

    index = {t.corners: i + 1 for i, t in enumerate(templates)}
    mirror = np.array([0] + [
        index[tuple(sorted((-x, y, z) for x, y, z in t.corners))] for t in templates
    ])
    return Tables(templates, volumes, mismatch, contact, slants, mirror)


def cell_samples(inside: np.ndarray, cuts: list[np.ndarray]) -> np.ndarray:
    """SAMPLES^3 raster values (0, 1, 2) of every cell: array nx x ny x nz x SAMPLES^3."""
    offsets = (np.arange(SAMPLES) + 0.5) / SAMPLES
    index = [(c[:-1, None] + offsets * np.diff(c)[:, None]).astype(int).ravel() for c in cuts]
    nx, ny, nz = (len(c) - 1 for c in cuts)
    values = inside[np.ix_(*index)].reshape(nx, SAMPLES, ny, SAMPLES, nz, SAMPLES)
    return values.transpose(0, 2, 4, 1, 3, 5).reshape(nx, ny, nz, -1)


def solve(samples: np.ndarray, cuts: list[np.ndarray], weight: float, symmetric: bool) -> np.ndarray:
    """Labels (0 empty, i template i - 1) with low energy, updated in checkerboard order.

    A symmetric grid is solved on the upper half of x and mirrored.
    """
    data = tables()
    shape = samples.shape[:3]
    half = shape[0] // 2 if symmetric else 0
    size = [np.diff(c).astype(float) for c in cuts]
    dx, dy, dz = np.meshgrid(*size, indexing="ij")
    volume = (dx * dy * dz).ravel()
    areas = np.stack([(dy * dz).ravel(), (dx * dz).ravel(), (dx * dy).ravel()], 1)

    flat = samples.reshape(volume.size, -1)
    total = flat.sum(1, dtype=np.int32)
    full = 2 * flat.shape[1]
    # rows of the volume error: 0 empty cell, 1 full cell, then one per mixed cell
    mixed = np.flatnonzero((total > 0) & (total < full))
    row = (total == full).astype(np.int64)
    row[mixed] = np.arange(len(mixed)) + 2
    error = _errors(flat, mixed, data.volumes)

    labels = np.zeros(shape, np.int64)
    box = next(i for i, t in enumerate(data.templates) if t.shape == "Box") + 1
    labels[total.reshape(shape) >= full / 2] = box
    if symmetric:
        labels[:half] = data.mirror[labels[half:][::-1]]

    # cells far from the mesh stay empty unless a neighbour changes
    dirty = ndimage.binary_dilation(total.reshape(shape) > 0)
    dirty[:half] = False
    parity = np.indices(shape).sum(0) % 2
    strides = (shape[1] * shape[2], shape[2], 1)

    for _ in range(_ITERATIONS):
        changed = False
        for colour in (0, 1):
            todo = np.flatnonzero(dirty & (parity == colour))
            dirty.ravel()[todo] = False
            for start in range(0, len(todo), _BATCH):
                cells = todo[start:start + _BATCH]
                position = np.unravel_index(cells, shape)
                faces = areas[cells]
                energy = error[row[cells]] * volume[cells, None]
                slanted = np.einsum("ca,tfa->ctf", faces**2, data.slants, optimize=True)
                energy += weight * np.sqrt(slanted).sum(-1)
                for axis in range(3):
                    low = np.where(position[axis] > 0, labels.ravel()[cells - strides[axis]], 0)
                    inner = position[axis] < shape[axis] - 1
                    high = np.where(inner, labels.ravel()[np.where(inner, cells + strides[axis], 0)], 0)
                    pair = data.mismatch[axis][low]
                    if axis == 0 and symmetric:
                        # the lower neighbour across the mirror plane is the cell itself
                        pair[position[0] == half] = data.mismatch[0][data.mirror, np.arange(len(data.mirror))]
                    pair += data.mismatch[axis].T[high]
                    energy += weight * faces[:, axis, None] * pair

                choice = energy.argmin(1)
                index = np.arange(len(cells))
                better = energy[index, choice] < energy[index, labels.ravel()[cells]] - 1e-9
                if not better.any():
                    continue
                changed = True
                labels.ravel()[cells[better]] = choice[better]
                for axis in range(3):
                    for step in (-1, 1):
                        at = position[axis][better] + step
                        ok = (at >= (half if axis == 0 else 0)) & (at < shape[axis])
                        dirty.ravel()[cells[better][ok] + step * strides[axis]] = True
            if symmetric:
                labels[:half] = data.mirror[labels[half:][::-1]]
        if not changed:
            break
    return labels


def _errors(flat: np.ndarray, mixed: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    """Mean volume difference to every template: rows empty, full, mixed cells."""
    count = volumes.shape[1]
    error = np.empty((len(mixed) + 2, len(volumes)), np.float32)
    error[0] = volumes.sum(1)
    error[1] = count - error[0]
    # |s - m| = s + [m = 1] (1 - 2s) + [m = 1/2] (|s - 1/2| - s), so the sum is a matrix product
    whole = (volumes == 1).astype(np.float32).T
    halves = (volumes == 0.5).astype(np.float32).T
    for start in range(0, len(mixed), _BATCH):
        s = flat[mixed[start:start + _BATCH]].astype(np.float32) * 0.5
        error[2 + start:2 + start + len(s)] = (
            s.sum(1, keepdims=True) + (1 - 2 * s) @ whole + (np.abs(s - 0.5) - s) @ halves
        )
    return error / count


def overlap(samples: np.ndarray, cuts: list[np.ndarray], labels: np.ndarray) -> float:
    """Intersection over union of the blocks and the mesh, measured on the samples."""
    data = tables()
    dx, dy, dz = np.meshgrid(*(np.diff(c).astype(float) for c in cuts), indexing="ij")
    inter = union = 0.0
    for x in range(labels.shape[0]):
        s = samples[x].astype(np.float32) * 0.5
        m = data.volumes[labels[x]]
        cell = dx[x] * dy[x] * dz[x]
        inter += float((np.minimum(s, m).sum(-1) * cell).sum())
        union += float((np.maximum(s, m).sum(-1) * cell).sum())
    return inter / union if union else 0.0
