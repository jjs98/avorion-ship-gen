"""Find the view from which a mesh has the outline of the ship in the image."""

import itertools
from dataclasses import astuple, dataclass, replace

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

# longest side of the rasters the outlines are compared on: search, then fine adjustment
_RASTER, _FINE_RASTER = 96, 192
_POINTS, _FINE_POINTS = 12_000, 40_000
_MAX_PERSPECTIVE = 0.6
# views this close to the best one count as equally good; images are usually taken from above
_TIE = 0.02
_CANDIDATES = 6


@dataclass
class Camera:
    yaw: float  # degrees around the y axis, 0 looks along -z
    pitch: float  # degrees above the horizon
    perspective: float  # radius of the mesh / distance of the eye, 0 is orthographic
    score: float  # overlap of the outlines, 0..1
    # framing relative to the outline of the image: thin parts that the mesh or the cutout
    # lack would otherwise shift the whole ship
    zoom: float = 1.0
    shift_x: float = 0.0  # as shares of the longer side of the outline
    shift_y: float = 0.0


def view_axes(yaw: float, pitch: float) -> np.ndarray:
    """Rows: image right, image up and the direction towards the camera."""
    y, p = np.radians(yaw), np.radians(pitch)
    towards = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])
    right = np.array([np.cos(y), 0.0, -np.sin(y)])
    return np.stack([right, np.cross(towards, right), towards])


def project(points: np.ndarray, camera: Camera, radius: float) -> np.ndarray:
    """Image plane (x to the right, y up) and depth (towards the camera) of centred points."""
    view = points @ view_axes(camera.yaw, camera.pitch).T
    view[:, :2] /= 1 - camera.perspective * view[:, 2:] / radius
    return view


def to_pixels(
    projected: np.ndarray, box: np.ndarray, camera: Camera
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the projected points into the box (x0, y0, x1, y1) of the outline in the image."""
    # column by column, which numpy does much faster
    x, y = projected[:, 0], projected[:, 1]
    low, high = np.array([x.min(), y.min()]), np.array([x.max(), y.max()])
    size = np.maximum(high - low, 1e-12)
    scale = ((box[2:] - box[:2]) / size).mean() * camera.zoom
    longer = max(box[2] - box[0], box[3] - box[1])
    middle = (low + high) / 2
    x = (projected[:, 0] - middle[0]) * scale + (box[0] + box[2]) / 2 + camera.shift_x * longer
    y = -(projected[:, 1] - middle[1]) * scale + (box[1] + box[3]) / 2 + camera.shift_y * longer
    return x, y


def outline_box(mask: np.ndarray) -> np.ndarray:
    """(x0, y0, x1, y1) of the set pixels, as pixel edges."""
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)


class _Outline:
    """Compares the outline of the mesh from a camera with the mask on a small raster."""

    def __init__(self, mesh, mask: np.ndarray, raster: int, count: int):
        points, _ = trimesh.sample.sample_surface(mesh, count, seed=0)
        self.points = np.asarray(points) - mesh.bounds.mean(0)
        self.radius = max(float(np.linalg.norm(self.points, axis=1).max()), 1e-12)
        box = outline_box(mask)
        shrink = (raster - 8) / max(box[2] - box[0], box[3] - box[1])
        size = (max(1, round(mask.shape[1] * shrink)), max(1, round(mask.shape[0] * shrink)))
        resized = Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.BOX)
        self.target = np.asarray(resized) > 127
        self.box = box * np.tile([size[0] / mask.shape[1], size[1] / mask.shape[0]], 2)

    def __call__(self, camera: Camera) -> Camera:
        """The camera with its score."""
        x, y = to_pixels(project(self.points, camera, self.radius), self.box, camera)
        column, row = np.floor(x).astype(int), np.floor(y).astype(int)
        height, width = self.target.shape
        inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
        image = np.zeros(self.target.shape, bool)
        image[row[inside], column[inside]] = True
        # close the gaps between the points
        image = ndimage.binary_erosion(ndimage.binary_dilation(np.pad(image, 2)))[2:-2, 2:-2]
        union = np.count_nonzero(image | self.target)
        score = np.count_nonzero(image & self.target) / union if union else 0.0
        return replace(camera, score=float(score))


def find_camera(mesh, mask: np.ndarray) -> Camera:
    """The view whose outline overlaps the mask best; score 0 for an empty mask."""
    if not mask.any():
        return Camera(0.0, 0.0, 0.0, 0.0)
    rough = _Outline(mesh, mask, _RASTER, _POINTS)
    coarse = sorted(
        (rough(Camera(yaw, pitch, perspective, 0.0))
         for yaw in range(0, 360, 10)
         for pitch in range(-60, 81, 10)
         for perspective in (0.0, 0.25)),
        key=lambda c: -c.score)
    refined = [_refine(rough, camera, 5.0, 0.6) for camera in coarse[:_CANDIDATES]]
    best = max(c.score for c in refined)
    chosen = max(
        (c for c in refined if c.score >= best - _TIE),
        key=lambda c: (c.pitch >= 0, c.score))
    fine = _Outline(mesh, mask, _FINE_RASTER, _FINE_POINTS)
    found = _refine(fine, fine(chosen), 2.5, 0.3)
    return replace(found, yaw=found.yaw % 360)


def _refine(outline: _Outline, camera: Camera, step: float, smallest: float) -> Camera:
    """Climb to the best score: angles step degrees, the other values in proportion."""
    units = np.array([1.0, 1.0, 0.01, 0.0, 0.004, 0.004, 0.004])
    while step > smallest:
        values = np.array(astuple(camera))
        found = camera
        for move in _MOVES:
            moved = values + step * units * move
            moved[1] = np.clip(moved[1], -89, 89)
            moved[2] = np.clip(moved[2], 0, _MAX_PERSPECTIVE)
            candidate = outline(Camera(*moved.tolist()))
            if candidate.score > found.score:
                found = candidate
        if found.score > camera.score + 1e-6:
            camera = found
        else:
            step /= 2
    return camera


# moves in (yaw, pitch, perspective, score, zoom, shift_x, shift_y): one or two of the
# angles and the perspective at once, or one of the framing
_MOVES = [
    np.array((*move, 0, 0, 0, 0)) for move in itertools.product((-1, 0, 1), repeat=3)
    if 0 < sum(map(abs, move)) <= 2
] + [sign * np.eye(7, dtype=int)[axis] for axis in (4, 5, 6) for sign in (-1, 1)]
