"""Find the view from which a mesh has the outline of the ship in the image."""

import itertools
from dataclasses import dataclass, replace

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

# longest side of the rasters the outlines are compared on: search, then fine adjustment
_RASTER, _FINE_RASTER = 96, 192
_POINTS, _FINE_POINTS = 8_000, 30_000
_MAX_PERSPECTIVE = 0.6
# the rough search: points, and the views it hands on, at least this many degrees apart
_QUICK_POINTS, _STARTS, _APART = 2_000, 6, 40.0
# views this close to the best one count as equally good; images are usually taken from above
_TIE = 0.02
# views refined: the best ones and the best of other directions
_CANDIDATES, _OTHERS, _OTHERS_MARGIN = 6, 4, 0.08
# views further apart than this in degrees are different answers
_DIFFERENT = 30.0
# a mesh is its own mirror image if 98 % of the mirrored points are this close (share of its size)
_MIRRORED = 0.02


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
    # other views that fit about as well and would colour the ship differently
    rivals: tuple["Camera", ...] = ()
    # degrees the camera is turned about its own line of sight; the searches keep 0, as photos
    # are level, but the sides of a drawing are often all drawn lengthwise (see sides.py)
    roll: float = 0.0


def view_axes(yaw: float, pitch: float, roll: float = 0.0) -> np.ndarray:
    """Rows: image right, image up and the direction towards the camera."""
    y, p = np.radians(yaw), np.radians(pitch)
    towards = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])
    right = np.array([np.cos(y), 0.0, -np.sin(y)])
    up = np.cross(towards, right)
    if roll:
        c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
        right, up = c * right + s * up, c * up - s * right
    return np.stack([right, up, towards])


def view_angles(axes: np.ndarray) -> tuple[float, float, float]:
    """The (yaw, pitch, roll) that give these view_axes."""
    right, _, towards = axes
    pitch = float(np.degrees(np.arcsin(np.clip(towards[1], -1, 1))))
    # from straight above or below, the yaw is told from the right side, without roll
    yaw = (np.arctan2(towards[0], towards[2]) if abs(towards[1]) < 0.9999
           else np.arctan2(-right[2], right[0]))
    yaw = float(np.degrees(yaw))
    level = view_axes(yaw, pitch)
    roll = float(np.degrees(np.arctan2(right @ level[1], right @ level[0])))
    return yaw % 360, pitch, roll


def project(points: np.ndarray, camera: Camera, radius: float) -> np.ndarray:
    """Image plane (x to the right, y up) and depth (towards the camera) of centred points."""
    view = points @ view_axes(camera.yaw, camera.pitch, camera.roll).T
    view[:, :2] /= 1 - camera.perspective * view[:, 2:] / radius
    return view


def cut_sides(mask: np.ndarray) -> tuple[bool, bool, bool, bool]:
    """Whether the mask reaches the left, top, right and bottom border of the image."""
    return tuple(bool(line.any()) for line in (mask[:, 0], mask[0], mask[:, -1], mask[-1]))


def to_pixels(
    projected: np.ndarray, box: np.ndarray, camera: Camera,
    cut: tuple[bool, bool, bool, bool] = (False, False, False, False),
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the projected points into the box (x0, y0, x1, y1) of the outline in the image.

    Where the image cuts the ship off (cut: left, top, right, bottom), the box says nothing
    about the size, and the ship is aligned with the opposite side.
    """
    # column by column, which numpy does much faster
    x, y = projected[:, 0], projected[:, 1]
    low, high = np.array([x.min(), y.min()]), np.array([x.max(), y.max()])
    size = np.maximum(high - low, 1e-12)
    ratio = (box[2:] - box[:2]) / size
    whole = [not (cut[0] or cut[2]), not (cut[1] or cut[3])]
    scale = (ratio[whole].mean() if any(whole) else ratio.max()) * camera.zoom
    centre = (box[:2] + box[2:]) / 2
    half = size * ratio.max() / 2 if not any(whole) else size * ratio[whole].mean() / 2
    # in pixels, y points down
    for axis in range(2):
        if cut[axis] and not cut[axis + 2]:
            centre[axis] = box[axis + 2] - half[axis]
        elif cut[axis + 2] and not cut[axis]:
            centre[axis] = box[axis] + half[axis]
    longer = max(box[2] - box[0], box[3] - box[1])
    middle = (low + high) / 2
    x = (projected[:, 0] - middle[0]) * scale + centre[0] + camera.shift_x * longer
    y = -(projected[:, 1] - middle[1]) * scale + centre[1] + camera.shift_y * longer
    return x, y


def outline_box(mask: np.ndarray) -> np.ndarray:
    """(x0, y0, x1, y1) of the set pixels, as pixel edges."""
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)


def _surface(mesh, count: int) -> np.ndarray:
    """Points of the surface, around the middle of the bounds."""
    points, _ = trimesh.sample.sample_surface(mesh, count, seed=0)
    return np.asarray(points) - mesh.bounds.mean(0)


class _Outline:
    """Compares the outline of the mesh from a camera with the mask on a small raster."""

    def __init__(self, mesh, mask: np.ndarray, raster: int, count: int, points=None):
        """points: those of _surface, if they were sampled already."""
        self.points = _surface(mesh, count) if points is None else points
        self.radius = max(float(np.linalg.norm(self.points, axis=1).max()), 1e-12)
        self.cut = cut_sides(mask)
        box = outline_box(mask)
        shrink = (raster - 8) / max(box[2] - box[0], box[3] - box[1])
        size = (max(1, round(mask.shape[1] * shrink)), max(1, round(mask.shape[0] * shrink)))
        resized = Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.BOX)
        self.target = np.asarray(resized) > 127
        self.box = box * np.tile([size[0] / mask.shape[1], size[1] / mask.shape[0]], 2)

    def __call__(self, camera: Camera) -> Camera:
        """The camera with its score."""
        projected = project(self.points, camera, self.radius)
        x, y = to_pixels(projected, self.box, camera, self.cut)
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


def _angle(a: Camera, b: Camera) -> float:
    """Degrees between the directions towards two cameras."""
    cosine = view_axes(a.yaw, a.pitch)[2] @ view_axes(b.yaw, b.pitch)[2]
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def _is_mirrored(points: np.ndarray) -> bool:
    """Whether centred surface points look the same mirrored in x."""
    points = points[::4]
    distance = cKDTree(points).query(points * (-1, 1, 1))[0]
    return bool(np.percentile(distance, 98) < _MIRRORED * np.ptp(points, axis=0).max())


def _rivals(chosen: Camera, others: list[Camera], mirrored: bool) -> tuple[Camera, ...]:
    """Different views that fit about as well as the chosen one.

    Images are taken from above, so views from below do not count against one from above. A
    mesh that is its own mirror image gets the same colours from the mirrored view.
    """
    return tuple(
        c for c in others
        if c.score >= chosen.score - _TIE
        and _angle(c, chosen) > _DIFFERENT
        and (c.pitch >= 0 or chosen.pitch < 0)
        and not (mirrored and _angle(replace(c, yaw=-c.yaw), chosen) <= _DIFFERENT))


def find_camera(mesh, mask: np.ndarray, above: bool = False) -> Camera:
    """The view whose outline overlaps the mask best; score 0 for an empty mask. above: the
    image is known to be taken obliquely from above, which the outline often cannot tell."""
    if not mask.any():
        return Camera(0.0, 0.0, 0.0, 0.0)
    rough = _Outline(mesh, mask, _RASTER, _POINTS)
    coarse = sorted(
        (rough(Camera(yaw, pitch, perspective, 0.0))
         for yaw in range(0, 360, 10)
         for pitch in (range(10, 71, 10) if above else range(-60, 81, 10))
         for perspective in (0.0, 0.25)),
        key=lambda c: -c.score)
    starts = coarse[:_CANDIDATES]
    for camera in coarse[_CANDIDATES:]:
        if len(starts) >= _CANDIDATES + _OTHERS or camera.score < coarse[0].score - _OTHERS_MARGIN:
            break
        if all(_angle(camera, other) > _DIFFERENT for other in starts):
            starts.append(camera)
    refined = [_refine(rough, camera, 5.0, 0.6) for camera in starts]
    if above:
        refined = [c for c in refined if c.pitch > 0] or refined
    best = max(c.score for c in refined)
    chosen = max(
        (c for c in refined if c.score >= best - _TIE),
        key=lambda c: (c.pitch >= 0, c.score))
    fine = _Outline(mesh, mask, _FINE_RASTER, _FINE_POINTS)
    found = _refine(fine, fine(chosen), 2.5, 0.3)
    rivals = _rivals(chosen, refined, _is_mirrored(rough.points))
    return replace(found, yaw=found.yaw % 360, rivals=rivals)


def quick_cameras(mesh, masks: list) -> list[tuple[Camera, tuple[Camera, ...]]]:
    """A rough find_camera for every mask, several times as fast: (the best view, enough to
    rank shapes by its score; the views from which refine_camera starts)."""
    points = _surface(mesh, _QUICK_POINTS)
    return [_quick(_Outline(mesh, mask, _RASTER, _QUICK_POINTS, points)) for mask in masks]


def _quick(outline: _Outline) -> tuple[Camera, tuple[Camera, ...]]:
    coarse = sorted(
        (outline(Camera(yaw, pitch, perspective, 0.0))
         for yaw in range(0, 360, 20)
         for pitch in range(-80, 91, 17)
         for perspective in (0.0, 0.25)),
        key=lambda c: -c.score)
    starts = []
    for camera in coarse:
        if len(starts) < _STARTS and all(_angle(camera, other) > _APART for other in starts):
            starts.append(camera)
    refined = [_refine(outline, start, 5.0, 1.2) for start in starts[:2]]
    best = max(refined, key=lambda c: c.score)
    return best, (best, *starts)


def refine_camera(mesh, mask: np.ndarray, starts: tuple[Camera, ...]) -> Camera:
    """Nearly find_camera, from rough views instead of a search over all of them."""
    rough = _Outline(mesh, mask, _RASTER, _POINTS)
    refined = [_refine(rough, rough(start), 5.0, 2.0) for start in starts]
    best = max(c.score for c in refined)
    chosen = max(
        (c for c in refined if c.score >= best - _TIE), key=lambda c: (c.pitch >= 0, c.score))
    # as far as find_camera goes before the fine outline, which ends in the same place then
    chosen = _refine(rough, chosen, 2.0, 0.6)
    fine = _Outline(mesh, mask, _FINE_RASTER, _FINE_POINTS)
    found = _refine(fine, fine(chosen), 2.5, 0.3)
    rivals = _rivals(chosen, refined, _is_mirrored(rough.points))
    return replace(found, yaw=found.yaw % 360, rivals=rivals)


def front_view(mesh, mask: np.ndarray) -> Camera:
    """The best view near the one from +z, found much faster than by find_camera."""
    outline = _Outline(mesh, mask, _RASTER, _POINTS)
    start = max(
        (outline(Camera(yaw, pitch, perspective, 0.0))
         for yaw in (-20, 0, 20) for pitch in (-20, 0, 20) for perspective in (0.0, 0.25)),
        key=lambda c: c.score)
    return _refine(outline, start, 5.0, 0.6)


def _refine(
    outline: _Outline, camera: Camera, step: float, smallest: float, reach: float | None = None,
) -> Camera:
    """Climb to the best score: angles step degrees, the other values in proportion. With
    reach, yaw and pitch stay within that many degrees of 0."""
    units = np.array([1.0, 1.0, 0.01, 0.0, 0.004, 0.004, 0.004])
    while step > smallest:
        values = np.array([
            camera.yaw, camera.pitch, camera.perspective, camera.score,
            camera.zoom, camera.shift_x, camera.shift_y])
        found = camera
        for move in _MOVES:
            moved = values + step * units * move
            moved[1] = np.clip(moved[1], -89, 89)
            moved[2] = np.clip(moved[2], 0, _MAX_PERSPECTIVE)
            if reach is not None:
                moved[:2] = np.clip(moved[:2], -reach, reach)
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
