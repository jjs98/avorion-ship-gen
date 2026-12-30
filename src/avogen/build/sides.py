"""Images of different sides that were laid on the same side of the ship.

An outline says little about which side it shows: the top and the bottom of a ship look alike,
and of an elongated ship drawn lengthwise all four long sides do. The searches of camera.py treat
every image alone. Here the images are compared with each other: two of them on one side with
colours that contradict each other show different sides. They are spread over the sides that
their outlines fit about as well, also those that need the camera to be rolled.

If the user says which side an image shows (LABELS), its camera is only searched near that side
(told), and the shape made from it can be turned as the ship lies in the game (pose).
"""

import itertools
from dataclasses import dataclass, replace

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

from avogen.build import colors as coloring
from avogen.build.camera import (
    Camera, _angle, _FINE_POINTS, _FINE_RASTER, _Outline, _POINTS, _RASTER, _refine, _surface,
    cut_sides, outline_box, project, to_pixels, view_angles, view_axes,
)

# two images of one side, at most this many degrees apart, agree at least this much in the colours
# of the common points: 1 is the same picture, 0 as unlike as places picked at random. Measured
# on two ships: 0.67 to 0.97 for one view darkened or with a camera 5 degrees off, at most 0.5
# for different sides
_ONE_SIDE, _AGREE = 20.0, 0.6
# mean difference (CIELAB) from which colours can contradict each other at all: a ship of one
# colour has nothing but noise and light to compare. Measured with the light evened out: up to
# 0.7 for noise on a plain ship, up to 1.0 for light from opposite sides, 1.8 and more for
# different sides
_VISIBLE = 1.5
# difference of contrast between two images that is evened out
_CONTRAST = (0.5, 2.0)
# points for the comparison, and how many two images must have in common
_COMPARED, _COMMON = 20_000, 150
# longer side of the images that are compared, and their blur as a share of it: without it a
# camera that is a little off would make two images of one side disagree
_SIZE, _BLUR = 256, 0.05
# a side is taken into account if the outline fits it at most this much worse than its best one
_ALSO = 0.05
# degrees a camera may be away from the side it is tried on
_REACH = 15.0
# a mesh this much longer than wide has four long sides
_LONG = 1.3
# what the agreement of two images counts against the overlap of an outline, and what two
# contradicting images on one side cost: more than any side that may be tried
_WEIGHT, _CLASH = 0.05, 0.25
# contradicting images are mostly drawings of the sides: a view square to the others counts this
# much more than an oblique one
_SQUARE = 0.02
# sides tried for one image, the best ones; those that start this much worse are not refined
_SIDES, _HOPELESS = 6, 0.15
# another distribution this close to the best one might be the right one as well
_CLOSE = 0.02

UNSURE_NOTE = (
    "Mehrere Bilder passen auf dieselbe Seite der Form und wurden auf verschiedene Seiten "
    "verteilt. Die Seiten können vertauscht sein: am besten unter "
    "jedem Bild die Seite wählen.")

# what an image can show, as the user says it
FRONT, BACK, LEFT, RIGHT, TOP, BOTTOM = LABELS = (
    "front", "back", "left", "right", "top", "bottom")
# view_axes of an upright image of each, on a ship with the bow at +z and the port side at +x;
# from above and below with the bow up
_LABEL_AXES = {
    FRONT: ((1, 0, 0), (0, 1, 0), (0, 0, 1)), BACK: ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    LEFT: ((0, 0, -1), (0, 1, 0), (1, 0, 0)), RIGHT: ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    TOP: ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), BOTTOM: ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
}
# an image that is drawn in another way than usual has to fit this much better so
_UNUSUAL = 0.02


@dataclass
class _Picture:
    number: int
    mask: np.ndarray
    colours: np.ndarray  # blurred, CIELAB, on a small raster
    camera: Camera


@dataclass
class _Try:
    """One image on one side."""

    axes: np.ndarray  # view_axes of the side itself
    camera: Camera  # near it, relative to the axes: the side itself is yaw 0, pitch 0
    seen: np.ndarray  # bool per point
    colours: np.ndarray  # per point
    places: np.ndarray  # the points themselves, relative to the size of the mesh

    @property
    def towards(self) -> np.ndarray:
        return view_axes(self.camera.yaw, self.camera.pitch)[2] @ self.axes


def _label_axes(label: str, mask: np.ndarray) -> np.ndarray:
    """The axes of an image as it is usually drawn: from above with the bow up, or to the right
    in a broad image."""
    axes = np.array(_LABEL_AXES[label], float)
    rows, columns = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
    if label in (TOP, BOTTOM) and np.ptp(columns) > np.ptp(rows):
        axes = np.stack([axes[1], -axes[0], axes[2]])
    return axes


def pose(label: str, mask: np.ndarray) -> np.ndarray:
    """The turn (4x4) of a shape made from an image of this side, which looks at the camera at
    +z, that puts the bow to +z and the top to +y."""
    matrix = np.eye(4)
    matrix[:3, :3] = _label_axes(label, mask).T
    return matrix


def told(mesh, mask: np.ndarray, label: str) -> Camera:
    """The camera of an image that shows this side of a ship with the bow at +z."""
    usual = _label_axes(label, mask)
    points = {count: _surface(mesh, count) for count in (_POINTS, _FINE_POINTS)}
    start = Camera(0.0, 0.0, 0.0, 0.0)
    found = []
    for quarter in range(4):
        axes = _turn(np.array([0.0, 0.0, 1.0]), 90 * quarter) @ usual
        rough = _Outline(mesh, mask, _RASTER, 0, points[_POINTS] @ axes.T)
        found.append((_refine(rough, rough(start), 5.0, 2.0, _REACH), axes))
    camera, axes = max(found, key=lambda f: f[0].score - _UNUSUAL * (f[1] is not found[0][1]))
    fine = _Outline(mesh, mask, _FINE_RASTER, 0, points[_FINE_POINTS] @ axes.T)
    camera = _refine(fine, fine(camera), 2.5, 0.3, _REACH)
    yaw, pitch, roll = view_angles(view_axes(camera.yaw, camera.pitch) @ axes)
    return replace(camera, yaw=yaw, pitch=pitch, roll=roll)


def frames(extents: np.ndarray, cameras: list[Camera]) -> dict[int, list[np.ndarray]]:
    """The sides (view_axes) that images could show instead, by the position of the image;
    nothing if no two images lie on one side. extents are those of the mesh."""
    sure = [k for k, c in enumerate(cameras) if c.score >= coloring.SURE_SCORE]
    near = {k for a, b in itertools.combinations(sure, 2)
            if _same_side(cameras[a], cameras[b]) for k in (a, b)}
    if not near:
        return {}
    anchor = _anchor(cameras, near)
    order = np.argsort(-np.asarray(extents))
    # an elongated ship can be turned about its long axis and still lie lengthwise
    long = (np.eye(3)[order[0]]
            if extents[order[0]] >= _LONG * extents[order[1]] else None)
    result = {}
    for k in sure:
        if k not in near and not cameras[k].rivals:
            continue  # an oblique view that was ambiguous may be one of the sides too
        own = _axes(cameras[k])
        found = [_axes(rival) for rival in cameras[k].rivals]
        for axes in (own, anchor):
            if long is not None:
                found += [axes @ _turn(long, degrees) for degrees in (0, 90, 180, 270)]
            found.append(axes @ _turn(axes[1], 180))
        kept = [own]
        for axes in found:
            if all(_apart(axes[2], other[2]) > _REACH for other in kept):
                kept.append(axes)
        result[k] = kept[1:]
    return result


def fit(mesh, mask: np.ndarray, camera: Camera, axes: np.ndarray) -> tuple | None:
    """(camera relative to the axes, axes) of an image on this side, as exact as the camera
    it has now: less, and chance decides between two sides. None if it is out of question."""
    outline = _Outline(mesh, mask, _RASTER, 0, _surface(mesh, _POINTS) @ axes.T)
    start = outline(replace(camera, yaw=0.0, pitch=0.0, roll=0.0, rivals=()))
    if start.score < camera.score - _HOPELESS:
        return None
    found = _refine(outline, start, 5.0, 2.0, _REACH)
    outline = _Outline(mesh, mask, _FINE_RASTER, 0, _surface(mesh, _FINE_POINTS) @ axes.T)
    found = _refine(outline, outline(found), 2.5, 0.3, _REACH)
    if found.score < max(camera.score - _ALSO, coloring.SURE_SCORE):
        return None
    return found, axes


def settle(
    mesh, pictures: list, cameras: list[Camera], fits: dict[int, list] | None = None,
) -> tuple[list[Camera | None], list[str]]:
    """The cameras of the (number, cut out image) pairs with every side taken once, and notes.
    None is for an image whose colours contradict a clearer one of the same side. fits holds
    what fit gave for the frames, None if that is still to be done."""
    cameras = list(cameras)
    sought = frames(mesh.extents, cameras)
    if not sought:
        return cameras, []
    shown = {}
    for k, camera in enumerate(cameras):
        image, mask, problem = coloring._cut_to_ship(pictures[k][1])
        if not problem and camera.score >= coloring.SURE_SCORE:
            shown[k] = _picture(pictures[k][0], image, mask, camera)
    surface = _Surface(mesh)
    own = {k: surface.look(p, replace(p.camera, yaw=0.0, pitch=0.0, roll=0.0), _axes(p.camera))
           for k, p in shown.items()}
    clashing = {
        k for a, b in itertools.combinations(shown, 2) if _clash(own[a], own[b]) for k in (a, b)}
    if not clashing:
        return cameras, []

    moving = [k for k in shown if k in clashing or (k in sought and shown[k].camera.rivals)]
    if fits is None:
        fits = {k: [fit(mesh, shown[k].mask, cameras[k], axes) for axes in sought[k]]
                for k in moving}
    tries = {k: [own[k]] for k in shown}
    for k in moving:
        best = sorted((f for f in fits.get(k, ()) if f), key=lambda f: -f[0].score)
        tries[k] += [surface.look(shown[k], *found) for found in best[:_SIDES - 1]]
    keys = list(shown)
    total = _totals([tries[k] for k in keys], _anchor(cameras, clashing))
    best = np.unravel_index(int(total.argmax()), total.shape)
    chosen = {k: tries[k][n] for k, n in zip(keys, best)}

    notes = []
    for k in moving:
        if chosen[k] is not own[k]:
            found = chosen[k].camera
            yaw, pitch, roll = view_angles(view_axes(found.yaw, found.pitch) @ chosen[k].axes)
            cameras[k] = replace(found, yaw=yaw, pitch=pitch, roll=roll)
    if any(chosen[k] is not own[k] for k in moving):
        others = np.argwhere(total >= total.max() - _CLOSE)
        if any(_apart(tries[k][n].towards, chosen[k].towards) > _ONE_SIDE
               for row in others for k, n in zip(keys, row)):
            notes.append(UNSURE_NOTE)
    # what is still on one side: the clearer image alone, not a mixture
    order = sorted(shown, key=lambda k: -cameras[k].score)
    for n, k in enumerate(order):
        rival = next((j for j in order[:n] if cameras[j] and _clash(chosen[j], chosen[k])), None)
        if rival is not None:
            cameras[k] = None
            notes.append(
                f"Bild {shown[rival].number} und Bild {shown[k].number} zeigen dieselbe Seite mit "
                f"verschiedenen Farben; nur die von Bild {shown[rival].number} wurden verwendet.")
    return cameras, notes


def _anchor(cameras: list[Camera], among) -> np.ndarray:
    """The axes of the best fitting one of these images: the sides are square to it."""
    return _axes(max((cameras[k] for k in sorted(among)), key=lambda c: c.score))


def _picture(number: int, image: np.ndarray, mask: np.ndarray, camera: Camera) -> _Picture:
    shrink = min(1.0, _SIZE / max(mask.shape))
    size = tuple(max(1, round(n * shrink)) for n in mask.shape[::-1])

    def small(values):
        return np.asarray(Image.fromarray(values.astype(np.float32)).resize(size, Image.BOX))

    share = small(mask)
    blur = _BLUR * max(size)
    weight = np.maximum(ndimage.gaussian_filter(share, blur), 1e-6)
    colours = np.stack([
        ndimage.gaussian_filter(small(image[..., k] * mask), blur) / weight for k in range(3)], -1)
    return _Picture(number, mask, coloring._lab(np.clip(colours, 0, 255)), camera)


def _axes(camera: Camera) -> np.ndarray:
    return view_axes(camera.yaw, camera.pitch, camera.roll)


def _apart(a: np.ndarray, b: np.ndarray) -> float:
    """Degrees between two directions."""
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def _same_side(a: Camera, b: Camera) -> bool:
    return _angle(a, b) <= _ONE_SIDE


def _turn(axis: np.ndarray, degrees: float) -> np.ndarray:
    return trimesh.transformations.rotation_matrix(np.radians(degrees), axis)[:3, :3]


def _agreement(a: _Try, b: _Try) -> float | None:
    """How well the colours of two images agree where both see the ship: 1 fully, 0 as places
    picked at random; None if they have too little in common. Exposure and contrast do not count."""
    both = a.seen & b.seen
    if np.count_nonzero(both) < _COMMON:
        return None
    first, second = _alike(a.colours[both], b.colours[both])
    # half of the samples further on: any other place
    other = np.roll(second, len(second) // 2, 0)
    chance = np.linalg.norm(first - other, axis=1).mean()
    if chance < 1e-6:  # one plain colour
        return 1.0
    return 1 - float(np.linalg.norm(first - second, axis=1).mean() / chance)


def _alike(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The colours of the same points in two images without exposure and contrast."""
    first, second = (colours - np.median(colours, 0) for colours in (first, second))
    ratio = np.abs(first[:, 0]).mean() / max(np.abs(second[:, 0]).mean(), 1e-6)
    return first, second * (np.clip(ratio, *_CONTRAST), 1, 1)


def _difference(a: _Try, b: _Try) -> float:
    """Mean difference of the colours where both images see the ship. What light from another
    side does is left out too: the brightness then differs evenly along the ship."""
    both = a.seen & b.seen
    black = np.array([16.0, 0.0, 0.0])  # from here all three values grow alike with the light
    first, second = a.colours[both] + black, b.colours[both] + black
    along = np.c_[np.ones(len(first)), a.places[both]]
    ratio = np.log(first[:, 0] / second[:, 0])
    half = np.exp(along @ np.linalg.lstsq(along, ratio, rcond=None)[0] / 2)[:, None]
    first, second = _alike(first / half, second * half)
    return float(np.linalg.norm(first - second, axis=1).mean())


def _clash(a: _Try, b: _Try) -> bool:
    """Whether two images lie on one side with colours that contradict each other."""
    if _apart(a.towards, b.towards) > _ONE_SIDE:
        return False
    agreement = _agreement(a, b)
    return agreement is not None and agreement < _AGREE and _difference(a, b) >= _VISIBLE


def _totals(tries: list[list[_Try]], anchor: np.ndarray) -> np.ndarray:
    """What every distribution is worth: an array with one axis per image."""
    count = len(tries)
    total = np.zeros([len(own) for own in tries])

    def along(values, *axes):
        shape = [1] * count
        for axis in axes:
            shape[axis] = len(tries[axis])
        return np.asarray(values, float).reshape(shape)

    for k, own in enumerate(tries):
        square = [np.abs(anchor @ t.towards).max() >= np.cos(np.radians(_ONE_SIDE)) for t in own]
        total = total + along([t.camera.score for t in own] + _SQUARE * np.array(square), k)
    for a, b in itertools.combinations(range(count), 2):
        worth = np.zeros((len(tries[a]), len(tries[b])))
        for (i, first), (j, second) in itertools.product(enumerate(tries[a]), enumerate(tries[b])):
            if _clash(first, second):
                worth[i, j] = -_CLASH
            else:
                worth[i, j] = _WEIGHT * max(_agreement(first, second) or 0.0, -1.0)
        total = total + along(worth, a, b)
    return total


class _Surface:
    """Points of the mesh, seen from the side of an image."""

    def __init__(self, mesh):
        self.points, self.normals = coloring._sample(mesh, _COMPARED, 3)
        self.points = self.points - mesh.bounds.mean(0)
        self.radius = max(float(np.linalg.norm(self.points, axis=1).max()), 1e-12)

    def look(self, picture: _Picture, camera: Camera, axes: np.ndarray) -> _Try:
        """The image from a camera relative to the axes."""
        points = self.points @ axes.T
        view = project(points, camera, self.radius)
        mask = picture.mask
        x, y = to_pixels(view, outline_box(mask), camera, cut_sides(mask))
        height, width = picture.colours.shape[:2]
        column = np.clip((x * width / mask.shape[1]).astype(int), 0, width - 1)
        row = np.clip((y * height / mask.shape[0]).astype(int), 0, height - 1)
        # depth buffer on a coarse raster, as there are few points
        depth = np.full((height // 4 + 1, width // 4 + 1), -np.inf)
        np.maximum.at(depth, (row // 4, column // 4), view[:, 2])
        towards = view_axes(camera.yaw, camera.pitch)[2] @ axes
        seen = ((view[:, 2] > depth[row // 4, column // 4] - 0.04 * self.radius)
                & (self.normals @ towards > 0.15))
        return _Try(axes, camera, seen, picture.colours[row, column], self.points / self.radius)
