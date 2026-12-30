"""Take the colours of a ship from its image: estimated camera, palette, one colour per cell."""

from __future__ import annotations

import colorsys
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage, signal, sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from avogen.build.camera import (
    Camera, cut_sides, find_camera, outline_box, project, to_pixels, view_axes,
)

if TYPE_CHECKING:
    from avogen.build.hull import Cells

# below this overlap of the outlines the camera is not trusted, below the second it is doubted
MIN_SCORE, SURE_SCORE = 0.6, 0.75
# longer side of the image that is analysed, and the smallest ship in it that counts
_MAX_SIDE, _MIN_SIDE, _MIN_PIXELS = 1024, 16, 200
# parts of the mask smaller than this share of the largest one are specks
_SPECK = 0.005
# colours on less than this share of the surface are dropped
_MIN_AREA_SHARE = 0.003
_SAMPLES = 60_000
# further points for the colour fields, coloured by every image that sees them
_DENSE_SAMPLES = 150_000
# a light, such as an engine: cool hues whose brightest pixels are this bright and this much
# brighter than the ship in general
_LIGHT_HUES, _LIGHT_VALUE, _LIGHT_ABOVE = (0.45, 0.72), 0.65, 0.18
# fewer samples in a patch of the image say nothing about its paint
_PATCH_SAMPLES = 10 * _SAMPLES // 60_000
# points of the depth buffer that decides which samples the camera sees
_DEPTH_SAMPLES = 300_000
# log brightness that a sample may differ from the light model before it is doubted
_MISFIT = 0.15
# largest difference between neighbouring pixels of one flat patch of the image, and the width
# of the levels that a patch stays within, so that it cannot drift along soft edges
_FLAT, _LEVEL = 12, 32
# a patch takes a colour that holds more than this share of it; a patch of one pixel colour
# (this share of it within _SAME_PIXEL) takes its most frequent colour in any case
_PATCH_SHARE, _UNIFORM_SHARE = 0.6, 0.75
# patches whose pixels differ by no more than this have the same shade of the same paint
_SAME_PIXEL = 2
_FACE_SHARE = 0.25
# samples seen by the camera that are needed to take colours from them
_MIN_VISIBLE = 50
# colours closer than this (CIELAB, lightness weighted down) are one colour
_SAME_COLOUR = 10.0
_LAB_WEIGHT = np.array([0.35, 1.0, 1.0])
# share of an image from which on a paint is compared with those of other sides
_PAINT = 0.08
# largest change of exposure per channel that brings an image to the tone of another
_GAIN = (0.5, 2.0)
# rarer colours are taken for outliers, such as pixels of a neighbouring face at an edge
_MIN_COLOUR_SHARE = 0.015
# colour fields may use further tones of the paints: at most this many colours in all, tones this
# far apart (CIELAB) on this share of the surface
MAX_COLORS = 8
_TONE_APART, _TONE_SHARE = 11.0, 0.015
_TONE_WEIGHT = np.array([1.0, 1.0, 1.0])
# for the fields, a sample this colourful (CIELAB) with about the hue of an accent belongs to it:
# the paint of small marks is mixed with its surroundings
_FIELD_CHROMA = 16.0
_GUN_POINTS = 5  # samples in the middle of a gun, or it is not seen on the mesh
_FALLBACK_RGB = (184, 168, 156)  # as hull.DEFAULT_COLOR
# the main colour is this percentile of its samples
_BRIGHTNESS = 50
# accents: hues at least this far (CIELAB a, b) from every base colour, within this many degrees
# of each other, on this share of the seen surface; their colour is that of the most colourful
# pixels of the image
_ACCENT_CHROMA, _ACCENT_HUE, _ACCENT_SHARE, _ACCENT_SAMPLES = 12.0, 30.0, 0.001, 8
_STRONGEST = 90  # percentile
# a paint with a hue of its own is an accent too up to this share; from the second share on its
# marks are so large that their own typical colour is meant
_ACCENT_MOST, _ACCENT_LARGE = 0.25, 0.02
# only from this share on if that colour is washed out: less than this part as saturated as the
# strongest pixels, as around small lights
_WASHED_LARGE, _WASHED = 0.03, 0.6
_ACCENT_SPOT, _ACCENT_SPOT_SHARE = 4, 1e-4  # pixels that hang together
# accents look pale on a ship: their distance from grey grows by this, at the same brightness
_ACCENT_BOOST = 1.5
# no light is a colour of nearly the hue of a main colour that is this saturated
_SHEEN = 0.08, 0.4
# a colour glows if it is rare, this bright and saturated, this much more colourful
# (saturation * value) than the dull colours and this much brighter than the main colour
_GLOW_VALUE, _GLOW_SATURATION, _GLOW_SHARE = 0.85, 0.5, 0.2
_GLOW_COLOURFUL, _GLOW_BRIGHTER = 0.2, 0.1

# lit windows: warm spots this much brighter than what is around them, which is no brighter than
# this; at most the share of the length of the ship large, and a third one is this near
_WINDOW_ABOVE, _WINDOW_AROUND, _WINDOW_SIZE, _WINDOW_NEAR = 70, 140, 1 / 45, 1 / 28
# (brightest red, green as a share of it) of a spot that is a light for sure, and of any other
# on a ship with this many sure ones; paint and shining edges are duller or more orange
_WINDOW_SURE, _WINDOW_MAYBE, _WINDOWS = (225, 0.68), (190, 0.6), 5
# a round cockpit window: at most and at least so bright as shares of the hull are its dark and
# the hull around it; radii as shares of the height of the ship; how much of the disc is dark
# and of the ring around it bright
_WINDOW_DARK, _WINDOW_HULL, _WINDOW_RADII, _WINDOW_FULL = 0.8, 0.85, (0.04, 0.35), (0.75, 0.55)
WINDOW_COLOR = (255, 214, 150)

_NO_CAMERA_NOTE = (
    "Die Blickrichtung des Bildes ließ sich nicht bestimmen. "
    "Das Schiff ist einfarbig in der Hauptfarbe des Bildes."
)
_EMPTY_NOTE = "Im Bild ist kein Schiff zu sehen. Das Schiff hat die Standardfarbe."
_OPAQUE_NOTE = (
    "Das Bild hat keinen freigestellten Hintergrund. Das Schiff hat die Standardfarbe."
)
_CUT_NOTE = "Das Schiff ist am Bildrand abgeschnitten. Die Farben können verschoben sein."
_UNSURE_NOTE = (
    "Die Blickrichtung des Bildes ist unsicher. Farben können an der falschen Stelle sitzen."
)
_AMBIGUOUS_NOTE = (
    "Die Blickrichtung des Bildes ist mehrdeutig. Farben können auf der falschen Seite sitzen."
)


# in the info of an image: it shows the ship obliquely from behind and above (pictures.py)
STERN = "avogen-view"


@dataclass
class ColorResult:
    colors: np.ndarray  # index into palette per cell, -1 where any colour fits
    palette: list[str]  # "ffrrggbb", the most frequent first
    camera: Camera
    notes: tuple[str, ...]  # what the user should know, in German
    glow: tuple[int, ...] = ()  # palette indices that should light up

    @property
    def note(self) -> str | None:
        return " ".join(self.notes) or None


@dataclass
class ImageColors:
    """What the image says about the surface of the mesh; independent of the block grid."""

    points: np.ndarray  # surface points seen by the camera, in mesh coordinates
    normals: np.ndarray
    labels: np.ndarray  # palette index per point
    palette: list[tuple[int, int, int]]
    camera: Camera
    notes: tuple[str, ...]
    glow: tuple[int, ...]
    accents: tuple[int, ...] = ()  # palette indices of rare colours that are kept however small
    # for the colour fields: an index per point into palette + tones
    detail: np.ndarray | None = None
    tones: tuple[tuple[int, int, int], ...] = ()  # further steps of the paints
    # for the colour fields: (points, normals, colours without light, weights), many more than
    # the labelled points and once for every image that sees them
    dense: "tuple[np.ndarray, ...] | None" = None
    # (score, point, normal, size) of the guns in the images, in mesh coordinates
    guns: tuple = ()
    cockpits: tuple = ()  # the same
    windows: tuple = ()  # (point, normal) of the lit windows, which have WINDOW_COLOR
    told: bool = False  # the user said which sides the images show
    # (1, point, normal, size, colour) of a round cockpit window in the image of the front
    dome: tuple | None = None


def color_cells(
    mesh, cells: Cells, image_rgba: Image.Image, max_colors: int = 5
) -> ColorResult:
    """One colour per surface cell; the alpha channel of the image marks the ship."""
    return assign_colors(analyse_image(mesh, image_rgba, max_colors), cells)


def analyse_image(mesh, image_rgba: Image.Image, max_colors: int = 5) -> ImageColors:
    """Find the camera and the colours of the surface points it sees."""
    image, mask, problem = _cut_to_ship(image_rgba)
    none = np.empty((0, 3))

    def plain(rgb, camera, *notes):
        colour = tuple(int(v) for v in np.round(rgb))
        return ImageColors(none, none, np.empty(0, int), [colour], camera, notes, ())

    if problem:
        return plain(_FALLBACK_RGB, Camera(0.0, 0.0, 0.0, 0.0), problem)
    camera = find_camera(mesh, mask, STERN in image_rgba.info)
    notes = (_CUT_NOTE,) if any(cut_sides(mask)) else ()
    if camera.score < MIN_SCORE:
        return plain(np.median(image[mask], axis=0), camera, *notes, _NO_CAMERA_NOTE)
    if camera.score < SURE_SCORE:
        notes += (_UNSURE_NOTE,)
    if camera.rivals:
        notes += (_AMBIGUOUS_NOTE,)

    points, normals = _sample(mesh)
    dense = _sample(mesh, _DENSE_SAMPLES, 2)
    view = _view(mesh, points, normals, image, mask, camera, dense, *_boxes(image_rgba))
    if len(view.index) < _MIN_VISIBLE:
        return plain(np.median(image[mask], axis=0), camera, *notes, _NO_CAMERA_NOTE)
    found = _from_samples(
        points[view.index], normals[view.index], view.rgb, view.lit, view.patch, view.soft,
        [(image, _core(mask))], camera, notes, max_colors, bool(view.windows))
    return replace(
        found, dense=_dense(dense, [(view, mask, camera, np.ones(3))]), guns=tuple(view.guns),
        cockpits=tuple(view.cockpits), windows=tuple(view.windows))


def analyse_images(
    mesh, images, cameras, max_colors: int = 5, other_sides: bool = False,
    front: int | None = None,
) -> ImageColors:
    """The colours of a ship from several images: (number, cut out image) pairs and the camera
    of each on this mesh.

    Images that do not fit the mesh are left out. The others are brought to the exposure of
    the best one, and every surface point takes the colour of the image that sees it best.
    other_sides: they are known to show different sides, whose main paint may be another one.
    front: the number of the one that is known to show the front.
    """
    cuts = [(n, *_cut_to_ship(picture), camera) for (n, picture), camera in zip(images, cameras)]
    shown = [(n, image, mask, camera) for n, image, mask, problem, camera in cuts if not problem]
    notes = tuple(
        f"Bild {n} zeigt kein freigestelltes Schiff; seine Farben wurden nicht verwendet."
        for n, _, _, problem, _ in cuts if problem)
    if not shown:
        colour = tuple(_FALLBACK_RGB)
        none = np.empty((0, 3))
        return ImageColors(
            none, none, np.empty(0, int), [colour], Camera(0.0, 0.0, 0.0, 0.0), notes, ())

    reference = max(shown, key=lambda s: s[3].score)
    used = [s for s in shown if s[3].score >= SURE_SCORE] or [reference]
    notes += tuple(
        f"Bild {s[0]} passt nicht zur Form; seine Farben wurden nicht verwendet."
        for s in shown if all(s is not u for u in used))
    _, image, mask, camera = reference
    if any(any(cut_sides(s[2])) for s in used):
        notes += (_CUT_NOTE,)

    def plain(*more):
        colour = tuple(int(v) for v in np.round(np.median(image[mask], axis=0)))
        none = np.empty((0, 3))
        return ImageColors(none, none, np.empty(0, int), [colour], camera, notes + more, ())

    if camera.score < MIN_SCORE:
        return plain(_NO_CAMERA_NOTE)
    if camera.score < SURE_SCORE:
        notes += (_UNSURE_NOTE,)
    if all(s[3].rivals for s in used):
        notes += (_AMBIGUOUS_NOTE,)

    points, normals = _sample(mesh)
    dense = _sample(mesh, _DENSE_SAMPLES, 2)
    # one after the other: the matrix products crash on Windows when run in threads
    boxes = {n: _boxes(picture) for n, picture in images}
    views = [_view(mesh, points, normals, s[1], s[2], s[3], dense, *boxes[s[0]]) for s in used]
    if sum(len(v.index) for v in views) < _MIN_VISIBLE:
        return plain(_NO_CAMERA_NOTE)

    # how well an image sees a point: from the front, with many pixels, and a good camera
    weights = np.zeros((len(used), len(points)))
    for weight, (_, _, pixels, where), view in zip(weights, used, views):
        facing = normals[view.index] @ view_axes(where.yaw, where.pitch)[2]
        box = outline_box(pixels)
        size = max(box[2] - box[0], box[3] - box[1])
        weight[view.index] = facing * size**0.5 * where.score**8
    best = weights.argmax(0)

    tones = [_main_tone(v.lit, max_colors) if len(v.index) else None for v in views]
    main = tones[next(k for k, s in enumerate(used) if s is reference)]
    if other_sides and main is not None:
        lit = views[next(k for k, s in enumerate(used) if s is reference)].lit
        labels = _palette(lit, max_colors)[0]
        paints = [np.median(lit[labels == n], axis=0) for n in np.unique(labels[labels >= 0])
                  if np.mean(labels == n) >= _PAINT]
        paints = paints or [main]
    parts, pixels, offset, seen = [], [], 0, []
    for k, ((_, picture, shape, where), view, tone) in enumerate(zip(used, views, tones)):
        if not len(view.index):
            continue
        like = main
        if other_sides and main is not None:
            like = min(paints, key=lambda paint: np.abs(np.log((paint + 8) / (tone + 8))).sum())
        gain = np.ones(3) if main is None else np.clip((like + 8) / (tone + 8), *_GAIN)
        here = (best[view.index] == k) & (weights[k][view.index] > 0)
        # patch numbers of different images must not meet; 0 stays "no patch"
        patch = np.where(view.patch > 0, view.patch + offset, 0)
        offset += int(view.patch.max(initial=0))
        parts.append((view.index[here], *(
            np.clip(values[here] * gain, 0, 255) for values in (view.rgb, view.lit, view.soft)),
            patch[here]))
        pixels.append((np.clip(picture * gain, 0, 255), _core(shape)))
        seen.append((view, shape, where, gain))
    index, raw, lit, soft, patch = (np.concatenate(values) for values in zip(*parts))
    # in the order of the points, however many images there are
    order = np.argsort(index, kind="stable")
    index, raw, lit, soft, patch = (v[order] for v in (index, raw, lit, soft, patch))
    found = _from_samples(
        points[index], normals[index], raw, lit, patch, soft, pixels, camera, notes, max_colors,
        any(v.windows for v in views))
    # an image with an unsure camera would put them somewhere
    sure = [v for s, v in zip(used, views) if s[3].score >= SURE_SCORE]
    dome = None
    for number, image, mask, camera in used:
        window = _round_window(image, mask) if number == front else None
        if window:
            (x, y, radius), colour = window
            box = 1.0, x - radius, y - radius, x + radius, y + radius
            placed = _view(mesh, points, normals, image, mask, camera, dense, (), [box]).cockpits
            dome = (*placed[0], colour) if placed else None
    return replace(
        found, told=other_sides, dome=dome, dense=_dense(dense, seen), guns=tuple(gun for v in sure for gun in v.guns),
        cockpits=tuple(cockpit for v in sure for cockpit in v.cockpits),
        windows=tuple(window for v in sure for window in v.windows))


@dataclass
class _View:
    """What one image shows of the sampled points."""

    index: np.ndarray  # of the points it sees
    rgb: np.ndarray  # their pixels
    lit: np.ndarray  # without the light
    patch: np.ndarray
    soft: np.ndarray  # pixels of the smoothed image
    # of the dense points: which are seen, their pixels without light
    dense_index: np.ndarray
    dense_lit: np.ndarray
    guns: list = field(default_factory=list)  # as in ImageColors
    cockpits: list = field(default_factory=list)
    windows: list = field(default_factory=list)


def _dense(dense, views) -> tuple:
    """(points, normals, colours, weights) of the dense points from (view, mask, camera, gain)
    of every image. A head-on look of the best image has the weight 1."""
    points, normals = dense
    sizes = []
    for _, mask, camera, _ in views:
        box = outline_box(mask)
        sizes.append(max(box[2] - box[0], box[3] - box[1]) ** 0.5 * camera.score**8)
    entries = []
    for (view, _, camera, gain), size in zip(views, sizes):
        facing = normals[view.dense_index] @ view_axes(camera.yaw, camera.pitch)[2]
        entries.append((
            view.dense_index, np.clip(view.dense_lit * gain, 0, 255),
            facing * size / max(sizes)))
    index, lit, weights = (np.concatenate(values) for values in zip(*entries))
    return points[index], normals[index], lit, weights


def _sample(mesh, count: int = _SAMPLES, seed: int = 0):
    points, faces = trimesh.sample.sample_surface(mesh, count, seed=seed)
    normals = np.asarray(mesh.face_normals)[faces]
    if mesh.volume < 0:  # faces wound inside out
        normals = -normals
    return np.asarray(points), normals


def _view(mesh, points, normals, image, mask, camera, dense, guns=(), cockpits=()) -> _View:
    smooth = ndimage.median_filter(image, (3, 3, 1))  # without noise and single pixels
    count = len(points)
    visible, rgb, near, patch, soft, spots = _visible_colors(
        mesh, np.concatenate([points, dense[0]]), np.concatenate([normals, dense[1]]),
        image, smooth, mask, camera, count)
    index = np.flatnonzero(visible[:count])
    there = np.flatnonzero(visible[count:])
    raw = rgb[index]
    lit = _without_shading(raw, normals[index], near[index]) if len(index) else raw
    other = rgb[count + there]
    if len(index) and len(there):
        # the light of the nearest sample that faces the same way
        width = 0.1 * np.ptp(points, axis=0).max()
        _, nearest = cKDTree(np.c_[points[index], normals[index] * width]).query(
            np.c_[dense[0][there], dense[1][there] * width])
        other = np.clip((other + 8) * ((lit + 8) / (raw + 8))[nearest] - 8, 0, 255)
    places = [_places(boxes, dense[0][there], dense[1][there], spots[count + there], camera)
              for boxes in (guns, cockpits)]
    windows, lamps = [], window_spots(image, mask)
    if len(lamps) and len(there):
        distance, nearest = cKDTree(spots[count + there]).query(lamps)
        near = distance <= _WINDOW_SIZE * max(mask.shape)
        windows = [(tuple(dense[0][k].tolist()), tuple(dense[1][k].tolist()))
                   for k in there[nearest[near]]]
    return _View(index, raw, lit, patch[index], soft[index], there, other, *places, windows)


def window_spots(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(x, y) of the small warm lights in dark surroundings that come in groups."""
    none = np.empty((0, 2))
    longer = max(np.ptp(k) for k in np.nonzero(mask))
    size = _WINDOW_SIZE * longer
    value = image.max(-1)
    around = ndimage.median_filter(value, int(size) | 1)
    red, green, blue = np.moveaxis(image, -1, 0)
    lit = (mask & (value - around > _WINDOW_ABOVE) & (around < _WINDOW_AROUND)
           & (red >= green) & (red - blue > 35) & (green > 0.55 * red))
    spots, count = ndimage.label(lit, np.ones((3, 3)))
    if not count:
        return none
    numbers = np.arange(1, count + 1)
    brightest = np.array(ndimage.maximum_position(image.sum(-1), spots, numbers))
    red, green, _ = image[tuple(brightest.T)].T
    sides = np.array([[s.stop - s.start for s in box] for box in ndimage.find_objects(spots)])
    pixels = np.bincount(spots.ravel())[1:]
    small = (sides.max(1) <= size) & (pixels >= 2)
    at = np.array(ndimage.center_of_mass(lit, spots, numbers))[:, ::-1] + 0.5

    def groups(kind):
        bright, share = kind
        found = at[small & (red >= bright) & (green >= share * red)]
        if len(found) < 3:
            return none
        return found[cKDTree(found).query(found, 3)[0][:, 2] < _WINDOW_NEAR * longer]

    return groups(_WINDOW_MAYBE) if len(groups(_WINDOW_SURE)) >= _WINDOWS else none


def _round_window(image: np.ndarray, mask: np.ndarray) -> tuple | None:
    """((x, y, radius), colour) of a large dark round window in the picture of the front, in
    pixels: the disc that is dark, also with struts, in a ring of bright hull."""
    values = image @ (0.3, 0.59, 0.11)
    hull = np.median(values[mask & (values > 0.5 * np.median(values[mask]))])
    # shares of dark and of bright cells; what lies outside of the ship is neither
    dark, bright = mask & (values < _WINDOW_DARK * hull), mask & (values > _WINDOW_HULL * hull)
    rows, columns = np.nonzero(mask)
    height = np.ptp(rows) + 1
    best = None
    for radius in range(max(4, round(_WINDOW_RADII[0] * height)),
                        round(_WINDOW_RADII[1] * height) + 1):
        reach = int(np.ceil(1.35 * radius))
        y, x = np.ogrid[-reach:reach + 1, -reach:reach + 1]
        away = np.hypot(x, y) / radius
        inner, ring = (away <= 0.95).astype(float), ((away > 1.12) & (away <= 1.3)).astype(float)

        def share(cells, kernel):
            return signal.fftconvolve(cells.astype(float), kernel, "same") / kernel.sum()

        inside, around = share(dark, inner), share(bright, ring)
        score = np.where((inside >= _WINDOW_FULL[0]) & (around >= _WINDOW_FULL[1]),
                         inside + around, 0)
        at = np.unravel_index(score.argmax(), score.shape)
        # the largest of about equally good ones
        if score[at] > 0 and (best is None or score[at] >= best[0] - 0.02):
            best = score[at], (float(at[1]), float(at[0]), float(radius))
    if best is None:
        return None
    x, y, radius = best[1]
    v, u = np.nonzero(dark)
    pane = np.hypot(u - x, v - y) <= 0.9 * radius
    return best[1], tuple(int(c) for c in np.median(image[v[pane], u[pane]], 0))


def _places(boxes, points, normals, spots, camera) -> list:
    """Where on the mesh the parts are that the image shows in these boxes."""
    if not len(boxes) or len(points) < 2:
        return []
    right = points @ view_axes(camera.yaw, camera.pitch, camera.roll)[0]
    down = points @ view_axes(camera.yaw, camera.pitch, camera.roll)[1]
    scale = (np.ptp(right) + np.ptp(down)) / max(np.ptp(spots, axis=0).sum(), 1e-9)
    found = []
    for score, *box in boxes:
        low, high = np.array(box[:2]), np.array(box[2:])
        # its middle: the corners show the hull around it
        inside = (np.abs(spots - (low + high) / 2) <= 0.3 * (high - low)).all(1)
        if np.count_nonzero(inside) >= _GUN_POINTS:
            size = float(np.sqrt(np.prod(high - low)) * scale)
            found.append((score, tuple(np.median(points[inside], 0).tolist()),
                          tuple(normals[inside].mean(0).tolist()), size))
    return found


def _core(mask: np.ndarray) -> np.ndarray:
    # no pixels near the outline: a fringe of the background is no paint
    return ndimage.binary_erosion(mask, iterations=max(2, max(mask.shape) // 200))


def _main_tone(lit: np.ndarray, max_colors: int) -> np.ndarray:
    """The typical pixel of the most frequent paint."""
    return np.median(lit[_palette(lit, max_colors)[0] == 0], axis=0)


def accent_of(rgb: np.ndarray, colours: list) -> np.ndarray:
    """Which of the accent colours each pixel belongs to, -1 none: colourful enough and of
    about its hue."""
    if not len(colours):
        return np.full(len(rgb), -1)
    lab, marks = _lab(rgb), _lab(np.array(colours, float))
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
    away = np.abs((hue[:, None] - np.degrees(np.arctan2(marks[:, 2], marks[:, 1])) + 180)
                  % 360 - 180)
    mark = (np.hypot(lab[:, 1], lab[:, 2]) > _FIELD_CHROMA) & (away.min(1) <= _ACCENT_HUE)
    return np.where(mark, away.argmin(1), -1)


def _from_samples(
    points, normals, rgb, lit, patch, soft, pixels, camera, notes, max_colors: int,
    windows: bool = False,
) -> ImageColors:
    """Palette and labels of seen points; pixels are (image, core) of the images."""
    labels, palette = _join_patches(
        rgb, lit, patch, _palette(lit, max_colors)[0], _directions(normals))
    palette[0] = tuple(
        int(v) for v in np.round(np.percentile(lit[labels == 0], _BRIGHTNESS, axis=0)))
    labels, palette, accents = _accents(soft, lit, labels, palette, pixels, max_colors)
    labels, palette, accents = _distinct(labels, palette, accents)
    palette, lights = _lights(palette, pixels)
    glow = tuple(sorted({*_glowing(labels, palette), *lights}))
    detail, tones = _tones(lit, labels, palette, accents, lights, MAX_COLORS - windows)
    return ImageColors(
        points, normals, labels, palette, camera, notes, glow, accents, detail, tuple(tones))


def _tones(lit: np.ndarray, labels: np.ndarray, palette: list, accents: tuple, lights: list,
           most: int = MAX_COLORS):
    """(labels, colours to add): the paints in steps, such as light, middle and dark grey.

    Samples of accents and of lights keep their label. The others take the nearest of the paints and of the
    tones that are far from all of them.
    """
    own = [*accents, *lights]
    plain = np.flatnonzero(~np.isin(labels, own))
    paints = [k for k in range(len(palette)) if k not in own]
    if not len(plain) or not paints:
        return labels, []
    values = _lab(lit[plain]) * _TONE_WEIGHT
    centres = _lab(np.array([palette[k] for k in paints], float)) * _TONE_WEIGHT

    def distances(centres):
        return np.stack([((values - c) ** 2).sum(-1) for c in centres], -1)

    fixed = len(centres)
    while len(centres) - fixed < most - len(palette):
        distance = distances(centres).min(-1)
        far = distance > _TONE_APART**2
        if far.mean() < _TONE_SHARE:
            break
        # the middle of the far samples of the side that has most of them
        darker = values[far, 0] < centres[0, 0]
        side = values[far][darker if darker.mean() >= 0.5 else ~darker]
        centres = np.r_[centres, np.median(side, 0)[None]]
        for _ in range(8):
            nearest = distances(centres).argmin(-1)
            for k in range(fixed, len(centres)):
                if (nearest == k).any():
                    centres[k] = np.median(values[nearest == k], 0)
    nearest = distances(centres).argmin(-1)
    tones, numbers = [], list(paints)
    for k in range(fixed, len(centres)):
        members = nearest == k
        apart = np.linalg.norm(centres[k] - centres[:k], axis=1).min()
        if members.mean() >= _TONE_SHARE and apart >= _TONE_APART / 2:
            numbers.append(len(palette) + len(tones))
            tones.append(tuple(int(v) for v in np.round(np.median(lit[plain[members]], axis=0))))
        else:
            numbers.append(-1)
    if -1 in numbers:
        kept = [n for n, number in enumerate(numbers) if number >= 0]
        nearest = np.array(kept)[distances(centres[kept]).argmin(-1)]
    detail = labels.copy()
    detail[plain] = np.array(numbers)[nearest]
    mark = accent_of(lit[plain], [palette[k] for k in accents])
    if accents:
        detail[plain[mark >= 0]] = np.array(accents)[mark[mark >= 0]]
    return detail, tones


def _lights(palette: list, pixels) -> tuple[list, list[int]]:
    """(palette with the colours of lights made bright, their indices): cool colours that are
    far brighter in an image than the ship around them, such as engines."""
    lights = []
    palette = list(palette)
    main_hue, main_saturation, _ = colorsys.rgb_to_hsv(*(v / 255 for v in palette[0]))
    for k in range(1, len(palette)):  # never the main colour
        hue, saturation, _ = colorsys.rgb_to_hsv(*(v / 255 for v in palette[k]))
        if not _LIGHT_HUES[0] <= hue <= _LIGHT_HUES[1] or saturation < 0.3:
            continue
        if main_saturation >= _SHEEN[1] and abs(hue - main_hue) <= _SHEEN[0]:
            continue  # the sheen of a ship of this colour
        for image, core in pixels:
            own = image[core]
            mine = own[accent_of(own, [palette[k]]) == 0]
            if len(mine) < max(_ACCENT_SPOT, _ACCENT_SHARE * len(own)):
                continue
            bright = np.percentile(mine.max(1), 90) / 255
            if bright >= max(_LIGHT_VALUE, np.median(own.max(1)) / 255 + _LIGHT_ABOVE):
                light = colorsys.hsv_to_rgb(hue, max(saturation, 0.6), 1.0)
                palette[k] = tuple(int(round(v * 255)) for v in light)
                lights.append(k)
                break
    return palette, lights


def ship_mask(image_rgba: Image.Image) -> np.ndarray | None:
    """The ship in a cut out image, None if there is none to be seen."""
    return _cut_to_ship(image_rgba)[1]


def _boxes(image_rgba: Image.Image) -> tuple[list, list]:
    """The guns and the cockpits noted in the image (jobs.py), in pixels of the image cut to
    the ship."""
    noted = [image_rgba.info.get(name) or [] for name in ("guns", "cockpits")]
    if not any(noted):
        return [], []
    _, mask, _, area = _crop(image_rgba)
    if mask is None:
        return [], []
    shrink = mask.shape[1] / (area[2] - area[0])
    left, top = area[:2]
    return tuple(
        [(score, (x0 - left) * shrink, (y0 - top) * shrink,
          (x1 - left) * shrink, (y1 - top) * shrink) for score, x0, y0, x1, y1 in boxes]
        for boxes in noted)


def _cut_to_ship(image_rgba: Image.Image):
    """_crop without the area."""
    return _crop(image_rgba)[:3]


def _crop(image_rgba: Image.Image):
    """(colours, mask, problem, area): the image cut to the ship, at most _MAX_SIDE pixels long.

    The mask is the alpha channel without specks. With a problem there is nothing to analyse.
    """
    rgba = image_rgba.convert("RGBA")
    alpha = rgba.getchannel("A").point(lambda a: 255 if a > 127 else 0)
    if alpha.getextrema() == (255, 255):
        return None, None, _OPAQUE_NOTE, None
    box = alpha.getbbox()
    if box is None:
        return None, None, _EMPTY_NOTE, None
    parts, _ = ndimage.label(np.asarray(alpha.crop(box)) > 0, np.ones((3, 3)))
    sizes = np.bincount(parts.ravel())
    sizes[0] = 0
    kept = sizes >= _SPECK * sizes.max()
    kept[0] = False
    mask = kept[parts]
    ys, xs = np.nonzero(mask)
    left, top = box[0] + int(xs.min()), box[1] + int(ys.min())
    right, bottom = box[0] + int(xs.max()) + 1, box[1] + int(ys.max()) + 1
    longer = max(right - left, bottom - top)
    if longer < _MIN_SIDE or len(xs) < _MIN_PIXELS:
        return None, None, _EMPTY_NOTE, None

    # a margin, so that the mask only reaches the border where the image cuts the ship off
    margin = max(4, longer // 20)
    area = (
        max(left - margin, 0), max(top - margin, 0),
        min(right + margin, rgba.width), min(bottom + margin, rgba.height))
    whole = Image.new("L", rgba.size)
    whole.paste(Image.fromarray(mask.astype(np.uint8) * 255), box[:2])
    shrink = min(1.0, _MAX_SIDE / max(area[2] - area[0], area[3] - area[1]))
    size = (round((area[2] - area[0]) * shrink), round((area[3] - area[1]) * shrink))
    colours = rgba.crop(area).resize(size, Image.NEAREST)
    cut = whole.crop(area).resize(size, Image.NEAREST)
    return np.asarray(colours)[..., :3].astype(float), np.asarray(cut) > 0, None, area


def _directions(normals: np.ndarray) -> np.ndarray:
    """Which of the six axis directions (+x, +y, +z, -x, -y, -z) is closest to each normal."""
    return np.concatenate([normals, -normals], 1).argmax(1)


def _visible_colors(mesh, points, normals, image, smooth, mask, camera, framing):
    """Which points the camera sees, the pixel colour at every point, the surface directions
    that appear around that pixel (N x 6), the flat patch of the image that the pixel
    belongs to (0 for none) and the pixel of the smoothed image."""
    centre = mesh.bounds.mean(0)
    dense, faces = trimesh.sample.sample_surface(mesh, _DEPTH_SAMPLES, seed=1)
    dense = np.asarray(dense) - centre
    radius = max(float(np.linalg.norm(dense, axis=1).max()), 1e-12)
    box = outline_box(mask)
    cut = cut_sides(mask)
    # sizes on the image relate to the ship
    longer = int(max(box[2] - box[0], box[3] - box[1]))

    def pixels(view, x, y):
        column = np.clip(np.floor(x).astype(int), 0, mask.shape[1] - 1)
        row = np.clip(np.floor(y).astype(int), 0, mask.shape[0] - 1)
        return row, column

    # both sets of points are framed by the dense one
    dense_view = project(dense, camera, radius)
    view = project(points - centre, camera, radius)
    # only the first `framing` points help to fit the outline: more must not shift it
    both = np.concatenate([dense_view[:, :2], view[:framing, :2]])
    view[framing:, :2] = np.clip(view[framing:, :2], both.min(0), both.max(0))
    count = len(dense)
    x, y = to_pixels(np.concatenate([dense_view, view]), box, camera, cut)
    dense_row, dense_column = pixels(dense_view, x[:count], y[:count])
    row, column = pixels(view, x[count:], y[count:])

    # depth buffer on a coarse raster
    coarse = max(2, longer // 350)
    depth = np.full((mask.shape[0] // coarse + 1, mask.shape[1] // coarse + 1), -np.inf)
    np.maximum.at(depth, (dense_row // coarse, dense_column // coarse), dense_view[:, 2])
    front = view[:, 2] > depth[row // coarse, column // coarse] - 0.02 * radius
    facing = normals @ view_axes(camera.yaw, camera.pitch)[2] > 0.15

    # direction of the frontmost surface per pixel
    order = np.argsort(dense_view[:, 2], kind="stable")
    seen = np.full(mask.shape, -1, np.int8)
    normal = np.asarray(mesh.face_normals)[faces[order]]
    if mesh.volume < 0:
        normal = -normal
    seen[dense_row[order], dense_column[order]] = _directions(normal)
    reach = 2 * max(3, longer // 150) + 1
    near = np.stack(
        [ndimage.maximum_filter(seen == k, reach)[row, column] for k in range(6)], 1)

    # pixels of like colour that hang together
    spread = ndimage.maximum_filter(image, (3, 3, 1)) - ndimage.minimum_filter(image, (3, 3, 1))
    level = (smooth // _LEVEL).astype(int)
    patches = _connected(mask & (spread.max(-1) < _FLAT), level @ (64, 8, 1))
    # the pixels of the edges around a patch belong to it
    distance, (near_row, near_column) = ndimage.distance_transform_edt(
        patches == 0, return_indices=True)
    patches = np.where(distance <= max(2, longer // 300), patches[near_row, near_column], 0)

    # pixels at the outline are mixed with the background
    inner = ndimage.binary_erosion(mask, iterations=max(1, longer // 500))
    if inner.sum() < mask.sum() / 2:
        inner = mask
    seen_at = facing & front & inner[row, column]
    return (seen_at, image[row, column], near, patches[row, column], smooth[row, column],
            np.stack([x[count:], y[count:]], 1))


def _connected(mask: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Number (from 1) of the region of every pixel in the mask, 0 outside; neighbours belong
    to one region if they have the same key."""
    index = np.arange(mask.size).reshape(mask.shape)
    rows, columns = [], []
    for first, second in (
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
    ):
        joined = mask[first] & mask[second] & (key[first] == key[second])
        rows.append(index[first][joined])
        columns.append(index[second][joined])
    rows, columns = np.concatenate(rows), np.concatenate(columns)
    graph = sparse.coo_matrix((np.ones(len(rows)), (rows, columns)), (mask.size,) * 2)
    _, region = csgraph.connected_components(graph, directed=False)
    numbers = np.zeros(mask.shape, int)
    numbers[mask] = np.unique(region.reshape(mask.shape)[mask], return_inverse=True)[1] + 1
    return numbers


def _without_shading(rgb: np.ndarray, normals: np.ndarray, near: np.ndarray):
    """Remove the light from the colours.


    The logarithm of the brightness is fitted as a function of the surface direction within
    samples of like hue, with little weight for outliers. The outline of a mesh never matches
    the image exactly: a sample that does not fit its own direction takes the light of a
    direction seen around its pixel if that one fits.
    """
    share = (rgb + 4)[:, :2] / (rgb + 4).sum(1, keepdims=True)
    _, hue = np.unique(np.round(share * 14).astype(int), axis=0, return_inverse=True)
    hue = hue.ravel()
    brightness = np.log(rgb.max(1) + 8)
    # shares of the six axis directions; they sum to 1 for every unit normal
    directions = np.c_[np.maximum(normals, 0), np.maximum(-normals, 0)] ** 2
    common = np.flatnonzero(np.bincount(hue) > 0.02 * len(rgb))
    used = np.isin(hue, common)
    if not used.any():
        return rgb
    design = np.c_[directions[used], (hue[used][:, None] == common[None]).astype(float)]
    # centred, so that the ridge does not pull the offsets of the hues towards black
    target = brightness[used] - brightness[used].mean()
    weight = np.ones(len(target))
    for _ in range(8):
        ridge = 1e-5 * weight.sum() * np.eye(design.shape[1])
        solution = np.linalg.lstsq(
            design.T @ (design * weight[:, None]) + ridge,
            design.T @ (weight * target), rcond=None)[0]
        weight = 1 / np.maximum(np.abs(target - design @ solution), 0.03)
    light = directions @ solution[:6]

    offsets = np.full(len(common), np.nan) if not len(common) else solution[6:]
    group = np.clip(np.searchsorted(common, hue), 0, len(common) - 1)
    albedo = brightness - brightness[used].mean() - offsets[group]
    misfit = np.where(used, np.abs(albedo - light), 0)
    # light of the six axis directions, where the fit knows it
    known = np.isin(np.arange(6), _directions(normals[used]))
    others = np.where(near & known, np.abs(albedo[:, None] - solution[:6]), np.inf)
    best = others.argmin(1)
    relit = (misfit > _MISFIT) & (others[np.arange(len(best)), best] < _MISFIT / 2)
    light = np.where(relit, solution[:6][best], light)
    gain = np.exp(np.clip(np.percentile(light, 75) - light, -1.2, 1.2))
    return np.clip((rgb + 8) * gain[:, None] - 8, 0, 255)


def _lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array(
        [[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
    xyz /= np.array([0.9505, 1, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _palette(rgb: np.ndarray, max_colors: int):
    """k-means with as few colours as cover the samples; the most frequent colour is first."""
    values = _lab(rgb) * _LAB_WEIGHT
    # start at the typical colour: a chance sample between two paints would hide both
    centres = np.median(values, 0)[None]

    def nearest(centres):
        distance = np.stack([((values - c) ** 2).sum(-1) for c in centres], -1)
        return distance.argmin(-1), distance.min(-1)

    for _ in range(max_colors - 1):
        _, distance = nearest(centres)
        limit = np.percentile(distance, 99.5)
        if limit < _SAME_COLOUR**2:
            break
        far = np.argmax(np.where(distance <= limit, distance, 0))
        centres = np.r_[centres, values[[far]]]
    for _ in range(25):
        labels, _ = nearest(centres)
        centres = np.array([
            np.median(values[labels == k], 0) if (labels == k).any() else centres[k]
            for k in range(len(centres))
        ])

    # join colours that moved together, keep the larger one
    counts = np.bincount(nearest(centres)[0], minlength=len(centres))
    kept: list[int] = []
    for k in np.argsort(-counts, kind="stable"):
        if counts[k] >= _MIN_COLOUR_SHARE * len(values) and all(np.linalg.norm(centres[k] - centres[j]) >= _SAME_COLOUR for j in kept):
            kept.append(int(k))
    labels, _ = nearest(centres[kept])
    order = np.argsort(-np.bincount(labels, minlength=len(kept)), kind="stable")
    order = [int(k) for k in order if (labels == k).any()]
    palette = [
        tuple(int(v) for v in np.round(np.median(rgb[labels == k], axis=0))) for k in order
    ]
    rank = np.zeros(len(kept), int)
    rank[order] = np.arange(len(order))
    return rank[labels], palette


def _join_patches(raw, rgb, patch, labels, directions):
    """Give all samples of a flat patch of the image one colour.

    A patch of like pixels is one paint. Where mesh and image do not match, some of its
    samples get the light of a wrong face and with it another colour: beige turns white or
    dark grey. They take the colour of the clear majority of their patch; where the pixels are
    all the same, of any majority, as they cannot be two paints. A patch may be wrong
    as a whole: it joins the more frequent colour (labels are ordered by frequency) that has a
    patch of the very same pixels on faces of the same direction (a patch faces every
    direction that a good part of its samples has).
    """
    count = labels.max() + 1
    votes = np.bincount(patch * count + labels, minlength=(patch.max() + 1) * count)
    votes = votes.reshape(-1, count)
    clear = (patch > 0) & (votes.max(1) > _PATCH_SHARE * votes.sum(1))[patch]
    labels = np.where(clear, votes.argmax(1)[patch], labels)

    # pixel colour of every patch, joined towards the more frequent colours
    order = np.argsort(patch, kind="stable")
    ids, starts = np.unique(patch[order], return_index=True)
    groups = [g for i, g in zip(ids, np.split(order, starts[1:])) if i and len(g) >= _PATCH_SAMPLES]
    if groups:
        shade = np.array([np.median(raw[g], axis=0) for g in groups])
        colour = np.array([np.bincount(labels[g]).argmax() for g in groups])
        # where mesh and image do not match, one face of the image lies on several of the mesh
        parts = np.array([np.bincount(directions[g], minlength=6) / len(g) for g in groups])
        faces = (parts >= _FACE_SHARE) | (parts == parts.max(1, keepdims=True))
        joined = colour.copy()
        # from the rarest of the frequent colours up, so that the most frequent one wins
        for k in range(count - 2, -1, -1):
            for direction in range(6):
                here = faces[:, direction]
                # few distinct shades, however many patches there are
                shades = np.unique(np.round(shade[here & (colour == k)]), axis=0)
                if len(shades):
                    apart = np.abs(shade[:, None] - shades[None]).max(-1)
                    joined[here & (apart <= _SAME_PIXEL).any(1) & (colour > k)] = k
        # patches that stay and mix different pixels keep their samples of other colours
        for g, pixel, before, k in zip(groups, shade, colour, joined):
            uniform = (np.abs(raw[g] - pixel).max(1) <= _SAME_PIXEL).mean() >= _UNIFORM_SHARE
            if uniform or k != before:
                labels[g] = k

    # drop what has become rare, the most frequent colour first
    counts = np.bincount(labels, minlength=count)
    kept = [
        int(k) for k in np.argsort(-counts, kind="stable")
        if counts[k] >= _MIN_COLOUR_SHARE * len(labels)
    ]
    lab = _lab(rgb) * _LAB_WEIGHT
    centres = np.array([np.median(lab[labels == k], 0) for k in kept])
    nearest = np.stack([((lab - c) ** 2).sum(-1) for c in centres], -1).argmin(-1)
    rank = np.full(count, -1)
    rank[kept] = np.arange(len(kept))
    labels = np.where(rank[labels] >= 0, rank[labels], nearest)
    palette = [
        tuple(int(v) for v in np.round(np.median(rgb[labels == k], axis=0)))
        for k in range(len(kept))
    ]
    return labels, palette


def _accents(rgb, lit, labels, palette, pixels, max_colors: int):
    """Add the hues that no base colour has, such as small red or yellow marks.

    rgb are smoothed image colours at the samples; pixels are (image, core) pairs, core being
    the pixels that are clearly part of the ship. An accent needs a spot of its hue there. If there is no
    room, the rarest base colours are dropped, but two of them stay. Base colours with a hue that
    the main colour does not have are accents themselves unless they cover much of the ship or
    glow.
    """
    lab = _lab(rgb)
    base = np.array([np.median(lab[labels == k, 1:], 0) for k in range(len(palette))])
    share = np.bincount(labels, minlength=len(palette)) / len(labels)
    away = np.abs((np.degrees(np.arctan2(base[:, 1], base[:, 0]) - np.arctan2(*base[0, ::-1]))
                   + 180) % 360 - 180)
    chroma = np.hypot(*base.T)
    own = ((chroma > _ACCENT_CHROMA) & (share <= _ACCENT_MOST)
           & ((chroma[0] <= _ACCENT_CHROMA) | (away > _ACCENT_HUE)))
    own[[0, *_glowing(labels, palette)]] = False  # lights are kept however small as well
    if own.any():
        given = labels, palette
        labels, palette = _without(lit, labels, palette, np.flatnonzero(~own))
        base = base[~own]

    def apart(values):
        """Far from every base colour, and no shade of one that has a hue."""
        distance = np.linalg.norm(values[:, None, 1:] - base, axis=-1)
        hue = np.degrees(np.arctan2(base[:, 1], base[:, 0]))
        shade = within(hue_of(values)[:, None], hue) & (np.hypot(*base.T) > _ACCENT_CHROMA)
        return (distance.min(1) > _ACCENT_CHROMA) & ~shade.any(1)

    def hue_of(values):
        return np.degrees(np.arctan2(values[:, 2], values[:, 1]))

    def within(hues, centre):
        return np.abs((hues - centre + 180) % 360 - 180) <= _ACCENT_HUE

    hues = hue_of(lab)
    colours_of = [image[core] for image, core in pixels]
    strong = _lab(np.concatenate(colours_of))
    strong_hues, odd = hue_of(strong), apart(strong)
    left = apart(lab)
    need = max(_ACCENT_SAMPLES, _ACCENT_SHARE * len(labels))
    found = []  # (samples, colour)
    while left.sum() >= need:
        counts = np.histogram(hues[left], 36, (-180, 180))[0]
        densest = (counts + np.roll(counts, 1) + np.roll(counts, -1)).argmax()
        centre = -175 + 10 * densest
        group = left & within(hues, centre)
        if group.sum() < need:
            break
        left &= ~group
        alike = odd & within(strong_hues, centre)
        alike = np.concatenate([
            _spots(part, core) for part, (_, core) in zip(
                np.split(alike, np.cumsum([len(c) for c in colours_of])[:-1]), pixels)])
        if not alike.any():
            continue
        alike, colours = strong[alike], np.concatenate(colours_of)[alike]
        chroma = np.hypot(alike[:, 1], alike[:, 2])
        strong_colour = _saturated(
            np.median(colours[chroma >= np.percentile(chroma, _STRONGEST)], axis=0))
        typical = group & (np.hypot(lab[:, 1], lab[:, 2]) >= np.percentile(
            np.hypot(lab[:, 1], lab[:, 2])[group], _STRONGEST) / 2)
        washed = _saturation(np.median(lit[typical], axis=0)) < _WASHED * _saturation(strong_colour)
        if group.mean() >= (_WASHED_LARGE if washed else _ACCENT_LARGE):
            # pixels that are mixed with the surroundings are those of the nearer colour
            group = typical
            colour = tuple(int(v) for v in np.round(np.median(lit[group], axis=0)))
        else:
            colour = strong_colour
        found.append((group, colour))
    if not found:
        return *(given if own.any() else (labels, palette)), ()

    found = sorted(found, key=lambda f: -f[0].sum())[:max_colors - min(len(palette), 2)]
    keep = min(len(palette), max_colors - len(found))
    if keep < len(palette):
        labels, palette = _without(lit, labels, palette, np.arange(keep))
    labels = labels.copy()
    for number, (group, _) in enumerate(found):
        labels[group] = len(palette) + number
    accents = tuple(range(len(palette), len(palette) + len(found)))
    return labels, palette + [colour for _, colour in found], accents


def _without(lit: np.ndarray, labels: np.ndarray, palette: list, kept: np.ndarray) -> tuple:
    """(labels, palette) with only the kept colours: the others' samples take the nearest."""
    values = _lab(lit) * _LAB_WEIGHT
    centres = np.array([np.median(values[labels == k], 0) for k in kept])
    rank = np.full(len(palette), -1)
    rank[kept] = np.arange(len(kept))
    dropped = rank[labels] < 0
    labels = rank[labels]
    labels[dropped] = ((values[dropped, None] - centres) ** 2).sum(-1).argmin(1)
    return labels, [palette[k] for k in kept]


def _spots(alike: np.ndarray, core: np.ndarray) -> np.ndarray:
    """Of the alike pixels of the core, those that hang together."""
    where = np.zeros(core.shape, bool)
    where[core] = alike
    spots, _ = ndimage.label(where, np.ones((3, 3)))
    sizes = np.bincount(spots.ravel())
    sizes[0] = 0
    return sizes[spots[core]] >= max(_ACCENT_SPOT, core.sum() * _ACCENT_SPOT_SHARE)


def _saturation(colour) -> float:
    return 1 - min(colour) / max(*colour, 1)


def _saturated(colour: np.ndarray) -> tuple[int, int, int]:
    grey = colour @ (0.299, 0.587, 0.114)
    boosted = np.clip(grey + _ACCENT_BOOST * (colour - grey), 0, 255)
    return tuple(int(v) for v in np.round(boosted))


def _distinct(labels, palette, accents):
    """Join colours that ended up closer than _SAME_COLOUR into the earlier one."""
    lab = _lab(np.array(palette, float)) * _LAB_WEIGHT
    kept: list[int] = []
    target = np.arange(len(palette))
    for k in range(len(palette)):
        same = [n for n, j in enumerate(kept) if np.linalg.norm(lab[k] - lab[j]) < _SAME_COLOUR]
        target[k] = same[0] if same else len(kept)
        if not same:
            kept.append(k)
    return (
        target[labels], [palette[k] for k in kept],
        tuple(n for n, k in enumerate(kept) if k in accents))


def _glowing(labels: np.ndarray, palette) -> tuple[int, ...]:
    """Colours that are rare and clearly brighter and more saturated than the rest."""
    hsv = [colorsys.rgb_to_hsv(*(v / 255 for v in colour)) for colour in palette]
    share = np.bincount(labels, minlength=len(palette)) / max(len(labels), 1)
    bright = [
        k for k, (_, saturation, value) in enumerate(hsv)
        if value >= _GLOW_VALUE and saturation >= _GLOW_SATURATION and share[k] <= _GLOW_SHARE
    ]
    dull = [k for k in range(len(palette)) if k not in bright]
    if not dull:
        return ()
    colourful = max(hsv[k][1] * hsv[k][2] for k in dull)
    main = hsv[0][2]  # the palette is ordered by share
    return tuple(
        k for k in bright
        if hsv[k][1] * hsv[k][2] >= colourful + _GLOW_COLOURFUL
        and hsv[k][2] >= main + _GLOW_BRIGHTER
    )


def assign_colors(image: ImageColors, cells: Cells) -> ColorResult:
    """Let the seen surface points vote for the colour of their cell.

    On a symmetric ship both sides share their votes. Surface cells without votes take the main
    colour. Inner cells get -1.
    """
    solid = cells.labels >= 0
    surface = solid & ~ndimage.binary_erosion(solid)
    shape = cells.labels.shape
    votes = np.zeros(shape + (len(image.palette),))
    if len(image.points):
        # a little inwards, so that the point lies in the cell behind the surface
        extent = np.ptp(image.points, axis=0).max()
        inwards = image.points - image.normals * extent * 1.5 / 512
        ship = (inwards - cells.centre) * cells.scale

        def vote(into, points):
            index = tuple(
                np.clip(np.searchsorted(cells.cuts[a], points[:, a], "right") - 1, 0, shape[a] - 1)
                for a in range(3))
            np.add.at(into, (*index, image.labels), 1)

        vote(votes, ship)
        if cells.mirrored and not cells.symmetric:
            # cells the image does not show take the colours of the mirrored place
            other = np.zeros_like(votes)
            vote(other, ship * (-1, 1, 1))
            votes = np.where(votes.sum(-1, keepdims=True) > 0, votes, other)
    if cells.symmetric and cells.one_sided is None:
        votes = votes + votes[::-1]
    elif cells.symmetric:
        # one-sided cells keep their own colours and give none to the other side
        own = cells.one_sided[..., None]
        hull = np.where(own, 0, votes)
        votes = np.where(own, votes, hull + hull[::-1])

    # neighbours count a little, which removes speckles
    spread = np.zeros_like(votes)
    for axis in range(3):
        for step in (-1, 1):
            moved = np.roll(votes, step, axis)
            edge = [slice(None)] * 4
            edge[axis] = 0 if step > 0 else -1
            moved[tuple(edge)] = 0
            spread += moved
    votes = votes + 0.35 * spread * (votes.sum(-1, keepdims=True) > 0)

    seen = votes.sum(-1) >= 2
    colors = np.where(seen, votes.argmax(-1), -1)
    colors = np.where(surface, np.where(colors < 0, 0, colors), -1)

    # a colour on a negligible part of the surface is noise
    dx, dy, dz = np.meshgrid(*(np.diff(c) for c in cells.cuts), indexing="ij")
    size = np.where(surface, dx * dy + dy * dz + dx * dz, 0)
    area = np.bincount(colors[surface], size[surface], len(image.palette))
    negligible = np.flatnonzero(area < _MIN_AREA_SHARE * area.sum())
    negligible = negligible[~np.isin(negligible, image.accents)]
    colors = np.where(np.isin(colors, negligible[negligible > 0]), 0, colors)

    # colours that no cell got are left out
    used = sorted({0} | set(colors[colors >= 0].tolist()))
    rank = np.full(len(image.palette) + 1, -1)
    rank[used] = np.arange(len(used))
    return ColorResult(
        colors=rank[colors],
        palette=["ff%02x%02x%02x" % image.palette[k] for k in used],
        camera=image.camera,
        notes=image.notes,
        glow=tuple(int(rank[k]) for k in image.glow if rank[k] >= 0),
    )
