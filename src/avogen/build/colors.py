"""Take the colours of a ship from its image: estimated camera, palette, one colour per cell."""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

from avogen.build.camera import Camera, find_camera, outline_box, project, to_pixels, view_axes

if TYPE_CHECKING:
    from avogen.build.hull import Cells

# below this overlap of the outlines the camera is not trusted
MIN_SCORE = 0.6
_SAMPLES = 60_000
# points of the depth buffer that decides which samples the camera sees
_DEPTH_SAMPLES = 300_000
# log brightness that a sample may differ from the light model before it is doubted
_MISFIT = 0.15
# samples seen by the camera that are needed to take colours from them
_MIN_VISIBLE = 50
# colours closer than this (CIELAB, lightness weighted down) are one colour
_SAME_COLOUR = 10.0
_LAB_WEIGHT = np.array([0.35, 1.0, 1.0])
# rarer colours are taken for outliers, such as pixels of a neighbouring face at an edge
_MIN_COLOUR_SHARE = 0.015
_FALLBACK_RGB = (184, 168, 156)  # as hull.DEFAULT_COLOR
# a colour glows if it is rare, this bright and saturated, this much more colourful
# (saturation * value) than the dull colours and this much brighter than the main colour
_GLOW_VALUE, _GLOW_SATURATION, _GLOW_SHARE = 0.85, 0.5, 0.2
_GLOW_COLOURFUL, _GLOW_BRIGHTER = 0.2, 0.1

_NO_CAMERA_NOTE = (
    "Die Blickrichtung des Bildes ließ sich nicht bestimmen. "
    "Das Schiff ist einfarbig in der Hauptfarbe des Bildes."
)
_EMPTY_NOTE = "Im Bild ist kein Schiff zu sehen. Das Schiff hat die Standardfarbe."


@dataclass
class ColorResult:
    colors: np.ndarray  # index into palette per cell, -1 where any colour fits
    palette: list[str]  # "ffrrggbb", the most frequent first
    camera: Camera
    note: str | None
    glow: tuple[int, ...] = ()  # palette indices that should light up


@dataclass
class ImageColors:
    """What the image says about the surface of the mesh; independent of the block grid."""

    points: np.ndarray  # surface points seen by the camera, in mesh coordinates
    normals: np.ndarray
    labels: np.ndarray  # palette index per point
    palette: list[tuple[int, int, int]]
    camera: Camera
    note: str | None
    glow: tuple[int, ...]


def color_cells(
    mesh, cells: Cells, image_rgba: Image.Image, max_colors: int = 5
) -> ColorResult:
    """One colour per surface cell; the alpha channel of the image marks the ship."""
    return assign_colors(analyse_image(mesh, image_rgba, max_colors), cells)


def analyse_image(mesh, image_rgba: Image.Image, max_colors: int = 5) -> ImageColors:
    """Find the camera and the colours of the surface points it sees."""
    pixels = np.asarray(image_rgba.convert("RGBA"))
    image, mask = pixels[..., :3].astype(float), pixels[..., 3] > 127
    camera = find_camera(mesh, mask)
    none = np.empty((0, 3))

    def plain(rgb, note):
        colour = tuple(int(v) for v in np.round(rgb))
        return ImageColors(none, none, np.empty(0, int), [colour], camera, note, ())

    if not mask.any():
        return plain(_FALLBACK_RGB, _EMPTY_NOTE)
    if camera.score < MIN_SCORE:
        return plain(np.median(image[mask], axis=0), _NO_CAMERA_NOTE)

    points, faces = trimesh.sample.sample_surface(mesh, _SAMPLES, seed=0)
    points = np.asarray(points)
    normals = np.asarray(mesh.face_normals)[faces]
    if mesh.volume < 0:  # faces wound inside out
        normals = -normals
    visible, rgb, near = _visible_colors(mesh, points, normals, image, mask, camera)
    if visible.sum() < _MIN_VISIBLE:
        return plain(np.median(image[mask], axis=0), _NO_CAMERA_NOTE)
    points, normals, rgb = points[visible], normals[visible], rgb[visible]
    lit = _without_shading(rgb, normals, near[visible])
    labels, palette = _join_shades(rgb, lit, *_palette(lit, max_colors))
    return ImageColors(points, normals, labels, palette, camera, None, _glowing(labels, palette))


def _directions(normals: np.ndarray) -> np.ndarray:
    """Which of the six axis directions (+x, +y, +z, -x, -y, -z) is closest to each normal."""
    return np.concatenate([normals, -normals], 1).argmax(1)


def _visible_colors(mesh, points, normals, image, mask, camera):
    """Which points the camera sees, the pixel colour at every point and the surface
    directions that appear around that pixel (N x 6)."""
    centre = mesh.bounds.mean(0)
    dense, faces = trimesh.sample.sample_surface(mesh, _DEPTH_SAMPLES, seed=1)
    dense = np.asarray(dense) - centre
    radius = max(float(np.linalg.norm(dense, axis=1).max()), 1e-12)
    box = outline_box(mask)

    def pixels(view, x, y):
        column = np.clip(np.floor(x).astype(int), 0, mask.shape[1] - 1)
        row = np.clip(np.floor(y).astype(int), 0, mask.shape[0] - 1)
        return row, column

    # both sets of points are framed by the dense one
    dense_view = project(dense, camera, radius)
    view = project(points - centre, camera, radius)
    count = len(dense)
    x, y = to_pixels(np.concatenate([dense_view, view]), box, camera)
    dense_row, dense_column = pixels(dense_view, x[:count], y[:count])
    row, column = pixels(view, x[count:], y[count:])

    # depth buffer on a coarse raster
    coarse = max(2, max(mask.shape) // 350)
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
    reach = 2 * max(3, max(mask.shape) // 150) + 1
    near = np.stack(
        [ndimage.maximum_filter(seen == k, reach)[row, column] for k in range(6)], 1)

    # pixels at the outline are mixed with the background
    inner = ndimage.binary_erosion(mask, iterations=max(1, max(mask.shape) // 500))
    if inner.sum() < mask.sum() / 2:
        inner = mask
    return facing & front & inner[row, column], image[row, column], near


def _without_shading(rgb: np.ndarray, normals: np.ndarray, near: np.ndarray) -> np.ndarray:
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
    replace = (misfit > _MISFIT) & (others[np.arange(len(best)), best] < _MISFIT / 2)
    light = np.where(replace, solution[:6][best], light)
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
    rng = np.random.default_rng(0)
    centres = values[[rng.integers(len(values))]]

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


def _join_shades(raw: np.ndarray, rgb: np.ndarray, labels: np.ndarray, palette):
    """Drop colours whose pixels look like those of a more frequent colour.

    Where mesh and image do not match, a sample gets the wrong light: beige turns white or
    dark grey. Its pixels still are the ones that the beige samples have.
    """
    pixels = np.round(raw / 6).astype(int)
    target = list(range(len(palette)))
    for k in range(1, len(palette)):  # the most frequent colour is first
        own = pixels[labels == k]
        for j in range(k):
            if target[j] != j:
                continue
            levels, counts = np.unique(pixels[labels == j], axis=0, return_counts=True)
            levels = levels[counts >= 0.02 * counts.sum()]
            explained = (np.abs(own[:, None] - levels[None]).max(-1) <= 1).any(1)
            if explained.mean() > 0.6:
                target[k] = j
                break
    kept = sorted(set(target))
    labels = np.searchsorted(kept, np.array(target)[labels])
    palette = [
        tuple(int(v) for v in np.round(np.median(rgb[labels == n], axis=0)))
        for n in range(len(kept))
    ]
    return labels, palette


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

    Surface cells without votes take the colour of their mirror image (in x), else the main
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
        index = tuple(
            np.clip(np.searchsorted(cells.cuts[a], ship[:, a], "right") - 1, 0, shape[a] - 1)
            for a in range(3))
        np.add.at(votes, (*index, image.labels), 1)
    if cells.symmetric:
        votes = votes + votes[::-1]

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
    if not cells.symmetric:
        x = cells.cuts[0]
        mirror = np.searchsorted(x, -(x[:-1] + x[1:]) / 2, "right") - 1
        inside = (mirror >= 0) & (mirror < shape[0])
        mirrored = np.where(
            inside[:, None, None], colors[np.clip(mirror, 0, shape[0] - 1)], -1)
        colors = np.where(colors < 0, mirrored, colors)
    colors = np.where(surface, np.where(colors < 0, 0, colors), -1)

    # colours that no cell got are left out
    used = sorted({0} | set(colors[colors >= 0].tolist()))
    rank = np.full(len(image.palette) + 1, -1)
    rank[used] = np.arange(len(used))
    return ColorResult(
        colors=rank[colors],
        palette=["ff%02x%02x%02x" % image.palette[k] for k in used],
        camera=image.camera,
        note=image.note,
        glow=tuple(int(rank[k]) for k in image.glow if rank[k] >= 0),
    )
