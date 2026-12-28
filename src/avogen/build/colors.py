"""Take the colours of a ship from its image: estimated camera, palette, one colour per cell."""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage, sparse
from scipy.sparse import csgraph

from avogen.build.camera import (
    Camera, cut_sides, find_camera, outline_box, project, to_pixels, view_axes,
)

if TYPE_CHECKING:
    from avogen.build.hull import Cells

# below this overlap of the outlines the camera is not trusted, below the second it is doubted
MIN_SCORE, _SURE_SCORE = 0.6, 0.75
# longer side of the image that is analysed, and the smallest ship in it that counts
_MAX_SIDE, _MIN_SIDE, _MIN_PIXELS = 1024, 16, 200
# parts of the mask smaller than this share of the largest one are specks
_SPECK = 0.005
# colours on less than this share of the surface are dropped
_MIN_AREA_SHARE = 0.003
_SAMPLES = 60_000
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
# rarer colours are taken for outliers, such as pixels of a neighbouring face at an edge
_MIN_COLOUR_SHARE = 0.015
_FALLBACK_RGB = (184, 168, 156)  # as hull.DEFAULT_COLOR
# the main colour is this percentile of its samples, so that it is not darker than in the image
_BRIGHTNESS = 65
# accents: hues at least this far (CIELAB a, b) from every base colour, within this many degrees
# of each other, on this share of the seen surface; their colour is that of the most colourful
# pixels of the image
_ACCENT_CHROMA, _ACCENT_HUE, _ACCENT_SHARE, _ACCENT_SAMPLES = 12.0, 30.0, 0.001, 8
_STRONGEST = 90  # percentile
_ACCENT_SPOT, _ACCENT_SPOT_SHARE = 4, 1e-4  # pixels that hang together
# accents look pale on a ship: their distance from grey grows by this, at the same brightness
_ACCENT_BOOST = 1.5
# a colour glows if it is rare, this bright and saturated, this much more colourful
# (saturation * value) than the dull colours and this much brighter than the main colour
_GLOW_VALUE, _GLOW_SATURATION, _GLOW_SHARE = 0.85, 0.5, 0.2
_GLOW_COLOURFUL, _GLOW_BRIGHTER = 0.2, 0.1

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
    camera = find_camera(mesh, mask)
    notes = (_CUT_NOTE,) if any(cut_sides(mask)) else ()
    if camera.score < MIN_SCORE:
        return plain(np.median(image[mask], axis=0), camera, *notes, _NO_CAMERA_NOTE)
    if camera.score < _SURE_SCORE:
        notes += (_UNSURE_NOTE,)
    if camera.rivals:
        notes += (_AMBIGUOUS_NOTE,)

    points, faces = trimesh.sample.sample_surface(mesh, _SAMPLES, seed=0)
    points = np.asarray(points)
    normals = np.asarray(mesh.face_normals)[faces]
    if mesh.volume < 0:  # faces wound inside out
        normals = -normals
    smooth = ndimage.median_filter(image, (3, 3, 1))  # without noise and single pixels
    visible, rgb, near, patch, soft = _visible_colors(
        mesh, points, normals, image, smooth, mask, camera)
    if visible.sum() < _MIN_VISIBLE:
        return plain(np.median(image[mask], axis=0), camera, *notes, _NO_CAMERA_NOTE)
    points, normals, rgb = points[visible], normals[visible], rgb[visible]
    lit = _without_shading(rgb, normals, near[visible])
    labels, palette = _join_patches(
        rgb, lit, patch[visible], _palette(lit, max_colors)[0], _directions(normals))
    palette[0] = tuple(
        int(v) for v in np.round(np.percentile(lit[labels == 0], _BRIGHTNESS, axis=0)))
    # no pixels near the outline: a fringe of the background is no paint
    core = ndimage.binary_erosion(mask, iterations=max(2, max(mask.shape) // 200))
    labels, palette, accents = _accents(
        soft[visible], lit, labels, palette, image, core, max_colors)
    labels, palette, accents = _distinct(labels, palette, accents)
    glow = _glowing(labels, palette)
    return ImageColors(points, normals, labels, palette, camera, notes, glow, accents)


def ship_mask(image_rgba: Image.Image) -> np.ndarray | None:
    """The ship in a cut out image, None if there is none to be seen."""
    return _cut_to_ship(image_rgba)[1]


def _cut_to_ship(image_rgba: Image.Image):
    """(colours, mask, problem): the image cut to the ship, at most _MAX_SIDE pixels long.

    The mask is the alpha channel without specks. With a problem there is nothing to analyse.
    """
    rgba = image_rgba.convert("RGBA")
    alpha = rgba.getchannel("A").point(lambda a: 255 if a > 127 else 0)
    if alpha.getextrema() == (255, 255):
        return None, None, _OPAQUE_NOTE
    box = alpha.getbbox()
    if box is None:
        return None, None, _EMPTY_NOTE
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
        return None, None, _EMPTY_NOTE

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
    return np.asarray(colours)[..., :3].astype(float), np.asarray(cut) > 0, None


def _directions(normals: np.ndarray) -> np.ndarray:
    """Which of the six axis directions (+x, +y, +z, -x, -y, -z) is closest to each normal."""
    return np.concatenate([normals, -normals], 1).argmax(1)


def _visible_colors(mesh, points, normals, image, smooth, mask, camera):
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
    return seen_at, image[row, column], near, patches[row, column], smooth[row, column]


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
    groups = [g for i, g in zip(ids, np.split(order, starts[1:])) if i and len(g) >= 10]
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


def _accents(rgb, lit, labels, palette, image, core, max_colors: int):
    """Add the hues that no base colour has, such as small red or yellow marks.

    rgb are smoothed image colours at the samples; core are the pixels of the image that are
    clearly part of the ship. An accent needs a spot of its hue there. If there is no
    room, the rarest base colours are dropped, but two of them stay.
    """
    lab = _lab(rgb)
    base = np.array([np.median(lab[labels == k, 1:], 0) for k in range(len(palette))])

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
    pixels = image[core]
    spot_size = max(_ACCENT_SPOT, core.sum() * _ACCENT_SPOT_SHARE)
    strong = _lab(pixels)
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
        where = np.zeros(core.shape, bool)
        where[core] = alike
        spots, _ = ndimage.label(where, np.ones((3, 3)))
        sizes = np.bincount(spots.ravel())
        sizes[0] = 0
        alike = sizes[spots[core]] >= spot_size
        if not alike.any():
            continue
        alike, colours = strong[alike], pixels[alike]
        chroma = np.hypot(alike[:, 1], alike[:, 2])
        colour = np.median(colours[chroma >= np.percentile(chroma, _STRONGEST)], axis=0)
        found.append((group, _saturated(colour)))
    if not found:
        return labels, palette, ()

    found = sorted(found, key=lambda f: -f[0].sum())[:max_colors - min(len(palette), 2)]
    keep = min(len(palette), max_colors - len(found))
    if keep < len(palette):
        values = _lab(lit) * _LAB_WEIGHT
        centres = np.array([np.median(values[labels == k], 0) for k in range(keep)])
        dropped = labels >= keep
        labels = labels.copy()
        labels[dropped] = ((values[dropped, None] - centres) ** 2).sum(-1).argmin(1)
        palette = palette[:keep]
    labels = labels.copy()
    for number, (group, _) in enumerate(found):
        labels[group] = len(palette) + number
    accents = tuple(range(len(palette), len(palette) + len(found)))
    return labels, palette + [colour for _, colour in found], accents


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
