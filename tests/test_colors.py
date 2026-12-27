import io
import time
import tracemalloc
from dataclasses import replace

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageFilter

from avogen.build import colors as coloring
from avogen.build import hull
from avogen.build.camera import Camera
from avogen.build.camera import find_camera
from avogen.build.colors import color_cells
from avogen.build.hull import (
    DEFAULT_COLOR, HullOptions, build_cells, build_ship, cells_to_ship, check_ship,
)

GREY, RED, CYAN, DARK = (150, 150, 150), (180, 30, 30), (60, 240, 255), (60, 60, 65)
BLUE = (30, 60, 190)
GLOW_TYPES = set(range(150, 158))
SIZE = (340, 260)


def box(extents, at=(0, 0, 0)):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(at)
    return mesh


def painted(*parts):
    """Mesh of (part, colour) pairs and the colour of every face."""
    mesh = trimesh.util.concatenate([part for part, _ in parts])
    colors = np.concatenate([np.tile(color, (len(part.faces), 1)) for part, color in parts])
    return mesh, colors


def tower_ship(hull_color=GREY, tower_color=RED):
    return painted((box((2, 1, 5)), hull_color), (box((1, 0.8, 1.4), (0, 0.9, -1.4)), tower_color))


def render(mesh, colors, yaw=40, pitch=25, perspective=0.2, size=SIZE, shading=True):
    """Z buffer rendering with the camera convention of avogen.build.camera."""
    y, p = np.radians(yaw), np.radians(pitch)
    towards = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])
    right = np.array([np.cos(y), 0, -np.sin(y)])
    up = np.cross(towards, right)
    centred = mesh.vertices - mesh.bounds.mean(0)
    view = centred @ np.stack([right, up, towards]).T
    radius = np.linalg.norm(centred, axis=1).max()
    flat = view[:, :2] / (1 - perspective * view[:, 2:] / radius)
    low, high = flat.min(0), flat.max(0)
    scale = 0.9 * min(np.array(size) / (high - low))
    pixels = (flat - (low + high) / 2) * scale * (1, -1) + np.array(size) / 2

    image = np.zeros((size[1], size[0], 4), np.uint8)
    depth = np.full((size[1], size[0]), -np.inf)
    light = np.array([0.4, 0.8, 0.45]) / np.linalg.norm([0.4, 0.8, 0.45])
    for face, normal, color in zip(mesh.faces, mesh.face_normals, colors):
        a, b, c = pixels[face]
        area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(area) < 1e-9:
            continue
        x0, y0 = np.maximum(np.floor(pixels[face].min(0)), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(pixels[face].max(0)) + 1, size).astype(int)
        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        w1 = ((gx - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (gy - a[1])) / area
        w2 = ((b[0] - a[0]) * (gy - a[1]) - (gx - a[0]) * (b[1] - a[1])) / area
        z = view[face, 2]
        z = z[0] + w1 * (z[1] - z[0]) + w2 * (z[2] - z[0])
        hit = (w1 >= 0) & (w2 >= 0) & (w1 + w2 <= 1) & (z > depth[y0:y1, x0:x1])
        depth[y0:y1, x0:x1][hit] = z[hit]
        factor = 0.45 + 0.55 * max(0.0, float(normal @ light)) if shading else 1.0
        image[y0:y1, x0:x1][hit] = (*(np.array(color) * factor).astype(np.uint8), 255)
    return Image.fromarray(image, "RGBA")


def mask_of(image):
    return np.asarray(image)[..., 3] > 127


def options(**values):
    return HullOptions(**{"resolution": 96, "detail": 250, "style": "cells", **values})


def rgb(color):
    return np.array([int(color[i:i + 2], 16) for i in (2, 4, 6)])


def surface_colors(mesh, image, **values):
    """Cells, colour result and (position, rgb) of every cell that got a colour."""
    cells = build_cells(mesh, options(**values))
    result = color_cells(mesh, cells, image)
    middle = [(c[:-1] + c[1:]) / 2 for c in cells.cuts]
    found = []
    for index in zip(*np.nonzero(result.colors >= 0)):
        position = np.array([middle[a][i] for a, i in enumerate(index)])
        found.append((position, rgb(result.palette[result.colors[index]])))
    return cells, result, found


def reddish(color):
    return color[0] > 2 * color[1]


def bluish(color):
    return color[2] > 2 * color[0]


@pytest.fixture(scope="module")
def tower():
    """Grey hull with a red tower, its image and what the image says."""
    mesh, colors = tower_ship()
    image = render(mesh, colors)
    return mesh, image, coloring.analyse_image(mesh, image)


def said(result, text):
    return any(text in note for note in result.notes)


@pytest.mark.parametrize("yaw,pitch,perspective", [(40, 25, 0.2), (220, 15, 0.0), (300, 35, 0.3)])
def test_camera_is_found(yaw, pitch, perspective):
    mesh, colors = tower_ship()
    camera = find_camera(mesh, mask_of(render(mesh, colors, yaw, pitch, perspective)))
    assert (camera.yaw - yaw + 180) % 360 - 180 == pytest.approx(0, abs=5)
    assert camera.pitch == pytest.approx(pitch, abs=5)
    assert camera.score > 0.85


def test_two_colours_land_on_the_right_cells(tower):
    mesh, _, image = tower
    cells = build_cells(mesh, options())
    result = coloring.assign_colors(image, cells)
    assert len(result.palette) == 2 and result.note is None and not result.notes
    assert all(c.startswith("ff") and len(c) == 8 for c in result.palette)
    # ship coordinates: length 30 for 5 mesh units, the hull ends 0.5 above its middle
    top = (0.5 - mesh.bounds.mean(0)[1]) * 6
    middle = [(c[:-1] + c[1:]) / 2 for c in cells.cuts]
    above, below = [], []
    for index in zip(*np.nonzero(result.colors >= 0)):
        position = [middle[a][i] for a, i in enumerate(index)]
        red = reddish(rgb(result.palette[result.colors[index]]))
        # without the back face of the tower, which the camera cannot see
        if position[1] > top + 0.5 and position[2] > -12:
            above.append(red)
        elif position[1] < top - 0.5:
            below.append(red)
    assert np.mean(above) > 0.95 and np.mean(below) < 0.03
    ship = cells_to_ship(cells, result.colors, result.palette, options())
    assert check_ship(ship) == []


def test_darker_paint_of_the_same_hue_stays_under_shading():
    # seen from the dim side, the light hull there looks like the dark panel on top
    mesh, colors = painted(
        (box((3, 1, 6)), (210, 210, 210)), (box((1.2, 0.1, 2.4), (0, 0.55, 0)), (110, 110, 110)))
    image = coloring.analyse_image(mesh, render(mesh, colors, yaw=220, pitch=35))
    values = sorted(max(colour) for colour in image.palette)
    assert len(values) == 2 and values[1] - values[0] > 60


def test_left_and_right_keep_their_own_colours():
    mesh, colors = painted(
        (box((3, 1, 5)), GREY), (box((0.8, 0.4, 2), (0.9, 0.7, 0)), RED),
        (box((0.8, 0.4, 2), (-0.9, 0.7, 0)), BLUE),
        # a tower at the stern, so that front and back differ
        (box((0.8, 1.2, 0.8), (0, 1.1, -2)), GREY))
    _, _, found = surface_colors(
        mesh, render(mesh, colors, yaw=20, pitch=55), symmetry="off")
    # only the tops of the pods, which the camera sees on both sides
    # the pods end 0.4 above the hull, which ends 0.5 above the middle of the mesh
    top = (0.9 - mesh.bounds.mean(0)[1]) * 6
    tops = [(position[0], color) for position, color in found if abs(position[1] - top) < 0.8]
    red = [x for x, color in tops if reddish(color)]
    blue = [x for x, color in tops if bluish(color)]
    assert len(red) > 4 and len(blue) > 4
    assert min(red) > 0 and max(blue) < 0


def test_shaded_single_colour_gives_one_colour():
    mesh, colors = tower_ship((90, 140, 90), (90, 140, 90))
    _, result, _ = surface_colors(mesh, render(mesh, colors))
    assert len(result.palette) == 1
    assert rgb(result.palette[0])[1] > rgb(result.palette[0])[0]


def side_pods():
    return painted(
        (box((2, 1, 5)), GREY), (box((0.6, 0.6, 2), (1.3, 0, 0)), RED),
        (box((0.6, 0.6, 2), (-1.3, 0, 0)), RED))


@pytest.mark.parametrize("symmetry,mirrored", [("auto", True), ("off", False)])
def test_unseen_side_is_mirrored_only_on_a_symmetric_ship(monkeypatch, symmetry, mirrored):
    # the camera is given, as front and back of this body look the same
    monkeypatch.setattr(coloring, "find_camera", lambda *_: Camera(60.0, 25.0, 0.2, 0.98))
    mesh, colors = side_pods()
    cells, _, found = surface_colors(mesh, render(mesh, colors, yaw=60), symmetry=symmetry)
    assert cells.symmetric == mirrored
    outermost = min(position[0] for position, _ in found)
    # away from the top and the front of the pod, which the camera sees
    hidden = [reddish(color) for position, color in found
              if position[0] == outermost and position[1] < 0.5 and abs(position[2]) < 4]
    assert len(hidden) > 5
    assert np.mean(hidden) > 0.9 if mirrored else not any(hidden)
    bottom = [reddish(color) for position, color in found
              if position[1] < -2 and abs(position[0]) < 4]
    assert bottom and not any(bottom)


def test_asymmetric_ship_keeps_unseen_cells_in_the_main_colour():
    # one pod only: a mirror plane through the middle of the bounds means nothing here
    mesh, colors = painted(
        (box((2, 1, 5)), GREY), (box((0.6, 0.6, 2), (1.3, 0, 0)), RED),
        (box((1.4, 0.3, 3.5), (-1.6, -0.35, -0.7)), GREY))
    cells, _, found = surface_colors(mesh, render(mesh, colors, yaw=60))
    assert not cells.symmetric
    red = [position[0] for position, color in found if reddish(color)]
    assert red and min(red) > 0


KNOWN_VIEW = Camera(40.0, 25.0, 0.2, 0.98)
# from here the dim side of the hull looks almost like the darker panel on top
PANEL_VIEW = Camera(220.0, 35.0, 0.2, 0.98)
LIGHT_HULL, DARK_PANEL = (210, 210, 210), (112, 112, 112)


def panel_hull(panel):
    parts = [(box((3, 1, 6)), LIGHT_HULL)]
    if panel:
        parts.append((box((1.8, 0.06, 3.2), (0, 0.53, 0.3)), DARK_PANEL))
    return painted(*parts)


def degraded(image, variant):
    """The image as soft, noisy or unevenly lit concept art."""
    pixels = np.array(image)
    colour = pixels[..., :3].astype(float)
    if variant == "blurred":
        white = Image.new("RGB", image.size, (255, 255, 255))
        white.paste(image, mask=image)
        colour = np.array(white.filter(ImageFilter.GaussianBlur(2)), float)
    elif variant == "noisy":
        colour += np.random.default_rng(1).normal(0, 6, colour.shape)
        stream = io.BytesIO()
        Image.fromarray(colour.clip(0, 255).astype(np.uint8)).save(stream, "JPEG", quality=75)
        colour = np.array(Image.open(stream), float)
    else:
        colour *= np.linspace(0.8, 1.2, image.width)[None, :, None]
    pixels[..., :3] = colour.clip(0, 255)
    return Image.fromarray(pixels, "RGBA")


@pytest.mark.parametrize("variant", ["blurred", "noisy", "gradient"])
@pytest.mark.parametrize("panel", [True, False])
def test_second_paint_survives_soft_noisy_and_uneven_art(monkeypatch, variant, panel):
    monkeypatch.setattr(coloring, "find_camera", lambda *_: PANEL_VIEW)
    mesh, colors = panel_hull(panel)
    picture = render(mesh, colors, PANEL_VIEW.yaw, PANEL_VIEW.pitch)
    found = coloring.analyse_image(mesh, degraded(picture, variant))
    if not panel:
        assert len(found.palette) == 1
        return
    assert len(found.palette) == 2
    assert max(found.palette[0]) - max(found.palette[1]) > 50
    # away from the edges of the panel, where a pixel belongs to one paint only
    x, y, z = found.points.T
    top = y > mesh.bounds[1, 1] - 0.01
    on_panel = top & (abs(x) < 0.75) & (abs(z - 0.3) < 1.45)
    on_hull = (abs(y) < 0.45) | ((y > 0.49) & ((abs(x) > 1.05) | (abs(z - 0.3) > 1.75)))
    assert np.mean(found.labels[on_panel] == 1) > 0.9
    assert np.mean(found.labels[on_hull] == 1) < 0.1


def test_mask_that_does_not_fit_gives_one_colour_and_a_note(tower):
    mesh = tower[0]
    pixels = np.zeros((300, 300, 4), np.uint8)
    for i in range(20, 280):
        pixels[i, i - 4:i + 4] = pixels[i, 296 - i:304 - i] = (*RED, 255)
    image = coloring.analyse_image(mesh, Image.fromarray(pixels, "RGBA"))
    assert image.camera.score < 0.6 and said(image, "nicht bestimmen")
    assert len(image.palette) == 1 and reddish(image.palette[0])


def test_middling_fit_gives_a_note(tower, monkeypatch):
    mesh, picture, image = tower
    monkeypatch.setattr(
        coloring, "find_camera", lambda *_: replace(image.camera, score=0.68))
    found = coloring.analyse_image(mesh, picture)
    assert said(found, "unsicher") and len(found.palette) == 2


def test_box_like_body_is_reported_as_ambiguous():
    mesh, colors = painted((box((2, 1, 4)), GREY))
    image = coloring.analyse_image(mesh, render(mesh, colors))
    assert image.camera.rivals and said(image, "mehrdeutig")


def test_ship_cut_off_at_the_border_gives_a_note(tower):
    mesh, picture, _ = tower
    cut = picture.crop((0, 0, int(picture.width * 0.72), picture.height))
    image = coloring.analyse_image(mesh, cut)
    assert said(image, "abgeschnitten")
    assert (image.camera.yaw - 40 + 180) % 360 - 180 == pytest.approx(0, abs=8)
    assert image.camera.pitch == pytest.approx(25, abs=8)


def test_opaque_image_gives_no_background_colour(tower):
    mesh, picture, _ = tower
    opaque = Image.new("RGB", picture.size, (255, 255, 255))
    opaque.paste(picture, mask=picture)
    image = coloring.analyse_image(mesh, opaque)
    assert said(image, "Hintergrund")
    assert image.palette == [(184, 168, 156)]


def test_small_ship_in_a_large_image(tower, monkeypatch):
    mesh, picture, small = tower
    large = Image.new("RGBA", (4000, 3000))
    large.paste(picture, (2900, 2100))
    # specks far from the ship must not move its outline
    large.paste(Image.new("RGBA", (3, 3), (255, 0, 0, 255)), (50, 60))
    start = time.perf_counter()
    coloring.analyse_image(mesh, picture)
    normal = time.perf_counter() - start
    start = time.perf_counter()
    found = coloring.analyse_image(mesh, large)
    assert time.perf_counter() - start < 2 * normal + 2
    assert found.palette == small.palette and found.notes == small.notes

    # without the camera search, which tracing would slow down too much
    monkeypatch.setattr(coloring, "find_camera", lambda *_: small.camera)
    tracemalloc.start()
    try:
        coloring.analyse_image(mesh, large)
        assert tracemalloc.get_traced_memory()[1] < 300e6
    finally:
        tracemalloc.stop()


def test_very_small_outline_counts_as_empty(tower):
    image = Image.new("RGBA", (400, 300))
    image.paste(Image.new("RGBA", (9, 7), (200, 0, 0, 255)), (100, 100))
    found = coloring.analyse_image(tower[0], image)
    assert said(found, "kein Schiff") and found.palette == [(184, 168, 156)]


@pytest.mark.parametrize("halo,most", [(False, 1), (True, 3)])
def test_gradient_and_halo_on_one_paint(monkeypatch, halo, most):
    monkeypatch.setattr(coloring, "find_camera", lambda *_: KNOWN_VIEW)
    mesh, colors = tower_ship(GREY, GREY)
    pixels = np.array(render(mesh, colors)).astype(float)
    y, x = np.mgrid[:pixels.shape[0], :pixels.shape[1]]
    pixels[..., :3] *= (0.5 + x / pixels.shape[1])[..., None]
    if halo:
        glow = np.exp(-((x - 170) ** 2 + (y - 130) ** 2) / 900)[..., None]
        pixels[..., :3] += glow * np.array([60, 200, 255])
    image = Image.fromarray(pixels.clip(0, 255).astype(np.uint8), "RGBA")
    assert 1 <= len(coloring.analyse_image(mesh, image).palette) <= most


def test_colour_on_a_negligible_area_is_dropped(tower):
    mesh, _, image = tower
    cells = build_cells(mesh, options())
    # a third colour on one small spot
    spot = np.linalg.norm(image.points - image.points[5000], axis=1) < 0.2
    odd = replace(
        image, palette=[*image.palette, (255, 255, 255)],
        labels=np.where(spot, len(image.palette), image.labels))
    colors = coloring.assign_colors(odd, cells)
    assert len(colors.palette) == 2


def test_same_image_gives_the_same_ship(tower):
    mesh, picture, _ = tower
    first, second = (build_ship(mesh, picture, options()) for _ in range(2))
    assert first.ship == second.ship and first.camera == second.camera


def test_never_more_than_five_colours():
    hues = [(200, 30, 30), (30, 200, 30), (30, 30, 200), (200, 200, 30), (200, 30, 200),
            (30, 200, 200), (240, 240, 240), (20, 20, 20), (200, 120, 30)]
    mesh, colors = painted(*[
        (box((2, 1, 0.6), (0, 0.02 * i, 0.6 * i)), hue) for i, hue in enumerate(hues)])
    _, result, _ = surface_colors(mesh, render(mesh, colors, yaw=60, pitch=40))
    assert 2 <= len(result.palette) <= 5


def test_bright_saturated_colour_glows():
    mesh, colors = painted(
        (box((2, 1, 5)), DARK), (box((0.3, 0.3, 3), (1.1, 0, 0)), CYAN),
        (box((0.3, 0.3, 3), (-1.1, 0, 0)), CYAN))
    image = render(mesh, colors, yaw=60, shading=False)
    result = build_ship(mesh, image, options())
    glowing = [b for b in result.ship.blocks if b.type in GLOW_TYPES]
    assert glowing and all(rgb(b.color)[2] > 200 for b in glowing)
    assert len(glowing) < len(result.ship.blocks)
    assert check_ship(result.ship) == []
    plain = build_ship(mesh, image, options(glow=False))
    assert not GLOW_TYPES & {b.type for b in plain.ship.blocks}


def test_dull_colours_do_not_glow(tower):
    result = build_ship(tower[0], tower[1], options())
    assert not GLOW_TYPES & {b.type for b in result.ship.blocks}


def striped_sphere():
    sphere = trimesh.creation.icosphere(subdivisions=4)
    sphere.apply_scale((1, 0.7, 2))
    stripes = (np.floor(sphere.triangles_center[:, 2] * 4).astype(int)
               + np.floor(sphere.triangles_center[:, 1] * 4).astype(int)) % 2
    return sphere, np.where(stripes[:, None] == 1, RED, GREY)


def test_coloured_ship_stays_near_the_wanted_detail():
    mesh, colors = striped_sphere()
    result = build_ship(mesh, render(mesh, colors), options(detail=500, resolution=128))
    assert len(result.ship.blocks) == pytest.approx(500, rel=0.25)
    assert len({b.color for b in result.ship.blocks}) == 2
    assert result.symmetric and result.iou > 0.9 and result.camera.score > 0.9
    assert check_ship(result.ship) == []


def test_coloured_ship_stays_within_the_block_limit(monkeypatch):
    monkeypatch.setattr(hull, "MAX_BLOCKS", 400)
    mesh, colors = striped_sphere()
    result = build_ship(mesh, render(mesh, colors), options(detail=400))
    assert 200 < len(result.ship.blocks) <= 400


def test_without_an_image_the_ship_has_the_default_colour():
    mesh, _ = tower_ship()
    result = build_ship(mesh, None, options())
    assert {b.color for b in result.ship.blocks} == {DEFAULT_COLOR}
    assert result.camera is None and result.notes == []


@pytest.mark.parametrize("case", ["black", "tiny", "cut off", "empty", "opaque"])
def test_difficult_images_do_not_crash(case):
    mesh, colors = tower_ship((0, 0, 0), (0, 0, 0)) if case == "black" else tower_ship()
    image = render(mesh, colors, size=(64, 48) if case == "tiny" else (420, 320))
    if case == "cut off":
        image = image.crop((100, 60, 300, 220))
    elif case == "empty":
        image = Image.new("RGBA", (80, 80))
    elif case == "opaque":
        image = image.convert("RGB")
    result = build_ship(mesh, image, options())
    assert result.ship.blocks and check_ship(result.ship) == []
    if case == "black":
        assert all(rgb(b.color).max() < 40 for b in result.ship.blocks)
    if case in ("empty", "opaque", "cut off"):
        assert result.notes


def test_a_patch_of_the_image_gets_one_colour():
    # patch 1: mostly the second colour by wrong light, patch 2: that colour alone with other
    # pixels, patch 3: wrong as a whole, but with the pixels of patch 1 on the same face,
    # (all pixels of a patch are the same except in patch 5)
    # patch 4: the same pixels on another face, patch 5: no clear majority
    sizes = [1000, 100, 40, 40, 40]
    patch = np.repeat([1, 2, 3, 4, 5], sizes)
    labels = np.repeat([0, 1, 1, 1, 1, 0, 1], [700, 300, 100, 40, 40, 20, 20])
    raw = np.repeat([120.0, 60.0, 121.0, 120.0, 90.0], sizes)
    raw[-40::2] = 105  # patch 5 is no single pixel colour
    directions = np.repeat([1, 1, 1, 3, 2], sizes)
    lit = np.where(labels == 0, 150.0, 60.0)
    joined, palette = coloring._join_patches(
        np.tile(raw, (3, 1)).T, np.tile(lit, (3, 1)).T, patch, labels, directions)
    assert len(palette) == 2
    main = joined[0]
    assert set(joined[(patch == 1) | (patch == 3)]) == {main}
    assert set(joined[(patch == 2) | (patch == 4)]) == {1 - main}
    assert len(set(joined[patch == 5])) == 2
