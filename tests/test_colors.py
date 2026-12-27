import numpy as np
import pytest
import trimesh
from PIL import Image

from avogen.build import hull
from avogen.build.camera import find_camera
from avogen.build.colors import color_cells
from avogen.build.hull import (
    DEFAULT_COLOR, HullOptions, build_cells, build_ship, cells_to_ship, check_ship,
)

GREY, RED, CYAN, DARK = (150, 150, 150), (180, 30, 30), (60, 240, 255), (60, 60, 65)
GLOW_TYPES = set(range(150, 158))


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


def render(mesh, colors, yaw=40, pitch=25, perspective=0.2, size=(420, 320), shading=True):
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
    return HullOptions(**{"resolution": 128, "detail": 300, **values})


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


@pytest.mark.parametrize("yaw,pitch,perspective", [(40, 25, 0.2), (220, 15, 0.0), (300, 35, 0.3)])
def test_camera_is_found(yaw, pitch, perspective):
    mesh, colors = tower_ship()
    camera = find_camera(mesh, mask_of(render(mesh, colors, yaw, pitch, perspective)))
    assert (camera.yaw - yaw + 180) % 360 - 180 == pytest.approx(0, abs=5)
    assert camera.pitch == pytest.approx(pitch, abs=5)
    assert camera.score > 0.85


def test_two_colours_land_on_the_right_cells():
    mesh, colors = tower_ship()
    cells, result, found = surface_colors(mesh, render(mesh, colors))
    assert len(result.palette) == 2 and result.note is None
    assert all(c.startswith("ff") and len(c) == 8 for c in result.palette)
    # ship coordinates: length 30 for 5 mesh units, the hull ends 0.5 above its middle
    top = (0.5 - mesh.bounds.mean(0)[1]) * 6
    # without the back face of the tower, which the camera cannot see
    above = [reddish(color) for position, color in found
             if position[1] > top + 0.5 and position[2] > -12]
    below = [reddish(color) for position, color in found if position[1] < top - 0.5]
    assert np.mean(above) > 0.95 and np.mean(below) < 0.03
    ship = cells_to_ship(cells, result.colors, result.palette, options())
    assert check_ship(ship) == []


def test_shaded_single_colour_gives_one_colour():
    mesh, colors = tower_ship((90, 140, 90), (90, 140, 90))
    _, result, _ = surface_colors(mesh, render(mesh, colors))
    assert len(result.palette) == 1
    assert rgb(result.palette[0])[1] > rgb(result.palette[0])[0]


def test_unseen_side_takes_the_mirrored_colour_or_the_main_colour():
    mesh, colors = painted(
        (box((2, 1, 5)), GREY), (box((0.6, 0.6, 2), (1.3, 0, 0)), RED),
        (box((0.6, 0.6, 2), (-1.3, 0, 0)), RED))
    _, _, found = surface_colors(mesh, render(mesh, colors, yaw=60), symmetry="off")
    outermost = min(position[0] for position, _ in found)
    hidden = [reddish(color) for position, color in found if position[0] == outermost]
    assert len(hidden) > 5 and np.mean(hidden) > 0.9
    bottom = [reddish(color) for position, color in found
              if position[1] < -2 and abs(position[0]) < 4]
    assert bottom and not any(bottom)


def test_mask_that_does_not_fit_gives_one_colour_and_a_note():
    mesh, _ = tower_ship()
    pixels = np.zeros((300, 300, 4), np.uint8)
    for i in range(20, 280):
        pixels[i, i - 4:i + 4] = pixels[i, 296 - i:304 - i] = (*RED, 255)
    cells = build_cells(mesh, options())
    result = color_cells(mesh, cells, Image.fromarray(pixels, "RGBA"))
    assert result.camera.score < 0.6 and result.note
    assert len(result.palette) == 1 and reddish(rgb(result.palette[0]))
    assert set(np.unique(result.colors)) <= {-1, 0}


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


def test_dull_colours_do_not_glow():
    mesh, colors = tower_ship()
    result = build_ship(mesh, render(mesh, colors), options())
    assert not GLOW_TYPES & {b.type for b in result.ship.blocks}


def striped_sphere():
    sphere = trimesh.creation.icosphere(subdivisions=4)
    sphere.apply_scale((1, 0.7, 2))
    stripes = (np.floor(sphere.triangles_center[:, 2] * 4).astype(int)
               + np.floor(sphere.triangles_center[:, 1] * 4).astype(int)) % 2
    return sphere, np.where(stripes[:, None] == 1, RED, GREY)


def test_coloured_ship_stays_near_the_wanted_detail():
    mesh, colors = striped_sphere()
    result = build_ship(mesh, render(mesh, colors), options(detail=600))
    assert len(result.ship.blocks) == pytest.approx(600, rel=0.25)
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
    if case == "empty":
        assert result.notes
