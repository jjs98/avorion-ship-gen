"""Accent colours of the palette and the thin colour fields on the plates."""

from dataclasses import replace

import numpy as np
import pytest
import trimesh
from PIL import Image

from avogen.build import colors as coloring
from avogen.build.camera import Camera
from avogen.build.hull import MAX_BLOCKS, HullOptions, build_ship, check_ship

GREY, RED, DARK = (170, 170, 170), (190, 30, 30), (60, 60, 60)
LENGTH = 30.0


def box(extents, at=(0, 0, 0)):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(at)
    return mesh


def surface(mesh, paint, seen=None):
    """ImageColors as if the camera saw the points where seen(points, normals) is true;
    paint gives the palette index."""
    points, faces = trimesh.sample.sample_surface(mesh, 40_000, seed=0)
    points, normals = np.asarray(points), np.asarray(mesh.face_normals)[faces]
    if seen is not None:
        keep = seen(points, normals)
        points, normals = points[keep], normals[keep]
    return coloring.ImageColors(
        points, normals, paint(points, normals), [GREY, DARK], Camera(0, 0, 0, 1.0), (), ())


def build(mesh, image, **options):
    options = HullOptions(**{"resolution": 128, "symmetry": "off", **options})
    result = build_ship(mesh, Image.new("RGBA", (8, 8)), options, image)
    assert check_ship(result.ship) == []
    assert min(min(b.size) for b in result.ship.blocks) >= 0.0045 * options.length
    return result


def fields(ship):
    return [b for b in ship.blocks if min(b.size) < 0.0055 * LENGTH]


def spots(points, *centres, size=0.3):
    """1 on small squares around the centres."""
    result = np.zeros(len(points), bool)
    for centre in centres:
        result |= (np.abs(points - centre) < size).all(1)
    return result.astype(int)


def test_a_small_patch_becomes_one_thin_block_on_the_face():
    mesh = box((4, 1, 10))
    image = surface(mesh, lambda p, n: spots(p, (1, 0.5, 2), size=0.4))
    ship = build(mesh, image).ship
    [field] = fields(ship)
    assert field.color == "ff3c3c3c"
    top = max(b.upper[1] for b in ship.blocks if b is not field)
    assert field.lower[1] == pytest.approx(top) and field.size[1] == pytest.approx(0.153, rel=0.01)
    # within the face, not over its edges
    assert -6 < field.lower[0] < 3 < field.upper[0] < 6
    assert len({b.color for b in ship.blocks}) == 2 and len(ship.blocks) <= 3


def test_fields_around_an_inner_corner_do_not_overlap():
    mesh = trimesh.util.concatenate([box((4, 1, 8)), box((4, 2, 2), (0, 1.5, -3))])
    # paint on the deck and on the wall, both reaching into the corner
    image = surface(mesh, lambda p, n: (
        (np.abs(p[:, 0]) < 0.5) & (p[:, 1] < 1.3) & (p[:, 2] < -1.2) & (p[:, 2] > -2.1)).astype(int))
    ship = build(mesh, image).ship  # check_ship inside: no overlap, one tree
    found = fields(ship)
    assert any(b.size[1] < 0.2 for b in found) and any(b.size[2] < 0.2 for b in found)


def test_fields_of_a_symmetric_ship_are_mirrored_exactly():
    mesh = box((4, 1, 10))
    image = surface(mesh, lambda p, n: spots(
        np.abs(p) * (1, 0, 0) + p * (0, 1, 1), (1.2, 0.5, 2), (0, 0.5, -2), (2, 0, 0)))
    ship = build(mesh, image, symmetry="on").ship

    def corners(sign):
        return sorted(
            (*sorted((sign * b.lower[0], sign * b.upper[0])), *b.lower[1:], *b.upper[1:], b.color)
            for b in ship.blocks)

    assert corners(1) == corners(-1)
    assert len(fields(ship)) >= 5  # two on top, one across the middle, two on the sides


def test_the_unseen_side_takes_the_colours_of_the_mirrored_place():
    # not symmetric, but with a known mirror plane
    mesh = trimesh.util.concatenate([box((4, 1, 10)), box((1, 1, 2), (2.5, 0, 3))])
    image = surface(
        mesh, lambda p, n: spots(p, (-2, 0, -2), (2, 0, -2), size=0.4),
        seen=lambda p, n: n[:, 0] > -0.5)
    plain = [b for b in fields(build(mesh, image).ship) if b.size[0] < 0.2]
    found = [b for b in fields(build(mesh, image, mirror=0.0).ship) if b.size[0] < 0.2]
    assert len(plain) == 1 and len(found) == 2
    assert min(b.lower[0] for b in found) < 0 < max(b.upper[0] for b in found)


def test_the_cells_style_mirrors_the_unseen_side_too():
    mesh = trimesh.util.concatenate([box((4, 1, 10)), box((1, 1, 2), (2.5, 0, 3))])
    image = surface(
        mesh, lambda p, n: (p[:, 2] < -1).astype(int), seen=lambda p, n: n[:, 0] > -0.5)

    def left(**options):
        ship = build_ship(mesh, Image.new("RGBA", (8, 8)), HullOptions(
            style="cells", resolution=96, symmetry="off", **options), image).ship
        low = min(b.lower[0] for b in ship.blocks)
        return {b.color for b in ship.blocks if b.lower[0] == low and b.upper[2] < -3}

    assert "ff3c3c3c" in left(mirror=0.0)


def test_many_fields_stay_within_the_limit():
    mesh = box((6, 1, 12))
    image = surface(mesh, lambda p, n: (
        (np.floor(np.abs(p[:, 0]) * 2.5) % 2 == 0) & (np.floor(p[:, 2] * 2.5) % 2 == 0)).astype(int))
    few = build(mesh, image, detail=300, symmetry="on").ship
    assert 5 < len(fields(few)) <= 24
    many = build(mesh, image, detail=2000).ship
    assert len(many.blocks) <= MAX_BLOCKS


def view(monkeypatch, red_size):
    """A grey hull with a square of red paint on top, seen from above."""
    mesh = box((2, 1, 5))
    camera = Camera(30.0, 45.0, 0.0, 0.98)
    monkeypatch.setattr(coloring, "find_camera", lambda *_: camera)
    from test_colors import render

    parts = [mesh]
    colours = [np.tile(GREY, (len(mesh.faces), 1))]
    if red_size:
        mark = box((red_size, 0.001, red_size), (0, 0.5005, 1))
        parts.append(mark)
        colours.append(np.tile(RED, (len(mark.faces), 1)))
    joined = trimesh.util.concatenate(parts)
    picture = render(joined, np.concatenate(colours), camera.yaw, camera.pitch, 0.0,
                     size=(900, 700))
    return coloring.analyse_image(joined, picture)


def test_a_tiny_red_mark_is_an_accent_colour(monkeypatch):
    image = view(monkeypatch, 0.2)
    share = np.mean(image.labels > 0)
    assert 0.001 < share < 0.006
    assert image.accents == (1,) and len(image.palette) == 2
    red, green, blue = image.palette[1]
    assert red > 100 and red > 3 * max(green, blue)


def test_a_grey_ship_gets_no_accent(monkeypatch):
    image = view(monkeypatch, 0)
    assert image.accents == () and len(image.palette) == 1
