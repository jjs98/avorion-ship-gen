"""A symmetric ship with parts on one side only: they are not mirrored."""

from functools import cache

import numpy as np
import pytest
import trimesh
from PIL import Image
from scipy.spatial import ConvexHull

from avogen.app.server import _result_json
from avogen.blockshapes import block_vertices
from avogen.build import colors as coloring
from avogen.build import occupancy, plates
from avogen.build.camera import Camera
from avogen.build.hull import MAX_BLOCKS, HullOptions, build_ship, check_ship

LENGTH = 30.0
# the body is 2 x 1 x 6, so one mesh unit is 5 ship units and its side lies at x = 5
BODY = ((2, 1, 6), (0, 0, 0))
SIDE = ((0.8, 0.7, 1.4), (1.3, 0, 1))  # on the right, sticking out to x = 8.5


def mirrored(part):
    size, (x, y, z) = part
    return size, (-x, y, z)


PARTS = {
    "right": [SIDE],
    "left": [mirrored(SIDE)],
    "top": [((0.8, 0.6, 1.4), (0.5, 0.7, 1))],
    "bottom": [((0.8, 0.6, 1.4), (-0.5, -0.7, -1))],
    "two": [SIDE, ((0.8, 0.7, 1.2), (-1.3, 0, -1.5))],
    # reaches across the middle
    "near_middle": [((0.9, 0.6, 1.4), (0.35, 0.7, 1))],
}


def mesh_of(boxes):
    meshes = []
    for size, at in boxes:
        meshes.append(trimesh.creation.box(extents=size))
        meshes[-1].apply_translation(at)
    return trimesh.util.concatenate(meshes)


def noisy(mesh):
    mesh = mesh.subdivide_to_size(0.15)
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces)  # merged vertices stay together
    mesh.merge_vertices()
    mesh.vertices += np.random.default_rng(1).normal(0, 0.008, mesh.vertices.shape)
    return mesh


def options(**changes):
    return HullOptions(**{"resolution": 128, "detail": 300, "mirror": 0.0, **changes})


@cache
def build(name, style="plates", symmetry="auto"):
    result = build_ship(
        mesh_of([BODY, *PARTS[name]]), None, options(style=style, symmetry=symmetry))
    assert check_ship(result.ship) == []
    return result


def occupied(ship, points):
    inside = np.zeros(len(points), bool)
    for block in ship.blocks:
        planes = ConvexHull(np.array(block_vertices(block))).equations
        inside |= (points @ planes[:, :3].T + planes[:, 3]).max(1) <= 1e-6
    return inside


def samples(x_low, x_high):
    axes = (np.arange(x_low, x_high, 0.31) + 0.017, np.arange(-7, 7, 0.33) + 0.013,
            np.arange(-15, 15, 0.47) + 0.011)
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def in_boxes(points, boxes, margin):
    """Whether points (ship units) lie in one of the mesh boxes, grown by margin."""
    found = np.zeros(len(points), bool)
    for size, at in boxes:
        found |= (np.abs(points - np.multiply(at, 5)) <= np.multiply(size, 2.5) + margin).all(1)
    return found


def centred(boxes):
    """The boxes as the ship lies: its middle in y and z is that of the bounds."""
    corners = np.array([np.add(at, np.multiply(size, side))
                        for size, at in [BODY, *boxes] for side in (-0.5, 0.5)])
    middle = (corners.min(0) + corners.max(0)) / 2 * (0, 1, 1)
    return [(size, tuple(np.subtract(at, middle))) for size, at in [BODY, *boxes]]


def assert_parts_only_on_their_side(ship, boxes, margin=0.6):
    points = samples(-9, 9)
    here = occupied(ship, points)
    there = occupied(ship, points * (-1, 1, 1))
    hull, *boxes = centred(boxes)
    body = in_boxes(points, [hull], 0)
    mirror = [mirrored(b) for b in boxes]
    # the hull without the parts is the same on both sides
    either = in_boxes(points, boxes, margin) | in_boxes(points, mirror, margin)
    assert not (here != there)[~either].any()
    # every part is there, its opposite is neither a stub nor a dent
    outer = in_boxes(points, boxes, -margin) & ~in_boxes(points, [hull], margin)
    opposite = in_boxes(points, mirror, -margin) & ~in_boxes(points, [hull], margin)
    opposite &= ~in_boxes(points, boxes, margin)
    assert outer.any() and here[outer].mean() > 0.9
    if opposite.any():
        assert here[opposite].mean() < 0.02
    assert here[body & in_boxes(points, [hull], -margin)].all()
    stubs = here & ~in_boxes(points, [hull, *boxes], margin)
    assert stubs.sum() < 0.002 * here.sum()


@pytest.mark.parametrize("style", ["plates", "cells"])
@pytest.mark.parametrize("name", list(PARTS))
def test_a_part_stays_on_its_side(name, style):
    result = build(name, style)
    assert result.symmetric and result.parts == len(PARTS[name])
    assert result.iou > 0.85
    assert_parts_only_on_their_side(result.ship, PARTS[name])


@pytest.mark.parametrize("layers", ["vertical", "sideways", "lengthwise"])
def test_every_plate_axis(layers):
    result = build_ship(mesh_of([BODY, *PARTS["two"]]), None, options(layers=layers))
    assert check_ship(result.ship) == []
    assert_parts_only_on_their_side(result.ship, PARTS["two"])


def test_noise_is_still_mirrored_away():
    result = build_ship(noisy(mesh_of([BODY])), None, options(resolution=192))
    assert result.symmetric and result.parts == 0
    result = build_ship(noisy(mesh_of([BODY, SIDE])), None, options(resolution=192))
    assert result.symmetric and result.parts == 1
    assert check_ship(result.ship) == []
    assert_parts_only_on_their_side(result.ship, [SIDE], margin=0.8)


def test_a_small_bump_is_mirrored_away():
    bump = ((0.12, 0.12, 0.12), (1.05, 0, 0))
    raster = occupancy.rasterise(
        np.asarray(mesh_of([BODY, bump]).triangles), 128, "auto", 0.8, 0.0)
    assert raster.parts == 0


def test_on_mirrors_everything_and_off_nothing():
    on, off = build("right", symmetry="on"), build("right", symmetry="off")
    assert on.parts == off.parts == 0
    points = samples(-9, 9)
    assert (occupied(on.ship, points) == occupied(on.ship, points * (-1, 1, 1))).all()
    assert not off.symmetric


@pytest.mark.parametrize("style", ["plates", "cells"])
def test_a_part_keeps_its_own_colour(style):
    mesh = mesh_of([BODY, SIDE])
    points, faces = trimesh.sample.sample_surface(mesh, 60_000, seed=0)
    points = np.asarray(points)
    labels = (points[:, 0] > 1.02).astype(int)
    analysis = coloring.ImageColors(
        points, mesh.face_normals[faces], labels, [(200, 200, 200), (200, 0, 0)],
        Camera(0.0, 0.0, 0.0, 1.0), (), ())
    ship = build_ship(
        mesh, Image.new("RGBA", (8, 8)), options(style=style), analysis).ship
    assert check_ship(ship) == []
    red = [b for b in ship.blocks if b.color == "ffc80000"]
    assert red and min(b.lower[0] for b in red) > 4.5


def test_the_same_mesh_gives_the_same_ship():
    again = build_ship(mesh_of([BODY, *PARTS["two"]]), None, options())
    assert again.ship == build("two").ship


def test_the_api_tells_the_number_of_parts():
    assert _result_json(build("two"))["one_sided"] == 2
    assert _result_json(build("two", symmetry="off"))["one_sided"] == 0


# opposite each other, of different shape: they overlap in the mirror image
PODS = [((0.8, 0.8, 1.6), (1.4, 0, 0)), ((0.4, 0.4, 2.6), (-1.4, 0, 0))]
# a pod on a thin strut
STRUT = [((0.8, 0.12, 0.12), (1.4, 0, 0)), ((0.6, 0.6, 1.2), (2.0, 0, 0))]


@pytest.mark.parametrize("style", ["plates", "cells"])
def test_opposite_parts_of_different_shape(style):
    # the thin pod shows on its side as two ends, before and behind what both sides share
    result = build_ship(mesh_of([BODY, *PODS]), None, options(style=style))
    assert check_ship(result.ship) == []
    assert result.symmetric and result.parts == 3
    assert_parts_only_on_their_side(result.ship, PODS)


@pytest.mark.parametrize("style", ["plates", "cells"])
def test_a_pod_on_a_thin_strut(style):
    # the strut is too thin for blocks: a bar of boxes may hold the pod elsewhere
    result = build_ship(mesh_of([BODY, *STRUT]), None, options(style=style))
    assert check_ship(result.ship) == []
    assert result.symmetric and result.parts == 1
    points = samples(-12, 12)
    here = occupied(result.ship, points)
    pod = in_boxes(points, [STRUT[1]], -0.6)
    assert here[pod].mean() > 0.9
    assert not here[points[:, 0] < -5.6].any()
    between = (points[:, 0] > 5.6) & ~in_boxes(points, [STRUT[1]], 0.6)
    assert here[between].sum() < 0.15 * here[pod].sum()  # the strut or the bar


@pytest.mark.parametrize("style", ["plates", "cells"])
def test_a_part_that_is_not_built_is_not_counted(style):
    # too far off and too small: the plates drop it (the cells join it with a bar)
    far = ((0.4, 0.4, 0.6), (2.7, 0, 0))
    result = build_ship(mesh_of([BODY, far]), None, options(style=style))
    built = max(b.upper[0] for b in result.ship.blocks) > 5.5
    assert result.parts == built
    assert built == (style == "cells")


@pytest.mark.parametrize("style", ["plates", "cells"])
def test_a_notch_on_one_side_stays_on_its_side(style):
    # the body without x > 0.4, -0.6 < z < 0.6
    mesh = mesh_of([
        ((1.4, 1, 6), (-0.3, 0, 0)), ((0.6, 1, 2.4), (0.7, 0, -1.8)),
        ((0.6, 1, 2.4), (0.7, 0, 1.8))])
    result = build_ship(mesh, None, options(style=style))
    assert check_ship(result.ship) == []
    assert result.symmetric and result.parts == 1
    axes = np.meshgrid(np.arange(2.6, 4.6, 0.3), np.arange(-2, 2, 0.31),
                       np.arange(-2.4, 2.4, 0.37), indexing="ij")
    notch = np.stack(axes, -1).reshape(-1, 3)
    assert occupied(result.ship, notch).mean() < 0.02
    assert occupied(result.ship, notch * (-1, 1, 1)).mean() > 0.98


@pytest.mark.parametrize("style", ["plates", "cells"])
def test_hull_colours_next_to_a_part_stay_mirrored(style):
    mesh = mesh_of([BODY, SIDE])
    points, faces = trimesh.sample.sample_surface(mesh, 60_000, seed=0)
    points = np.asarray(points)
    # the hull has a blue band across the place of the part, the part is red
    labels = np.where(points[:, 0] > 1.02, 1, 2 * (np.abs(points[:, 2] - 0.6) < 0.6))
    analysis = coloring.ImageColors(
        points, mesh.face_normals[faces], labels,
        [(200, 200, 200), (200, 0, 0), (0, 0, 200)], Camera(0.0, 0.0, 0.0, 1.0), (), ())
    ship = build_ship(mesh, Image.new("RGBA", (8, 8)), options(style=style), analysis).ship
    assert check_ship(ship) == []
    at = samples(-5.5, 5.5)
    at = at[~in_boxes(at, centred([SIDE])[1:], 0.6) & ~in_boxes(at, centred([mirrored(SIDE)])[1:], 0.6)]

    def colours(points):
        found = np.full(len(points), "", object)
        for colour in sorted({b.color for b in ship.blocks}):
            part = type(ship)([b for b in ship.blocks if b.color == colour])
            found[occupied(part, points)] = colour
        return found

    here, there = colours(at), colours(at * (-1, 1, 1))
    assert (here == "ff0000c8").sum() > 20
    assert not (here == "ffc80000").any()
    assert (here == there).mean() > 0.998


def test_the_block_limit_holds_with_parts():
    mesh = trimesh.creation.icosphere(subdivisions=5)
    x, y, z = mesh.vertices.T
    mesh.vertices *= (1 + 0.18 * np.cos(9 * x) * np.sin(9 * y) * np.sin(9 * z))[:, None]
    mesh.apply_scale((2.5, 2.5, 4))
    pod = trimesh.creation.box(extents=(1.6, 1.2, 2))
    pod.apply_translation((3.1, 0, 0))
    result = build_ship(
        trimesh.util.concatenate([mesh, pod]), None, options(detail=2000, resolution=192))
    assert result.parts >= 1 and 1000 < len(result.ship.blocks) <= MAX_BLOCKS
    assert check_ship(result.ship) == []


def test_blocks_that_touch_in_an_edge_are_one_part():
    def box(low, high):
        return low, high, None, 0

    edge = [box((0, 0, 0), (2, 2, 2)), box((2, 2, 0), (4, 4, 2))]
    apart = [box((0, 0, 5), (2, 2, 7))]
    assert plates._count_parts((set(), [(1, set(edge))])) == 1
    assert plates._count_parts((set(), [(1, set(edge + apart)), (-1, set(apart))])) == 3


def test_a_known_mirror_plane_is_used_for_a_less_symmetric_mesh():
    # the arms differ in length: 78 % of the volume has a counterpart
    mesh = mesh_of([((0.5, 0.5, 3), (0, 0, 0)), ((1.4, 0.4, 1.6), (0.95, 0, 0)),
                    ((1.4, 0.4, 1.1), (-0.95, 0, 0))])
    assert not build_ship(mesh, None, options(mirror=None)).symmetric
    assert build_ship(mesh, None, options(mirror=0.0)).symmetric
