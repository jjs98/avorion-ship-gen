"""The hull from layered plates (style "plates", the default)."""

import numpy as np
import pytest
import trimesh
from PIL import Image

from avogen.blockshapes import block_vertices, shape_of
from avogen.build import colors as coloring
from avogen.build.camera import Camera
from avogen.build.hull import MAX_BLOCKS, HullOptions, build_ship, check_ship

LENGTH = 30.0


def build(mesh, image=None, analysis=None, **options):
    options = HullOptions(**{"resolution": 128, "symmetry": "off", **options})
    result = build_ship(mesh, image, options, analysis)
    assert check_ship(result.ship) == []
    sizes = np.array([b.size for b in result.ship.blocks])
    # no splinters
    assert sizes.min() >= 0.005 * options.length
    assert {shape_of(b.type) for b in result.ship.blocks} <= {"Box", "Edge"}
    return result


def box(extents, at=(0, 0, 0)):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(at)
    return mesh


def join(*meshes):
    return trimesh.util.concatenate(meshes)


def prism(outline, height):
    """A plate with this outline in (x, z)."""
    return trimesh.convex.convex_hull([(x, y, z) for x, z in outline for y in (0, height)])


def bounds(ship):
    return (np.min([b.lower for b in ship.blocks], 0), np.max([b.upper for b in ship.blocks], 0))


def slopes(block):
    """(points of the sloped face, its outward normal) of a wedge."""
    points = np.array(block_vertices(block))
    centre = points.mean(0)
    size = np.array(block.size)
    for i in range(3):
        for j in range(i + 1, 3):
            # the sloped face of an edge holds four corners and crosses the axes i and j
            for sign in (1, -1):
                normal = np.zeros(3)
                normal[i], normal[j] = 1 / size[i], sign / size[j]
                distance = (points - (np.array(block.lower) + block.upper) / 2) @ normal
                for side in (1, -1):
                    face = points[np.abs(distance) < 1e-6]
                    if len(face) == 4:
                        out = face.mean(0) - centre
                        normal = normal / np.linalg.norm(normal)
                        return face, normal if out @ normal > 0 else -normal
    raise AssertionError("no sloped face")


def mirrored_corners(ship, sign):
    return sorted(
        (sorted((round(sign * x, 6), round(y, 6), round(z, 6)) for x, y, z in block_vertices(b)),
         b.color)
        for b in ship.blocks)


@pytest.mark.parametrize("layers", ["auto", "vertical", "sideways", "lengthwise"])
def test_a_box_is_one_block(layers):
    result = build(box((2, 1, 5)), layers=layers)
    assert len(result.ship.blocks) == 1 and result.iou > 0.99
    assert result.ship.blocks[0].size == pytest.approx((12, 6, 30), rel=0.02)


@pytest.mark.parametrize("axis,layers", [(2, "lengthwise"), (1, "vertical")])
def test_a_cylinder_has_a_smooth_outline_without_stairs(axis, layers):
    mesh = trimesh.creation.cylinder(radius=1, height=3, sections=64)
    if axis == 1:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
    result = build(mesh, layers=layers, resolution=192, detail=300)
    ship = result.ship
    assert result.iou > 0.97 and len(ship.blocks) < 80
    wedges = [b for b in ship.blocks if shape_of(b.type) == "Edge"]
    assert len(wedges) >= 12
    across = [k for k in range(3) if k != axis]
    low, high = bounds(ship)
    centre, radius = (low + high) / 2, (high - low)[across[0]] / 2
    for block in wedges:
        face, normal = slopes(block)
        radial = (face.mean(0) - centre)[across]
        assert normal[across] @ radial / np.linalg.norm(radial) > np.cos(np.radians(20))
        assert abs(normal[axis]) < 1e-9
        assert np.linalg.norm((face - centre)[:, across], axis=1) == pytest.approx(
            radius, abs=0.07 * radius)


def test_a_flat_cone_has_few_plates_with_level_tops():
    mesh = trimesh.creation.cone(radius=5, height=1, sections=64)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0)))
    result = build(mesh, layers="vertical", detail=300)
    levels = {round(b.upper[1], 6) for b in result.ship.blocks}
    assert 2 <= len(levels) <= 12 and result.iou > 0.75


def test_a_triangular_hull_has_straight_edges():
    mesh = prism([(-3, 0), (3, 0), (0, 10)], 1)
    result = build(mesh, resolution=192, layers="vertical")
    assert len(result.ship.blocks) <= 8 and result.iou > 0.95
    wedges = [b for b in result.ship.blocks if shape_of(b.type) == "Edge"]
    assert wedges
    for block in wedges:
        face, normal = slopes(block)
        # the sides run 3 across on 10 along
        assert abs(normal[0]) == pytest.approx(10 / np.hypot(3, 10), abs=0.02)
        assert abs(normal[1]) < 1e-9 and normal[2] > 0


def test_a_hole_in_a_plate_stays():
    frame = join(
        box((6, 1, 1.5), (0, 0, -2.25)), box((6, 1, 1.5), (0, 0, 2.25)),
        box((1.5, 1, 3), (-2.25, 0, 0)), box((1.5, 1, 3), (2.25, 0, 0)))
    result = build(frame, layers="vertical")
    assert len(result.ship.blocks) <= 6 and result.iou > 0.95
    low, high = bounds(result.ship)
    centre = (low + high) / 2
    assert not any(all(l < c < u for l, c, u in zip(b.lower, centre, b.upper))
                   for b in result.ship.blocks)


@pytest.mark.parametrize("layers", ["vertical", "sideways", "lengthwise"])
def test_thin_slanted_beam_keeps_two_hulls_together(layers):
    beam = trimesh.creation.cylinder(radius=0.05, segment=[(0, 0, 0), (2.5, 1.5, 4)])
    mesh = join(box((1, 1, 1)), box((1, 1, 1), (2.5, 1.5, 4)), beam)
    ship = build(mesh, layers=layers).ship
    low, high = bounds(ship)
    assert high - low == pytest.approx(np.array((3.5, 2.5, 5)) * LENGTH / 5, rel=0.05)


def test_two_separate_hulls_are_connected():
    ship = build(join(box((1, 1, 4)), box((1, 1, 4), (3, 0, 0))), symmetry="auto").ship
    assert len(ship.blocks) <= 8


def test_a_spike_keeps_its_length():
    mesh = join(box((2, 2, 3)), prism([(-0.6, 1.5), (0.6, 1.5), (0, 8)], 0.5))
    low, high = bounds(build(mesh).ship)
    assert high[2] - low[2] > 0.93 * LENGTH


def fighter():
    wing = prism([(-4, -2), (4, -2), (0, 3)], 0.5)
    body = trimesh.convex.convex_hull(
        [(x, y, -2) for x in (-1, 1) for y in (0, 2)] + [(0, 0.5, 5)])
    return join(wing, body, box((1, 1, 1), (0, 2, -1)))


@pytest.mark.parametrize("layers", ["vertical", "sideways", "lengthwise"])
def test_symmetry_is_exact(layers):
    result = build(fighter(), layers=layers, symmetry="auto")
    assert result.symmetric and result.iou > 0.7
    assert mirrored_corners(result.ship, 1) == mirrored_corners(result.ship, -1)


def test_a_slanted_colour_border_runs_across_a_plate():
    mesh = box((4, 0.5, 8))
    points, faces = trimesh.sample.sample_surface(mesh, 40_000, seed=0)
    points = np.asarray(points)
    labels = (points[:, 2] > points[:, 0] * 2).astype(int)
    analysis = coloring.ImageColors(
        points, mesh.face_normals[faces], labels, [(200, 200, 200), (200, 0, 0)],
        Camera(0.0, 0.0, 0.0, 1.0), (), ())
    ship = build(mesh, Image.new("RGBA", (8, 8)), analysis, layers="vertical",
                 resolution=192).ship
    assert len({b.color for b in ship.blocks}) == 2 and len(ship.blocks) <= 10
    wedges = [b for b in ship.blocks if shape_of(b.type) == "Edge"]
    assert len({b.color for b in wedges}) == 2
    # no gap and no overlap: the blocks fill the box
    volume = sum(np.prod(b.size) * (0.5 if shape_of(b.type) == "Edge" else 1) for b in ship.blocks)
    low, high = bounds(ship)
    assert volume == pytest.approx(np.prod(high - low))


def rugged():
    """An ellipsoid with many bumps: needs as many blocks as are offered."""
    mesh = trimesh.creation.icosphere(subdivisions=5)
    x, y, z = mesh.vertices.T
    mesh.vertices *= (1 + 0.18 * np.sin(9 * x) * np.sin(9 * y) * np.sin(9 * z))[:, None]
    mesh.apply_scale((2.5, 2.5, 4))
    return mesh


@pytest.mark.parametrize("detail", [300, 800, 1500])
def test_detail_controls_the_block_count(detail):
    result = build(rugged(), detail=detail, resolution=192)
    assert len(result.ship.blocks) == pytest.approx(detail, rel=0.2)


def test_the_block_limit_holds():
    result = build(rugged(), detail=2000, resolution=256, layers="sideways")
    assert 1400 < len(result.ship.blocks) <= MAX_BLOCKS


def test_the_same_mesh_gives_the_same_ship():
    first, second = (build(rugged(), detail=500, symmetry="auto").ship for _ in range(2))
    assert first == second
