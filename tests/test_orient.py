"""Straightening along the mirror plane, bow to +z (orient.py)."""

import numpy as np
import pytest
import trimesh

from avogen.build import orient
from avogen.build.hull import HullOptions, build_ship, check_ship


def box(extents, at=(0, 0, 0)):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(at)
    return mesh


def join(*meshes):
    return trimesh.util.concatenate(meshes)


def arrow():
    """Long hull, broad stern at -z, two wings and a fin: one mirror plane."""
    hull = trimesh.convex.convex_hull(
        [(x, y, -3) for x in (-1, 1) for y in (0, 1)] + [(0, 0.3, 4)])
    wings = [box((0.8, 0.2, 1.2), (side * 1.2, 0.3, -2)) for side in (-1, 1)]
    return join(hull, *wings, box((0.2, 0.8, 1), (0, 1.2, -2.3)))


def turned(mesh, degrees):
    mesh = mesh.copy()
    mesh.apply_transform(
        trimesh.transformations.rotation_matrix(np.radians(degrees), (0, 1, 0)))
    return mesh


def widths(mesh, low, high):
    """Width of the surface points with low < z < high."""
    points = np.asarray(trimesh.sample.sample_surface(mesh, 20_000, seed=3)[0])
    part = points[(points[:, 2] > low) & (points[:, 2] < high)]
    return np.ptp(part[:, 0])


@pytest.mark.parametrize("degrees", [12, -25, 40])
def test_a_turned_ship_is_straightened(degrees):
    found = orient.align(turned(arrow(), degrees))
    assert abs(found.yaw - degrees) < 1
    assert found.mirror == pytest.approx(0, abs=0.03)
    assert found.mesh.extents == pytest.approx(arrow().extents, rel=0.03)


def test_one_sided_part_does_not_tilt_the_axis():
    mesh = join(arrow(), box((0.5, 0.4, 0.8), (1.5, 0.3, 0.5)))
    found = orient.align(turned(mesh, -25))
    assert abs(found.yaw + 25) < 1
    assert found.mirror is not None
    # the plane of the hull, not the middle of the bounds
    wings = found.mesh.vertices[found.mesh.vertices[:, 1] > 0.9, 0]
    assert found.mirror == pytest.approx((wings.min() + wings.max()) / 2, abs=0.04)


def test_a_straight_box_stays_as_it_is():
    mesh = box((2, 1, 5))
    found = orient.align(mesh)
    assert found.mesh is mesh and found.yaw == 0
    assert found.mirror == pytest.approx(0, abs=1e-9)


def test_a_plane_wider_than_long_gets_its_fuselage_along_z():
    mesh = join(box((1, 0.8, 3)), box((7, 0.2, 1), (0, 0, -0.5)), box((2.4, 0.2, 0.6), (0, 0, -1.6)),
                box((0.6, 0.6, 0.6), (0, 0.6, -1.4)))
    for degrees in (0, 90):
        found = orient.align(turned(mesh, degrees))
        assert abs(abs(found.yaw) - degrees) < 1
        assert found.mesh.extents[0] == pytest.approx(7, rel=0.03)


def test_the_slender_end_becomes_the_bow():
    found = orient.align(turned(arrow(), 180))
    assert found.bow > 0 and found.notes == []
    assert widths(found.mesh, 2.5, 10) < widths(found.mesh, -10, -2) / 2
    straight = orient.align(arrow())
    assert straight.bow < 0 and straight.mesh.extents == pytest.approx(arrow().extents)


def test_an_unsure_bow_gives_a_note():
    assert orient.align(box((2, 1, 5))).notes == [orient.BOW_NOTE]


def test_the_quarter_turn_has_no_mirror_plane():
    found = orient.align(arrow(), turn=True)
    assert found.mirror is None and found.mesh.extents[0] > found.mesh.extents[2]


def test_symmetry_mirrors_at_the_found_plane():
    mesh = join(box((2, 1, 6)), box((0.3, 0.6, 0.6), (1.15, 0, -1)))
    found = orient.align(mesh)
    assert found.mirror == pytest.approx(0, abs=0.03)
    result = build_ship(found.mesh, None, HullOptions(
        symmetry="on", mirror=found.mirror, resolution=96))
    assert check_ship(result.ship) == []
    # both sides of x = 0 carry the part: the hull is in the middle
    low = min(b.lower[0] for b in result.ship.blocks)
    high = max(b.upper[0] for b in result.ship.blocks)
    assert -low == pytest.approx(high) and high == pytest.approx(1.3 * 5, rel=0.1)
