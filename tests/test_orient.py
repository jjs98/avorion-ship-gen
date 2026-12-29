"""Straightening along the mirror plane, bow to +z (orient.py)."""

import numpy as np
import pytest
import trimesh
from PIL import Image

from avogen.build import colors as coloring
from avogen.build import occupancy, orient
from avogen.build.camera import Camera, project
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


@pytest.mark.parametrize("value,drawn,turned_around", [
    (1.0, False, True), (1.0, True, False), (2.0, True, True)])
def test_a_drawn_ship_is_only_turned_around_if_that_is_sure(monkeypatch, value, drawn,
                                                            turned_around):
    monkeypatch.setattr(orient, "bow", lambda mesh: value)
    result = orient.align(box((2, 1, 5)), drawn=drawn)
    assert (result.matrix[2][2] < 0) == turned_around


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


def marked():
    """The arrow with a part on its +x side, seen with the bow at +z."""
    return join(arrow(), box((0.5, 0.4, 0.8), (1.0, 0.8, 0.5)))


def side_of_the_part(mesh):
    vertices = mesh.vertices
    part = vertices[(np.abs(vertices[:, 1] - 1.0) < 0.05) & (vertices[:, 2] > 0)]
    return np.sign(part[:, 0].mean())


@pytest.mark.parametrize("degrees", [40, 180, -150])
def test_turning_never_mirrors_the_ship(degrees):
    # 180 and -150 go through the reversal of bow and stern
    found = orient.align(turned(marked(), degrees))
    assert widths(found.mesh, 2.5, 10) < widths(found.mesh, -10, -2) / 2
    assert side_of_the_part(found.mesh) == 1


@pytest.mark.parametrize("degrees", [40, 180])
def test_colour_stays_on_its_side_after_turning(degrees):
    found = orient.align(turned(marked(), degrees))
    points, faces = trimesh.sample.sample_surface(found.mesh, 30_000, seed=0)
    points, normals = np.asarray(points), np.asarray(found.mesh.face_normals)[faces]
    painted = (points[:, 0] > 0.7) & (points[:, 1] > 0.55) & (points[:, 2] > -0.2) & (points[:, 2] < 1.2)
    image = coloring.ImageColors(
        points, normals, painted.astype(int), [(170, 170, 170), (60, 60, 60)],
        Camera(0.0, 0.0, 0.0, 1.0), (), ())
    ship = build_ship(found.mesh, Image.new("RGBA", (8, 8)), HullOptions(
        symmetry="off", mirror=found.mirror, resolution=96), image).ship
    dark = [b for b in ship.blocks if b.color == "ff3c3c3c"]
    # the plane was found, so the unseen side would be coloured too: only the part is painted
    assert dark and all(b.lower[0] + b.upper[0] > 0 for b in dark)


@pytest.mark.parametrize("gain,yaw", [(0.02, 0.0), (0.1, 2.0)])
def test_a_small_turn_needs_a_clearly_better_plane(monkeypatch, gain, yaw):
    mesh = join(arrow(), box((0.5, 0.4, 0.8), (1.4, 0.3, 0.5)))
    unturned = orient._Mirror(mesh).unturned()
    monkeypatch.setattr(
        orient._Mirror, "fine", lambda self, *_: (unturned[0] + gain, 2.0, unturned[2]))
    assert orient.align(mesh).yaw == yaw


def test_the_quarter_turn_keeps_a_plane_across():
    mesh = join(box((2, 1, 6)), box((0.3, 0.6, 0.6), (1.15, 0, 0)))
    found = orient.align(mesh, turn=True)
    # the ship is the same front and back: that plane lies along it after the turn
    assert found.mirror == pytest.approx(found.mesh.bounds[:, 0].mean(), abs=0.05)


def test_a_far_mirror_plane_does_not_widen_the_raster():
    triangles = np.asarray(box((2, 1, 5)).triangles)
    plain = occupancy.rasterise(triangles, 64, "off", 0.8)
    near = occupancy.rasterise(triangles, 64, "off", 0.8, 0.2)
    far = occupancy.rasterise(triangles, 64, "off", 0.8, 3.0)
    assert near.mirrored and not far.mirrored
    assert far.inside.shape == plain.inside.shape


def ship():
    """Flat decks, a narrow bow, a broad stern and a bridge: one mirror plane."""
    return join(box((3, 0.8, 4), (0, 0, -1)), box((1.4, 0.8, 3), (0, 0, 2.5)),
                box((1, 0.6, 1.2), (0, 0.7, -2)))


def tilted(mesh, yaw, pitch, roll):
    mesh = mesh.copy()
    for degrees, axis in ((roll, (0, 0, 1)), (pitch, (1, 0, 0)), (yaw, (0, 1, 0))):
        mesh.apply_transform(
            trimesh.transformations.rotation_matrix(np.radians(degrees), axis))
    return mesh


def left_over(found, *angles):
    """Degrees between the alignment of the tilted ship and the level one."""
    rotation = found.matrix[:3, :3] @ tilted_matrix(*angles)
    return np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))


def tilted_matrix(yaw, pitch, roll):
    matrix = np.eye(4)
    for degrees, axis in ((roll, (0, 0, 1)), (pitch, (1, 0, 0)), (yaw, (0, 1, 0))):
        matrix = trimesh.transformations.rotation_matrix(np.radians(degrees), axis) @ matrix
    return matrix[:3, :3]


@pytest.mark.parametrize("angles", [
    (0, 17, 0), (0, -25, 0), (0, 0, 20), (30, 15, -10), (-20, -30, 25), (10, 35, 35)])
def test_a_tilted_ship_is_levelled(angles):
    found = orient.align(tilted(ship(), *angles))
    assert left_over(found, *angles) < 3
    assert found.mesh.extents == pytest.approx(ship().extents, rel=0.08)
    assert found.mirror == pytest.approx(0, abs=0.05)
    assert found.mesh.vertices == pytest.approx(
        trimesh.transform_points(tilted(ship(), *angles).vertices, found.matrix))


@pytest.mark.parametrize("top", [(0.5, 2.0), (2.0, 0.5), (1.0, 2.2)])
def test_a_sloping_top_is_not_laid_on_its_slope(top):
    stern, nose = top
    mesh = trimesh.convex.convex_hull(
        [(x, 0, z) for x in (-1.5, 1.5) for z in (-3, 3)]
        + [(x, y, z) for x in (-1.5, 1.5) for y, z in ((stern, -3), (nose, 3))])
    found = orient.align(mesh)
    assert found.matrix[1] == pytest.approx((0, 1, 0, 0))


def test_a_drawn_ship_is_not_levelled():
    found = orient.align(tilted(ship(), 0, 17, 0), drawn=True)
    assert found.matrix[1] == pytest.approx((0, 1, 0, 0))


def test_the_camera_of_the_colours_turns_along_with_roll_and_pitch():
    points = np.array([(1.0, 0.0, 0.0), (0.0, 1.0, 2.0), (-1.0, 0.5, -1.0)])
    camera = Camera(40.0, 25.0, 0.0, 1.0, rivals=(Camera(220.0, 25.0, 0.0, 0.9),))
    analysis = coloring.ImageColors(
        points, points, np.zeros(3, int), [(0, 0, 0)], camera, (), ())
    matrix = np.eye(4)
    matrix[:3, :3] = tilted_matrix(20, -30, 15)
    found = orient.moved(analysis, matrix)
    for new, old in ((found.camera, camera), (found.camera.rivals[0], camera.rivals[0])):
        assert project(found.points, new, 5) == pytest.approx(project(points, old, 5))


def wedge(nose_height, half_height, width, edge=0.0):
    """Top and bottom slope towards the nose by the same angle: level as it is. With an edge,
    the stern is a thin slab with a ridge, a flat dart."""
    if edge:
        points = [(0, 0, 10), (0, half_height, 0), (0, -half_height, 0)] + [
            (x * width / 2, y * edge / 2, 0) for x in (-1, 1) for y in (-1, 1)]
    else:
        points = [(x * width / 2 * (1 if z == 0 else 0.5),
                   y * (half_height if z == 0 else nose_height), z)
                  for x in (-1, 1) for y in (-1, 1) for z in (0, 10)]
    return trimesh.convex.convex_hull(np.array(points, float))


WEDGES = [(0.3, 1.5, 5, 0), (0.1, 1, 4, 0), (0.5, 1, 4, 0), (0.2, 2, 5, 0), (0, 1, 6, 0.2)]


@pytest.mark.parametrize("shape", WEDGES)
def test_a_level_wedge_is_not_laid_on_one_of_its_faces(shape):
    found = orient.align(wedge(*shape))
    assert found.matrix[1] == pytest.approx((0, 1, 0, 0))


@pytest.mark.parametrize("shape", WEDGES)
def test_a_pitched_wedge_comes_back_level(shape):
    mesh = wedge(*shape)
    found = orient.align(tilted(mesh, 0, 15, 0))
    assert left_over(found, 0, 15, 0) < 3


@pytest.mark.parametrize("yaw, turned", [(20, True), (320, True), (160, False), (200, False)])
def test_the_near_end_of_a_picture_from_behind_is_the_stern(yaw, turned):
    # yaw 0 looks at the end at +z, which has to be the bow
    turn = orient.stern_near(Camera(yaw, 30, 0.0, 0.9))
    assert turn.tolist() == np.diag([-1, 1, -1, 1] if turned else [1, 1, 1, 1]).tolist()


@pytest.mark.parametrize("yaw, score", [(90, 0.9), (275, 0.9), (20, 0.5)])
def test_a_view_from_the_side_or_an_unsure_one_does_not_tell_the_stern(yaw, score):
    assert orient.stern_near(Camera(yaw, 30, 0.0, score)) is None


def bent(mesh, by):
    """The mesh with its ends moved sideways by this, the middle stays."""
    mesh = mesh.subdivide_to_size(0.4)
    vertices = np.array(mesh.vertices)
    vertices[:, 0] += by * (vertices[:, 2] / np.abs(vertices[:, 2]).max()) ** 2
    mesh.vertices = vertices
    return mesh


def plane_with_wings():
    return join(box((1.2, 1, 12)), box((7, 0.3, 2.5), (0, 0, -1)), box((3, 0.3, 1), (0, 0, -5)))


def test_a_bent_ship_is_straightened():
    straight = orient.straighten(bent(plane_with_wings(), 0.8), 0.0)
    x, _, z = np.array(straight.vertices).T
    middles = [np.ptp(x[abs(z - at) < 0.4]) / 2 + x[abs(z - at) < 0.4].min()
               for at in (-5.5, 0.8, 5.5)]
    assert np.ptp(middles) < 0.25  # it was 0.8


def test_a_straight_ship_and_one_with_a_part_on_one_side_are_not_bent():
    ship = plane_with_wings()
    assert orient.straighten(ship, 0.0) is None
    assert orient.straighten(join(ship, box((1, 1, 2), (1.5, 0.8, 4))), 0.0) is None
