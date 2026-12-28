import numpy as np
import pytest
import trimesh

from avogen.build import views
from avogen.build.camera import find_camera
from test_colors import GREY, box, mask_of, painted, render


def pointed(extra=(0, 0, 0)):
    """Flat, lying, different at every end."""
    mesh, _ = painted(
        (box((2.4, 0.5, 4)), GREY), (box((0.6, 0.6, 1), (0.9, 0.4, -1)), GREY),
        (box((0.5, 0.4, 2), extra), GREY))
    return mesh


def seen(mesh, **view):
    return mask_of(render(mesh, np.tile(GREY, (len(mesh.faces), 1)), **view))


def standing(mesh):
    """Its top turned towards +z: what the AI makes of an image from straight above."""
    mesh = mesh.copy()
    mesh.apply_transform(np.linalg.inv(views.LAY_FLAT))
    return mesh


def test_a_shape_that_faces_its_image_with_the_flat_side_is_laid_down():
    ship = pointed((0, 0, 2.5))
    up = standing(ship)
    matrix = views.stand_up(up, seen(up, yaw=0, pitch=0))
    up.apply_transform(matrix)
    np.testing.assert_allclose(up.bounds, ship.bounds, atol=1e-9)


@pytest.mark.parametrize("mesh,view", [
    (box((2, 1, 5)), {"yaw": 0, "pitch": 0}),  # lies already
    (painted((box((1, 5, 0.6)), GREY), (box((0.3, 1, 2), (0, -1.5, 1)), GREY))[0],  # tall,
     {"yaw": 60, "pitch": 30}),  # and the image shows it as that
])
def test_other_shapes_stay_as_they_are(mesh, view):
    np.testing.assert_array_equal(views.stand_up(mesh, seen(mesh, **view)), np.eye(4))


def test_the_shape_that_fits_all_images_wins(tmp_path):
    right = pointed((0, 0, 2.5))
    wrong = painted((box((4, 1.5, 4)), GREY))[0]
    paths = {1: tmp_path / "1.glb", 2: tmp_path / "2.glb"}
    wrong.export(paths[1])
    right.export(paths[2])
    masks = {1: seen(right, yaw=35, pitch=35), 2: seen(right, yaw=10, pitch=80)}
    compared = views.compare(paths, masks, stand=True)
    fits = {n: [c.score for c in found.values()] for n, (_, found) in compared.items()}
    assert np.mean(fits[2]) > np.mean(fits[1]) + 0.05 and views.best(compared) == 2


@pytest.mark.parametrize("pitches,turned", [
    ((-40, -35, 88), True), ((40, -35, 30), False), ((-88, 85), False),
])
def test_oblique_images_tell_which_side_is_up(pitches, turned):
    cameras = [views.Camera(0, pitch, 0, 0.9) for pitch in pitches]
    assert views.upside_down(cameras) is turned


def test_cameras_in_processes_are_those_of_find_camera(tmp_path):
    ship = pointed((0, 0, 2.5))
    path = tmp_path / "s.glb"
    ship.export(path)
    mask = seen(ship, yaw=35, pitch=35)
    matrix = views.TURNED_OVER
    found = views.cameras([(path, matrix, mask), (path, np.eye(4), mask)])
    assert found[1] == find_camera(trimesh.load(path, force="mesh"), mask)
    assert found[0].score < found[1].score


def test_a_camera_turns_with_the_mesh():
    ship = pointed((0, 0, 2.5))
    mask = seen(ship, yaw=35, pitch=35)
    camera = find_camera(ship, mask)
    matrix = trimesh.transformations.rotation_matrix(np.radians(70), (0, 1, 0))
    ship.apply_transform(matrix)
    again = find_camera(ship, mask)
    moved = views.turned(camera, matrix)
    assert abs((moved.yaw - again.yaw + 180) % 360 - 180) < 6 and moved.pitch == camera.pitch
