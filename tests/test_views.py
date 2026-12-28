import numpy as np
import pytest
import trimesh

from avogen.build import views
from avogen.build.camera import Camera, find_camera, quick_cameras, refine_camera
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


def slab(width, height, depth):
    """A standing shape with something at one corner, so that its ends differ."""
    return painted(
        (box((width, height, depth)), GREY),
        (box((width / 4, height / 5, depth), (width / 2, height / 4, depth / 2)), GREY))[0]


def test_a_top_view_with_the_bow_to_the_side_is_laid_down_too():
    for width, height in ((5.5, 2.4), (2.4, 5.5)):
        mesh = slab(width, height, 0.6)
        np.testing.assert_array_equal(
            views.stand_up(mesh, seen(mesh, yaw=0, pitch=0)), views.LAY_FLAT)


@pytest.mark.parametrize("yaw,pitch", [(0, 0), (0, 20), (20, 20), (30, 15)])
def test_a_tall_ship_is_not_thrown_over_by_one_image(yaw, pitch):
    mesh = box((3, 5, 2.1))
    np.testing.assert_array_equal(
        views.stand_up(mesh, seen(mesh, yaw=yaw, pitch=pitch)), np.eye(4))


def files(tmp_path, *meshes):
    paths = {}
    for n, mesh in enumerate(meshes, 1):
        paths[n] = tmp_path / f"{n}.glb"
        mesh.export(paths[n])
    return paths


def test_the_shape_that_fits_all_images_wins(tmp_path):
    right = pointed((0, 0, 2.5))
    paths = files(tmp_path, painted((box((4, 1.5, 4)), GREY))[0], right)
    masks = {1: seen(right, yaw=35, pitch=35), 2: seen(right, yaw=10, pitch=80)}
    choice = views.choose(paths, masks)
    assert choice.shape == 2 and choice.laid.get(2, False) is False
    assert set(choice.cameras[2, False]) == {1, 2}


@pytest.mark.parametrize("ship,laid", [
    # truly tall: the images show it standing
    (painted((box((3, 5, 2.1)), GREY), (box((1, 1, 2), (1, -1.5, 1.5)), GREY))[0], False),
    # as deep as wide, which one image alone would not lay down
    (pointed((0, 0, 2.5)), True),
])
def test_several_images_tell_whether_a_shape_stands_or_lies(tmp_path, ship, laid):
    masks = {1: seen(ship, yaw=35, pitch=35), 2: seen(ship, yaw=-50, pitch=25)}
    given = standing(ship) if laid else ship
    choice = views.choose(files(tmp_path, given), masks)
    assert choice.laid[1] is laid


def test_the_comparison_can_be_stopped(tmp_path):
    ship = pointed()
    with pytest.raises(views.Stopped):
        views.choose(files(tmp_path, ship), {1: seen(ship, yaw=35, pitch=35)}, lambda: True)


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


def test_refining_a_rough_camera_fits_like_a_full_search():
    ship = pointed((0, 0, 2.5))
    mask = seen(ship, yaw=35, pitch=35)
    [(_, starts)] = quick_cameras(ship, [mask])
    assert refine_camera(ship, mask, starts).score > find_camera(ship, mask).score - 0.02


@pytest.mark.parametrize("scores,chosen", [
    # the second has the higher mean, but contradicts one image
    ({1: (0.75, 0.75, 0.75), 2: (0.9, 0.9, 0.51)}, 1),
    ({1: (0.6, 0.6, 0.6), 2: (0.9, 0.9, 0.51)}, 2),
    # the shape made from all images has to be clearly better
    ({1: (0.85, 0.85, 0.82), views.COMBINED: (0.93, 0.92, 0.8)}, 1),
    ({1: (0.87, 0.63, 0.63), views.COMBINED: (0.95, 0.9, 0.89)}, views.COMBINED),
])
def test_a_shape_has_to_fit_every_image(tmp_path, monkeypatch, scores, chosen):
    paths = files(tmp_path, *[box((2, 1, 5))] * len(scores))
    paths = dict(zip(scores, paths.values()))
    numbers = {str(path): n for n, path in paths.items()}

    def cameras(path, masks):
        return [Camera(0.0, 0.0, 0.0, scores[numbers[str(path)]][int(m[0, 0])]) for m in masks]

    monkeypatch.setattr(views, "_PROCESSES", 1)
    monkeypatch.setattr(views, "_quick", lambda path, matrix, masks: [
        (camera, ()) for camera in cameras(path, masks)])
    monkeypatch.setattr(
        views, "_camera", lambda path, matrix, mask, starts=None: cameras(path, [mask])[0])
    monkeypatch.setattr(views, "_side_fits", lambda *args: {})
    masks = {i: np.full((4, 4), i - 1) for i in (1, 2, 3)}
    assert views.choose(paths, masks).shape == chosen
