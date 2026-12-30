"""Images of which the user said which side of the ship they show."""

import numpy as np
import pytest
import trimesh
from scipy import ndimage

from avogen.build import sides, views, visual_hull
from avogen.build.camera import _surface, view_axes
from test_colors import box

# as in the game: x to port, y up, z to the bow
WINGS, NOSE, FIN = (0.2, 6, 5), (0.6, 0.6, 1.0), (0.4, 0.8, 0.6)


def fighter():
    """Two high wings beside a ball: from the front, above and behind nearly the same outline.
    A nose at the bow, a fin on top, a pod on the port side only."""
    return trimesh.util.concatenate([
        box(WINGS, (2.3, 0, 0)), box(WINGS, (-2.3, 0, 0)), box((4.4, 0.6, 0.6)),
        trimesh.creation.icosphere(subdivisions=3, radius=1.0),
        box(NOSE, (0, 0, 1.2)), box(FIN, (0, 1.2, -0.3)), box((0.8, 0.8, 0.8), (1.5, 0.5, 0))])


def seen(mesh, label, quarters=0):
    """The outline from a side, drawn as usual."""
    axes = np.array(sides._LABEL_AXES[label], float)
    points = _surface(mesh, 60_000) @ axes.T
    size = 300
    image = np.zeros((size, size), bool)
    at = np.round(points[:, :2] * 36 + size / 2).astype(int)
    image[size - 1 - at[:, 1], at[:, 0]] = True
    image = np.pad(image, 4)
    return np.rot90(ndimage.binary_closing(image, iterations=3), quarters)


@pytest.mark.parametrize("label", sides.LABELS)
def test_the_camera_stays_on_the_told_side(label):
    mesh = fighter()
    camera = sides.told(mesh, seen(mesh, label), label)
    axes = view_axes(camera.yaw, camera.pitch, camera.roll)
    np.testing.assert_allclose(axes, sides._LABEL_AXES[label], atol=0.15)
    assert camera.score > 0.7  # thin wings fit a coarse raster badly


def test_a_view_from_above_may_be_drawn_with_the_bow_to_the_right():
    mesh = trimesh.util.concatenate([box((2, 1, 6)), box((0.5, 0.5, 2), (0, 0, 3.5))])
    camera = sides.told(mesh, seen(mesh, "top", 3), "top")
    right = view_axes(camera.yaw, camera.pitch, camera.roll)[0]
    np.testing.assert_allclose(right, (0, 0, 1), atol=0.15)


@pytest.mark.parametrize("label", sides.LABELS)
def test_the_pose_undoes_the_side_of_the_image(label):
    ship = fighter()
    mask = seen(ship, label)
    # the shape as the AI makes it: x to the right in the image, y up, z to the camera
    made = ship.copy()
    turn = np.eye(4)
    turn[:3, :3] = sides._LABEL_AXES[label]
    made.apply_transform(turn)
    made.apply_transform(sides.pose(label, mask))
    np.testing.assert_allclose(made.vertices, ship.vertices, atol=1e-9)


def test_told_sides_make_an_upright_ship_of_alike_outlines():
    ship = fighter()
    told = dict(enumerate(("front", "left", "back", "bottom", "top"), 1))
    masks = {n: seen(ship, label) for n, label in told.items()}
    mesh = visual_hull.shape(masks, {}, None, told)
    np.testing.assert_allclose(mesh.extents / mesh.extents[1] * 6, ship.extents, rtol=0.05)
    points = trimesh.sample.sample_surface(mesh, 50_000, seed=0)[0] / mesh.extents[1] * 6
    # the fin is on top, the pod on the port side
    middle = points[np.abs(points[:, 0]) < 0.15]
    assert middle[:, 1].max() > 1.4 and middle[:, 1].min() > -1.2
    assert np.any((np.abs(points[:, 0] - 1.5) < 0.3) & (points[:, 1] > 0.8))
    assert not np.any((np.abs(points[:, 0] + 1.5) < 0.3) & (points[:, 1] > 0.8))


def test_sides_that_contradict_each_other_give_no_shape():
    ship = fighter()
    masks = {1: seen(ship, "front"), 2: np.ones((20, 400), bool), 3: seen(ship, "top")}
    assert visual_hull.shape(masks, {}, None, {1: "front", 2: "left", 3: "top"}) is None


def test_only_shapes_of_told_images_are_compared(tmp_path):
    ship = fighter()
    front, left = seen(ship, "front"), seen(ship, "left")
    paths = {n: tmp_path / f"{n}.glb" for n in (1, 2)}
    ship.export(paths[1])
    box((1, 1, 1)).export(paths[2])
    choice = views.choose_told(paths, {1: front, 2: left}, {1: "front"})
    assert (choice.shape, choice.laid) == (1, {1: views.TOLD})
    assert choice.cameras[1, views.TOLD][1].score > 0.7
    assert views.choose_told(paths, {1: front, 2: left}, {}) is None


@pytest.mark.parametrize("named, added", [
    (("front", "left"), True), (("left", "bottom"), True), (("front", "top"), True),
    (("front",), False), (("top", "bottom"), False)])
def test_missing_sides_are_only_added_if_the_images_leave_no_choice(named, added):
    ship = box(WINGS, (2.4, 0, 0)), box(WINGS, (-2.4, 0, 0)), box((4.6, 0.8, 0.8)), box((2, 2, 2))
    ship = trimesh.util.concatenate(ship)  # as long as wide: seen from above it is a square
    order = ("front", "left", "back", "bottom", "top")
    masks = {n: seen(ship, label) for n, label in enumerate(order, 1)}
    told = {order.index(label) + 1: label for label in named}
    found = visual_hull.completed(masks, told)
    if not added:
        assert found == told
        return
    kinds = [visual_hull._KINDS[label] for label in found.values()]
    assert kinds == [visual_hull._KINDS[label] for label in order]
    mesh = visual_hull.shape(masks, {}, None, found)
    np.testing.assert_allclose(mesh.extents / mesh.extents[1] * 6, ship.extents, rtol=0.06)


def test_the_shape_of_all_told_images_is_always_taken(tmp_path):
    ship = fighter()
    paths = {1: tmp_path / "1.glb", views.COMBINED: tmp_path / "7.glb"}
    ship.export(paths[1])
    box((1, 1, 1)).export(paths[views.COMBINED])
    masks = {1: seen(ship, "front")}
    assert views.choose_told(paths, masks, {1: "front"}).shape == 1
    assert views.choose_told(paths, masks, {1: "front"}, None, True).shape == views.COMBINED
