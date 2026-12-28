"""Images of different sides that all look alike: elongated ships drawn lengthwise."""

import numpy as np
import pytest
from PIL import Image

from avogen.build import colors as coloring
from avogen.build import sides, views
from avogen.build.camera import find_camera, view_angles, view_axes
from test_colors import box, painted, render

DARK, STEEL = (34, 33, 32), (62, 61, 60)
MARKS = {0: (190, 90, 40), 90: (40, 150, 70), 180: (60, 80, 190), 270: (190, 170, 40)}


def cruiser(marks=MARKS):
    """Long along x, with nearly the same outline from its four long sides. Every side has a
    mark of its own; the keys are the pitch of the camera that looks straight at it."""
    parts = [
        (box((8, 1.6, 1.8)), DARK), (box((1.4, 1.0, 1.1), (4.6, 0, 0)), DARK),
        (box((1.2, 2.2, 2.4), (-2.6, 0, 0)), STEEL)]
    for pitch, colour in marks.items():
        side = view_axes(0, pitch)
        at = side[2] * (0.8 if pitch % 180 else 0.9)
        size = np.abs(side[0]) * 1.8 + np.abs(side[1]) * 0.9 + np.abs(side[2]) * 0.06
        # at different places, so that no mark covers another
        parts.append((box(size, at + side[0] * {0: 2.6, 90: 1.0, 180: -0.6, 270: 2.0}[pitch]), colour))
    return painted(*parts)


def pictures(mesh, colours, *wheres):
    return [(n, render(mesh, colours, perspective=0.0, size=(500, 300), **where))
            for n, where in enumerate(wheres, 1)]


def cameras(mesh, shown):
    return [find_camera(mesh, coloring.ship_mask(picture)) for _, picture in shown]


def towards(camera):
    return view_axes(camera.yaw, camera.pitch)[2]


@pytest.mark.parametrize("angles", [(30, 20, 0), (200, -40, 90), (10, 88, 200), (0, 90, 0)])
def test_the_angles_of_axes_give_the_axes_again(angles):
    axes = view_axes(*angles)
    np.testing.assert_allclose(view_axes(*view_angles(axes)), axes, atol=1e-6)


@pytest.fixture(scope="module")
def sheet():
    mesh, colours = cruiser()
    shown = pictures(mesh, colours, *({"yaw": 0, "pitch": pitch} for pitch in MARKS))
    return mesh, shown, cameras(mesh, shown)


def test_lengthwise_views_are_spread_over_the_four_sides(sheet):
    mesh, shown, found = sheet
    # the outlines alone lay some of them on the same side
    assert any(sides._same_side(a, b) for n, a in enumerate(found) for b in found[:n])
    settled, _ = sides.settle(mesh, shown, found)
    directions = np.array([towards(c) for c in settled])
    between = directions @ directions.T
    np.testing.assert_allclose(np.diag(between[::2, ::2]), 1, atol=1e-6)
    # opposite images on opposite sides, the others square to them
    assert between[0, 2] < -0.9 and between[1, 3] < -0.9
    assert abs(between[0, 1]) < 0.3 and abs(between[0, 3]) < 0.3


def test_every_side_keeps_the_mark_of_its_image(sheet, tmp_path):
    mesh, shown, found = sheet
    path = tmp_path / "ship.glb"
    mesh.export(path)
    result = views.analyse(path, np.eye(4), shown, found)
    points, normals, colours, _ = result.dense
    share = []
    for colour in MARKS.values():
        mine = coloring.accent_of(colours, [colour]) == 0
        # where the images were mixed, a mark would lie on several sides or be gone
        assert mine.sum() > 300, colour
        facing = normals[mine].mean(0)
        assert np.linalg.norm(facing) > 0.8, colour
        share.append(facing / np.linalg.norm(facing))
    assert np.abs(np.array(share) @ np.array(share).T - np.eye(4)).max(1).min() > 0.8


def test_the_same_view_twice_stays_on_one_side():
    mesh, colours = cruiser()
    [(_, picture)] = pictures(mesh, colours, {"yaw": 0, "pitch": 0})
    darker = np.array(picture).astype(float)
    darker[..., :3] *= (0.6, 0.65, 0.75)
    shown = [(1, picture), (2, Image.fromarray(darker.astype(np.uint8), "RGBA"))]
    found = cameras(mesh, shown)
    assert sides.settle(mesh, shown, found) == (found, [])


def test_views_of_different_sides_are_left_alone():
    mesh, colours = cruiser()
    shown = pictures(mesh, colours, {"yaw": 40, "pitch": 30}, {"yaw": 220, "pitch": 35})
    found = cameras(mesh, shown)
    assert not sides._same_side(*found)
    assert sides.settle(mesh, shown, found) == (found, [])


def test_the_clearer_of_two_contradicting_images_is_used_if_no_other_side_fits():
    # no two sides of it have the same outline, not even mirrored
    def plate(first, second):
        return painted(
            (box((6, 3, 0.5)), DARK), (box((1.5, 1.6, 0.5), (2.2, 2.0, 0)), DARK),
            (box((0.8, 1.0, 0.5), (-3.2, -0.6, 0)), DARK),
            (box((2.2, 1.6, 0.06), (-1.4, 0.4, 0.27)), first),
            (box((2.2, 1.6, 0.06), (1.4, -0.4, 0.27)), second))

    mesh, one = plate((190, 90, 40), DARK)
    _, other = plate(DARK, (60, 80, 190))
    shown = [(n, pictures(mesh, colours, {"yaw": 0, "pitch": 0})[0][1])
             for n, colours in ((1, one), (2, other))]
    found = cameras(mesh, shown)
    settled, notes = sides.settle(mesh, shown, found)
    assert sum(camera is None for camera in settled) == 1
    [note] = notes
    assert "zeigen dieselbe Seite mit verschiedenen Farben" in note
    used = 1 if settled[1] is None else 2
    assert note.endswith(f"nur die von Bild {used} wurden verwendet.")
