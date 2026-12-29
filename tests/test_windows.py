"""Lit windows: found in the image and placed on the hull."""

import numpy as np
import pytest

from avogen.build import colors, decals

DARK, LAMP, ORANGE = (60, 70, 90), (255, 225, 150), (240, 90, 30)


def picture(spots, colour, size=3):
    image = np.tile(np.array(DARK, float), (300, 600, 1))
    for x, y in spots:
        image[y:y + size, x:x + size] = colour
    return image, np.ones(image.shape[:2], bool)


ROW = [(100 + 9 * k, 150) for k in range(8)]


def test_a_row_of_lights_is_found():
    found = colors.window_spots(*picture(ROW, LAMP))
    assert np.allclose(sorted(found.tolist()), [(x + 1.5, y + 1.5) for x, y in ROW])


@pytest.mark.parametrize("spots, colour, size", [
    (ROW, ORANGE, 3),  # paint
    ([(50 + 70 * k, 150) for k in range(7)], LAMP, 3),  # single lights far apart
    (ROW[:3], LAMP, 3),  # too few for a ship with windows
    ([(100 + 60 * k, 100) for k in range(6)], LAMP, 40),  # large faces
])
def test_other_bright_things_are_no_windows(spots, colour, size):
    assert not len(colors.window_spots(*picture(spots, colour, size)))


HULL = [((-5, 0, 0), (5, 6, 30), None, 0)]
THIN = (0.1, 0.1, 0.1)


def test_windows_lie_on_the_hull_on_both_sides():
    points = np.array([(4.5, 3.5, z + 0.5) for z in (4, 5, 6, 15)])
    normals = np.tile((1.0, 0, 0), (4, 1))
    found = decals.windows(HULL, points, normals, 3, True, THIN, 50)
    assert len(found) == 8 and {piece[3] for piece in found} == {3}
    for lower, upper, _, colour in found:
        assert (min(lower[0], upper[0]), max(lower[0], upper[0])) in ((5, 5.1), (-5.1, -5))
        assert ((-upper[0], *lower[1:]), (-lower[0], *upper[1:]), None, colour) in found
    right = sorted((low[2], up[2]) for low, up, *_ in found if low[0] > 0)
    # apart from each other, and a single one is longer
    assert all(a[1] < b[0] for a, b in zip(right, right[1:]))
    assert right[-1][1] - right[-1][0] > 1.5 * (right[0][1] - right[0][0])


def test_no_window_looks_aft_or_exceeds_the_limit():
    aft = decals.windows(
        HULL, np.array([(0.5, 3.5, 0.5)]), np.array([(0, 0, -1.0)]), 3, False, THIN, 50)
    points = np.array([(k + 0.5, 5.5, 9.5) for k in range(-4, 4)])
    many = decals.windows(HULL, points, np.tile((0, 1.0, 0), (8, 1)), 3, False, THIN, 5)
    assert aft == [] and len(many) == 5


def test_a_window_needs_a_flat_face():
    slope = [(*HULL[0][:2], (2, 1, 1), 0)]
    assert decals.windows(
        slope, np.array([(4.5, 3.5, 9.5)]), np.array([(1.0, 0, 0)]), 3, True, THIN, 50) == []
