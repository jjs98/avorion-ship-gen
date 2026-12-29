"""Slopes over the steps between plates."""

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from avogen.build import plates, ramps

BASE = ((-10, 0, 0), (10, 4, 30), None, 0)


def smooth(pieces, symmetric=True, most=500, hull=None):
    added, changed = ramps.smooth(pieces, symmetric, most, hull)
    result = [changed.get(p, p) for p in pieces] + added
    assert overlap(result) == 0
    assert len(plates._components(result)) == 1
    if symmetric:
        assert mirrored(result)
    return added, changed


def volume(piece):
    return ConvexHull(np.array(plates._vertices(piece), float)).volume


def overlap(pieces):
    """Number of pairs whose bounds overlap, except for two wedges in one box."""
    low, high = (np.array([p[i] for p in pieces]) for i in (0, 1))
    common = (np.minimum(high[:, None], high) - np.maximum(low[:, None], low) > 0).all(-1)
    return sum(1 for i, j in np.argwhere(np.triu(common, 1))
               if not (pieces[i][2] and pieces[i][:2] == pieces[j][:2]))


def mirrored(pieces):
    corners = lambda sign: sorted(
        sorted((sign * x, y, z) for x, y, z in plates._vertices(p)) for p in pieces)
    return corners(1) == corners(-1)


def shapes(pieces):
    return sorted(p[2][0] if ramps.is_corner(p[2]) else "Edge" for p in pieces)


def test_a_box_gets_no_ramps():
    assert smooth([BASE]) == ([], {})


def test_a_terrace_becomes_a_frustum():
    top = ((-6, 4, 4), (6, 6, 26), None, 3)
    added, changed = smooth([BASE, top])
    assert not changed
    assert shapes(added) == ["Edge"] * 4 + ["OuterCorner"] * 4
    # base 20 x 30, top 12 x 22, 2 high: exactly the volume of the frustum around the plate
    frustum = 2 * (600 + 264 + 4 * 16 * 26) / 6
    assert sum(map(volume, added)) == pytest.approx(frustum - 12 * 22 * 2)
    assert {p[3] for p in added} == {3}  # in the colour of the wall


def test_an_inner_corner_is_closed():
    tops = [((-10, 4, 0), (10, 6, 10), None, 0), ((-10, 4, 10), (-4, 6, 30), None, 0),
            ((4, 4, 10), (10, 6, 30), None, 0)]
    added, _ = smooth([BASE, *tops])
    assert shapes(added).count("InnerCorner") == 2


def test_a_cut_corner_on_a_plate_slopes_down_to_it():
    top = [((-4, 4, 4), (4, 6, 26), None, 0), ((-6, 4, 4), (-4, 6, 20), None, 0),
           ((4, 4, 4), (6, 6, 20), None, 0), ((4, 4, 20), (6, 6, 26), (1, 1, 1), 0),
           ((-6, 4, 20), (-4, 6, 26), (1, -1, 1), 0)]
    _, changed = smooth([BASE, *top])
    assert set(changed) == set(top[3:])
    for old, new in changed.items():
        assert new[2][0] == "InnerCorner"
        assert set(plates._vertices(old)) < set(plates._vertices(new))


def test_a_short_ramp_leads_over_to_a_longer_one():
    # the ledge narrows from 4 to 2 along a diagonal
    base = [((-6, 0, 0), (6, 4, 26), None, 0)] + [
        (((6, 0, 0), (8, 4, 14), None, 0)), ((6, 0, 14), (8, 4, 26), (1, 1, 1), 0),
        ((-8, 0, 0), (-6, 4, 14), None, 0), ((-8, 0, 14), (-6, 4, 26), (1, -1, 1), 0)]
    top = ((-4, 4, 0), (4, 6, 26), None, 0)
    added, _ = smooth([*base, top])
    right = [p for p in added if p[0][0] >= 4 and p[0][2] == 14 and p[1][2] == 26]
    assert shapes(right) == ["Corner", "InnerCorner", "OuterCorner"]
    assert sum(map(volume, right)) == pytest.approx(12 * (1 * 2 * 1 / 3 + 1 * 2 * 5 / 6 + 1 * 2 / 6))


def test_only_the_hull_gets_ramps_and_the_number_is_limited():
    top = ((-6, 4, 4), (6, 6, 26), None, 0)
    assert smooth([BASE, top], hull={BASE})[0] == []
    assert len(smooth([BASE, top], most=3)[0]) <= 3
    assert smooth([BASE, top], most=0) == ([], {})


@pytest.mark.parametrize("name", ["Corner", "InnerCorner", "OuterCorner"])
def test_every_pointed_corner_has_an_orientation(name):
    for sign in ramps._CUBE:
        shapes = {"Corner": [ramps._tip(sign)], "InnerCorner": [ramps._inner(sign)],
                  "OuterCorner": [ramps._outer(k, -sign[k], sign) for k in range(3)]}[name]
        for shape in shapes:
            ramps.orientation(shape)
            ramps.orientation(ramps.flipped(shape))
            assert ramps.flipped(ramps.flipped(shape)) == shape


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("symmetric", [True, False])
def test_random_terraces_stay_whole(seed, symmetric):
    random = np.random.default_rng(seed)
    pieces, below = [BASE], np.zeros((20, 30), bool)
    below[:] = True
    for level in range(4):
        cells = np.zeros((20, 30), bool)
        for _ in range(2):
            x, z = random.integers(0, 9), random.integers(0, 24)
            cells[x:x + random.integers(2, 11), z:z + random.integers(2, 20)] = True
        if symmetric:
            cells |= cells[::-1]
        cells &= below
        below = cells
        for z in range(30):  # rows along x, split in the middle
            for a, b in ramps._spans(np.flatnonzero(cells[:, z]).tolist()) if cells[:, z].any() else ():
                for a, b in ((a, min(b, 10)), (max(a, 10), b)):
                    if a < b:
                        pieces.append(((a - 10, 4 + 2 * level, z), (b - 10, 6 + 2 * level, z + 1), None, 0))
    added, _ = ramps.smooth(pieces, symmetric, 500)
    assert added
    assert overlap(pieces + added) == 0
    assert not symmetric or mirrored(added)


def test_a_groove_and_a_wall_under_a_wedge_get_ramps():
    # a plate over a narrower one: a groove all around
    middle, top = ((-6, 4, 4), (6, 8, 26), None, 0), ((-10, 8, 0), (10, 12, 30), None, 0)
    added, _ = smooth([BASE, middle, top])
    assert {p[0][1] for p in added} == {4, 6}  # half from below, half from above
    # the wall goes on as a wedge above
    wedge = [((-6, 6, 4), (-4, 8, 26), (2, -1, 1), 0), ((4, 6, 4), (6, 8, 26), (2, 1, 1), 0)]
    middle = ((-6, 4, 4), (6, 6, 26), None, 0)
    added, _ = smooth([BASE, middle, ((-4, 6, 4), (4, 8, 26), None, 0), *wedge])
    assert any(p[0][0] == 6 and p[2] == (2, 1, 1) for p in added)


def test_a_low_wall_far_from_the_ship_is_only_bevelled():
    # far from the ship: the long ramps are left out, a low wall is only bevelled
    top = ((-6, 4, 4), (6, 6, 26), None, 0)
    inside = np.zeros((40, 40, 40))
    added, _ = ramps.smooth([BASE, top], True, 500, None, inside)
    sizes = [np.subtract(p[1], p[0]) for p in added if p[2] == (2, 1, 1)]
    assert [tuple(s[:2]) for s in sizes] == [(3, 2)]


def test_a_gap_between_two_arms_stays_open():
    # two long arms in front of the hull, with hardly any ship between them
    arms = [((-14, 0, 30), (-8, 6, 60), None, 0), ((8, 0, 30), (14, 6, 60), None, 0)]
    body = ((-14, 0, 0), (14, 6, 30), None, 0)
    inside = np.zeros((20, 20, 70))
    inside[:14, :6, :30] = inside[8:14, :6, 30:60] = 1
    inside[6:8, :6, 30:60] = 0.4  # the arms are a little wider than their blocks
    added, _ = ramps.smooth([body, *arms], True, 500, None, inside)
    in_gap = [p for p in added if p[0][2] >= 30 and p[1][0] <= 8 and p[0][0] >= -8]
    assert all(min(np.subtract(p[1], p[0])[[0, 2]]) <= 3 for p in in_gap)
