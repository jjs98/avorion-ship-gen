import numpy as np
import pytest

from avogen.build import tubes
from avogen.build.plates import _vertices
from avogen.build.ramps import flipped

SIZES, COUNTS = (3.0, 3.0, 3.0), (30, 40, 100)


def solid(*parts):
    """The half of a ship from x = 0 on; parts: (centre x, y, radius, z0, z1)."""
    cells = np.zeros((90, 120, 300), np.float32)
    x, y = np.ogrid[:90, :120]
    for cx, cy, radius, z0, z1 in parts:
        cells[:, :, z0:z1][(x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= radius ** 2] = 1
    return cells


def lattice(cells):
    return cells.reshape(30, 3, 40, 3, 100, 3).mean((1, 3, 5))


def test_a_nacelle_is_found_also_where_a_pylon_meets_it():
    cells = solid((60, 60, 15, 10, 200))
    cells[0:50, 55:65, 90:130] = 1
    [tube] = tubes.find(cells, True)
    assert tube.places[0] < 15 and tube.places[-1] > 195
    assert np.abs(tube.bounds - (45, 75, 45, 75)).max() <= 1
    assert np.diff(tube.places).max() == np.diff(tube.places).min()


@pytest.mark.parametrize("cells", [
    solid((60, 60, 15, 10, 50)),  # no longer than wide
    solid((0, 60, 40, 10, 290)),  # large: a hull
    np.pad(np.ones((30, 30, 200), np.float32), ((30, 30), (45, 45), (50, 50))),  # a beam
], ids=["short", "large", "beam"])
def test_other_parts_are_no_tubes(cells):
    assert tubes.find(cells, True) == []


def test_a_tube_in_the_middle_is_the_same_on_both_sides():
    [tube] = tubes.find(solid((0, 60, 15, 10, 200)), True)
    assert (tube.bounds[:, 0] == -tube.bounds[:, 1]).all()


@pytest.mark.parametrize("centre, radius", [(60, 15), (60, 9), (0, 15)])
def test_a_tube_becomes_a_prism_without_gaps_or_overlap(centre, radius):
    cells = solid((centre, 60, radius, 9, 201))
    [tube] = tubes.find(cells, True)
    [segment] = tubes.segments(tube, SIZES, COUNTS)
    assert segment.z == (3, 67)
    pieces = tubes.pieces(segment, lattice(cells))
    area = sum((b[0] - a[0]) * (b[1] - a[1]) * (0.5 if wedge else 1) for a, b, wedge in pieces)
    circle = np.pi * (radius / 3) ** 2 * (0.5 if centre == 0 else 1)
    assert area == pytest.approx(circle, rel=0.12)
    # convex: no corner of any piece lies outside of the circle by more than a unit
    for lower, upper, wedge in pieces:
        for x, y, _ in _vertices((lower, upper, wedge, 0)):
            assert np.hypot(x - centre / 3, y - 20) <= radius / 3 + 0.75
    # both halves of a nacelle are alike
    if centre:
        mirrored = {((40 - b[0], a[1], a[2]), (40 - a[0], b[1], b[2]), flipped(w))
                    for a, b, w in pieces}
        assert mirrored == set(pieces)


def test_a_corner_where_the_hull_meets_the_tube_is_filled():
    cells = solid((60, 60, 15, 9, 201))
    cells[30:60, 30:60, 60:120] = 1
    [tube] = tubes.find(cells, True)
    [segment] = tubes.segments(tube, SIZES, COUNTS)
    wedges = [p for p in tubes.pieces(segment, lattice(cells)) if p[2] == (2, -1, -1)]
    assert wedges and all(b[2] <= 21 or a[2] >= 39 for a, b, _ in wedges)


def test_a_tapered_tube_gets_segments():
    cells = solid(*((60, 60, 9 + n, 9 + 30 * n, 39 + 30 * n) for n in range(7)))
    [tube] = tubes.find(cells, True)
    parts = tubes.segments(tube, SIZES, COUNTS)
    assert 2 <= len(parts) <= 7
    assert all(a.z[1] == b.z[0] for a, b in zip(parts, parts[1:]))
    widths = [p.x[1] - p.x[0] for p in parts]
    assert widths == sorted(widths)


def test_other_pieces_end_at_the_tube():
    segment = tubes.Segment((10, 20), (10, 20), (5, 50))
    box = (0, 12, 0), (30, 15, 60), None, 0
    wedge = (12, 12, 0), (16, 14, 60), (2, 1, 1), 0
    far = (0, 0, 0), (5, 5, 5), None, 0
    kept = tubes.without([box, wedge, far], [segment])
    volume = lambda p: np.prod(np.subtract(p[1], p[0]))
    assert sum(volume(p) for p in kept if not p[2]) == 30 * 3 * 60 - 10 * 3 * 45 + 125
    assert {(p[0][2], p[1][2]) for p in kept if p[2]} == {(0, 5), (50, 60)}
