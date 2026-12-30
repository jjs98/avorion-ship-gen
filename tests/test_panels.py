import numpy as np
import pytest

from avogen.blockshapes import block_vertices
from avogen.build import cockpit, colors, hull, panels
from avogen.build.solver import HULL_TYPES
from avogen.shipfile import Block

GREY, BLACK = "ff6c7d89", "ff0c0c0c"


def box(lower, upper, color=GREY):
    return Block(0, -1, tuple(map(float, lower)), tuple(map(float, upper)),
                 HULL_TYPES["Box"], 0, 1, 3, color)


def linked(blocks):
    return hull.link(blocks, [(b.lower, b.upper, block_vertices(b)) for b in blocks])


def area(pieces):
    return sum((b - a) * (d - c) / (2 if corner else 1) for a, b, c, d, corner in pieces)


def test_prisms_fill_a_polygon():
    turned = np.array([(0, 0), (6, 1), (8, 5), (1, 4)], float)
    x, y = turned.T
    size = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
    assert area(panels.prisms([turned], 0.01)) == pytest.approx(size, rel=0.01)
    square = np.array([(0, 0), (4, 0), (4, 4), (0, 4)], float)
    assert len(panels.prisms([square], 0.01)) == 1
    assert area(panels.prisms([square, square / 2 + 1], 0.01)) == pytest.approx(12)


def fighter():
    """A body between two thin wings with a hub outside, and what pictures show of the wings:
    grey with a black triangle above and one below."""
    blocks = [box((-6, -1, -1), (6, 1, 1)), box((6, -8, -6), (6.6, 8, 6)),
              box((-6.6, -8, -6), (-6, 8, 6)), box((6.6, -1, -1), (7, 1, 1)),
              box((-7, -1, -1), (-6.6, 1, 1))]
    y, z = np.meshgrid(np.arange(-7.95, 8, 0.1), np.arange(-5.95, 6, 0.1), indexing="ij")
    y, z = y.ravel(), z.ravel()
    dark = (np.abs(y) > 0.7) & (np.abs(y) < 7) & (np.abs(z) < 0.7 * np.abs(y))
    points = np.stack([np.full(len(y), 6.6), y, z], 1)
    colours = np.where(dark[:, None], (12, 12, 12), (108, 125, 137)).astype(float)
    return blocks, (points, np.tile((1.0, 0, 0), (len(y), 1)), colours, np.ones(len(y)))


def test_struts_on_a_wing_are_straight_and_on_both_faces():
    blocks, dense = fighter()
    made, fields = panels.build(blocks, 0, dense, 0.03)
    ship = linked(made)
    assert hull.check_ship(ship) == []
    dark = made[len(made) - fields:]
    assert {b.color for b in dark} == {BLACK}
    assert any(b.type == HULL_TYPES["Edge"] for b in dark)
    size = {b.lower[0]: 0.0 for b in dark}
    for b in dark:
        size[b.lower[0]] += b.size[1] * b.size[2] / (2 if b.type == HULL_TYPES["Edge"] else 1)
    assert len(size) == 4  # outside and inside, left and right
    # two triangles without their tips, less what the hub covers
    for found in size.values():
        assert found == pytest.approx(2 * 0.7 * (7**2 - 0.7**2), rel=0.06)


def test_a_side_of_one_colour_stays_as_it_is():
    blocks, (points, normals, colours, weights) = fighter()
    colours[:] = 100
    assert panels.build(blocks, 0, (points, normals, colours, weights), 0.03) == (blocks, 0)


def test_a_round_window_is_found_and_built():
    y, x = np.mgrid[:200, :200]
    away = np.hypot(x - 100, y - 90)
    image = np.full((200, 200, 3), 120.0)
    image[(away < 30) & (np.abs(x - 100) > 1)] = 30
    mask = np.hypot(x - 100, y - 100) < 80
    (at_x, at_y, radius), colour = colors._round_window(image, mask)
    assert (at_x, at_y, radius) == pytest.approx((100, 90, 30), abs=2)
    assert colour == (30, 30, 30)
    image[:] = 120
    assert colors._round_window(image, mask) is None

    # with a colour field in its way
    body = [box((-5, -5, -5), (5, 5, 5)), box((-1, -4.5, 5), (1, -1, 5.03), BLACK)]
    made, fields = cockpit.dome(body, 1, (0, 0, 5), 3.0, "ff1e1e1e")
    assert hull.check_ship(linked(made)) == []
    glass = [b for b in made if b.type in cockpit.GLASS.values()]
    assert len(glass) == fields - 1 and min(b.lower[2] for b in glass) > 5


def test_stairs_at_the_edge_of_a_wing_become_straight():
    blocks, dense = fighter()
    wings = []
    for side in (6, -6.6):  # narrower towards the top, in steps
        wings += [box((side, -8 + k, -6 + k / 8), (side + 0.6, -7 + k, 6 - k / 8))
                  for k in range(16)]
    made, fields = panels.build([blocks[0], *wings, *blocks[3:]], 0, dense, 0.03)
    assert hull.check_ship(linked(made)) == []
    wing = [b for b in made[:len(made) - fields] if b.lower[0] == 6 and b.upper[0] == 6.6]
    slopes = [b for b in wing if b.type == HULL_TYPES["Edge"]]
    # all slopes at the front lie on one line, and so do those at the back
    for side in (1, -1):
        steep = {round(b.size[1] / b.size[2], 3) for b in slopes if side * b.lower[2] > 0}
        assert len(steep) == 1
    assert sum(b.size[1] for b in slopes) == pytest.approx(2 * 16)


@pytest.mark.parametrize("size, gone", [(1, True), (8, False)])
def test_small_dark_shades_are_shadows(size, gone):
    blocks, dense = fighter()
    shade = box((-size / 2, 1, -1), (size / 2, 1.03, 1), "ff222527")
    if not gone:
        blocks[0] = box(blocks[0].lower, blocks[0].upper, "ff222527")
    made, _ = panels.build([*blocks, shade], 1, dense, 0.03)
    assert ("ff222527" not in {b.color for b in made}) == gone


def test_halved_triangles_keep_their_slope_and_their_area():
    pieces = panels.roomy([(0, 8, 0, 4, (1, 1)), (8, 9, 0, 4, None)], 2)
    area = sum((u1 - u0) * (v1 - v0) / (2 if corner else 1) for u0, u1, v0, v1, corner in pieces)
    assert area == pytest.approx(8 * 4 / 2 + 4)
    wedges = [p for p in pieces if p[4]]
    assert len(wedges) == 4 and all(p[4] == (1, 1) for p in wedges)
    # all of them end on the line from (8, 0) to (0, 4)
    assert all(p[0] / 8 + p[3] / 4 == p[1] / 8 + p[2] / 4 == 1 for p in wedges)
