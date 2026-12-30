import numpy as np
import pytest

from avogen.blockshapes import block_vertices
from avogen.build import ball, cockpit, hull
from avogen.build.solver import HULL_TYPES
from avogen.interior.layout import build_interior
from avogen.interior.options import InteriorOptions
from avogen.shipfile import Block


def box(lower, upper, kind="Box"):
    return Block(0, -1, tuple(map(float, lower)), tuple(map(float, upper)),
                 HULL_TYPES[kind], 0, 1, 3, "ff6c7d89")


def linked(blocks):
    return hull.link(blocks, [(b.lower, b.upper, block_vertices(b)) for b in blocks])


def raster(cabin):
    """The half from x = 0 of a cabin between two wings on arms."""
    x, y, z = np.meshgrid(*(np.arange(n) + 0.5 - m for n, m in ((100, 0), (160, 80), (160, 80))),
                          indexing="ij")
    arm = (np.abs(y) < 10) & (np.abs(z) < 8) & (x < 95)
    return cabin(x, y, z) | arm | (x > 90)


def test_only_a_round_cabin_is_a_ball():
    centre, radii = ball.find(raster(lambda x, y, z: x**2 + y**2 + z**2 < 40**2))
    assert centre == pytest.approx((0, 80, 80), abs=1)
    assert radii == pytest.approx((40, 40, 40), abs=2)
    assert ball.find(raster(lambda x, y, z: (x < 40) & (abs(y) < 40) & (abs(z) < 40))) is None
    # a drum is only round from the front
    assert ball.find(raster(lambda x, y, z: (x**2 + y**2 < 40**2) & (abs(z) < 40))) is None


def test_a_ball_replaces_the_cabin_but_not_the_arms():
    cabin = [box((-5, -5, -5), (5, 5, 5)), box((-5, 5, -5), (5, 5.8, 5), "Edge")]
    arms = [box((5, -2, -2), (12, 2, 2)), box((-12, -2, -2), (-5, 2, 2))]
    made, fields = ball.build(cabin + arms, 0, (0, 0, 0), (5.5, 5.5, 5.5))
    assert fields == 0 and hull.check_ship(linked(made)) == []
    assert max(b.upper[0] for b in made) == 12
    middle = [b for b in made if b.upper[0] < 4.1 and b.lower[0] > -4.1]
    volume = sum(np.prod(b.size) * {"Box": 1, "Edge": 1 / 2, "Corner": 1 / 6,
                                    "InnerCorner": 5 / 6}[name]
                 for b in middle for name, kind in HULL_TYPES.items() if kind == b.type)
    # a ball without its caps at the front, the stern and the arms
    cap = np.pi * (1 - ball.FAR) ** 2 * (2 + ball.FAR) / 3
    assert volume == pytest.approx((4 / 3 * np.pi - 4 * cap) * 5.5**3, rel=0.05)

    made, fields = cockpit.dome(made, 0, (0, 0, 5), 3.3, "ff1e1e1e", True)
    assert hull.check_ship(linked(made)) == [] and fields


def test_a_cabin_without_slim_arms_stays():
    blocks = [box((-12, -5, -5), (12, 5, 5))]
    assert ball.build(blocks, 0, (0, 0, 0), (5.5, 5.5, 5.5)) == (blocks, 0)


def test_an_engine_does_not_cut_the_slanted_corners_of_a_ball():
    cabin = [box((-5, -5, -5), (5, 5, 5)), box((5, -2, -2), (12, 2, 2)),
             box((-12, -2, -2), (-5, 2, 2))]
    made, _ = ball.build(cabin, 0, (0, 0, 0), (5.5, 5.5, 5.5))
    corners = {(b.lower, b.upper) for b in made if b.type == HULL_TYPES["InnerCorner"]}
    assert len(corners) == 8 * 3
    ship = build_interior(linked(made), InteriorOptions()).ship
    assert any(b.type == 3 for b in ship.blocks)
    sizes = sorted(np.round(np.subtract(*c[::-1]), 3).tolist() for c in corners)
    left = [b for b in ship.blocks if b.type in (102, 106)]
    assert sorted(np.round(b.size, 3).tolist() for b in left) == sizes
