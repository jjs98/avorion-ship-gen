import itertools

import numpy as np
import pytest

from avogen.blockshapes import block_vertices
from avogen.build.hull import check_ship, link
from avogen.interior.lights import Light, build, tint
from avogen.shipfile import Block

LIGHT, FRAME = "ff56aeff", "ff202020"


def connected(blocks):
    """With an engine in front, as in a ship."""
    lower, upper = (pick([getattr(b, side) for b in blocks], 0)
                    for pick, side in ((np.min, "lower"), (np.max, "upper")))
    front = max(b.upper[2] for b in blocks)
    engine = Block(0, -1, (*map(float, lower[:2]), front), (*map(float, upper[:2]), front + 2.0),
                   3, 1, 1, 3, FRAME)
    blocks = [engine, *blocks]
    return link(blocks, [(b.lower, b.upper, block_vertices(b)) for b in blocks])


def test_a_strip_is_divided_like_windows():
    blocks = build(Light("strip", LIGHT, 0, 1, [(-3, 3, -1, -1, 0)]), FRAME, 1)
    assert check_ship(connected(blocks)) == []
    lit = sorted((b for b in blocks if b.type == 150), key=lambda b: b.lower)
    struts = [b for b in blocks if b.type == 1]
    assert len(lit) == 5 and len(struts) == 6
    assert {b.lower[2] for b in struts} == {-1} and {b.lower[2] for b in lit} == {-0.92}
    assert max(b.size[0] for b in lit) == pytest.approx(min(b.size[0] for b in lit), rel=0.06)


def test_a_curved_strip_is_whole():
    parts = [(-3, -1, -0.6, -1, 0), (-1, 1, -1, -1, 0), (1, 3, -1, -0.6, 0)]
    blocks = build(Light("strip", LIGHT, 0, 1, parts), FRAME, 1)
    assert check_ship(connected(blocks)) == []
    slopes = [b for b in blocks if b.type == 151]
    assert slopes and all(abs(b.lower[0] + b.upper[0]) > 2 for b in slopes)


def test_a_short_strip_has_no_struts():
    blocks = build(Light("strip", LIGHT, 0, 1, [(0, 1, -1, -1, 0)]), FRAME, 1)
    assert [(b.type, b.lower, b.upper) for b in blocks] == [(150, (0, 0, -1), (1, 1, 0))]


@pytest.mark.parametrize("around", [{}, dict.fromkeys(
    itertools.product((False, True), repeat=2), "ff808080")])
def test_a_nozzle_is_an_octagon_in_a_ring_with_a_cross(around):
    light = Light("nozzle", LIGHT, -1, 1, [(-1.5, 1.5, -1, -1, 0)], 0.58, around)
    blocks = build(light, FRAME, 1)
    assert check_ship(connected(blocks)) == []
    lit = [b for b in blocks if b.type in (150, 151)]
    assert sum(b.type == 151 for b in lit) == 4
    points = np.array([p for b in lit for p in block_vertices(b)])
    assert (np.abs(points[:, 0]) < 1.5 - 0.1).all() and (np.abs(points[:, 1]) < 1 - 0.1).all()
    # the middle belongs to the hub, and corners are full only with hull around
    assert any(b.type == 1 and b.lower[0] < 0 < b.upper[0] and b.lower[1] < 0 < b.upper[1]
               for b in blocks)
    corner = any(p[:2] == (1.5, 1) for b in blocks for p in block_vertices(b))
    assert corner == bool(around)


def rgb(color):
    return [int(color[i:i + 2], 16) for i in (2, 4, 6)]


def test_the_light_has_the_colour_of_the_material():
    iron, trinium = rgb(tint(0)), rgb(tint(3))
    assert iron[0] > iron[1] > iron[2] and trinium[2] > trinium[1] > trinium[0]
    # the light in the picture shifts only a pale material, and nothing is glaring
    assert tint(1, "ff0e5bff") != tint(1)
    trinium_orange = rgb(tint(3, "ffff8000"))
    assert trinium_orange[2] > trinium_orange[0]
    for material in range(7):
        color = rgb(tint(material, "ff0e5bff"))
        assert max(color) <= 230 and min(color) >= 30
