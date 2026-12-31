import itertools

import numpy as np
import pytest

from avogen.blockshapes import block_vertices, shape_of
from avogen.build.blocks import check_ship, link
from avogen.interior.lights import STYLES, Light, build, styled, tint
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
    struts = [b for b in blocks if b.type == 2]  # without windows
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


@pytest.mark.parametrize("style", sorted(set(STYLES)))
@pytest.mark.parametrize("around", [{}, dict.fromkeys(
    itertools.product((False, True), repeat=2), "ff808080")])
def test_a_nozzle_looks_round(style, around):
    light = Light("nozzle", LIGHT, -1, 1, [(-1.5, 1.5, -1, -1, 0)], around, style=style)
    blocks = build(light, FRAME, 1)
    assert check_ship(connected(blocks)) == [] and len(blocks) <= 60
    # everything is covered once, but for the corners without hull around
    volumes = [np.prod(b.size) * (0.5 if shape_of(b.type) == "Edge" else 1) for b in blocks]
    lit = [b for b in blocks if b.type in (150, 151)]
    points = np.array([p for b in lit for p in block_vertices(b)])
    assert (np.abs(points[:, 0]) < 1.5 - 0.1).all() and (np.abs(points[:, 1]) < 1 - 0.1).all()
    # the outline of the light lies close to an ellipse
    half = np.abs(points[:, :2]).max(0)
    assert (np.hypot(*(points[:, :2] / half).T) < 1.05).all()
    middle = next(b for b in blocks if all(b.lower[a] < 0 < b.upper[a] for a in (0, 1)))
    assert {b.type for b in blocks} <= {2, 100, 150, 151}  # no hull with windows
    assert middle.type == 150  # the flames come from there
    corner = any(p[:2] == (1.5, 1) for b in blocks for p in block_vertices(b))
    assert corner == bool(around)
    if around:
        shift = 0.08 * 2 * sum(v for v, b in zip(volumes, blocks) if b in lit) / 0.84
        assert sum(volumes) == pytest.approx(3 * 2 * 1 - shift, rel=1e-3)


def test_nozzles_of_one_size_look_alike_and_others_differ():
    nozzle = lambda x, half: Light("nozzle", None, -half, half, [(x - half, x + half, -1, -1, 0)])
    lights = [nozzle(-5, 1), nozzle(0, 3), nozzle(5, 1.05)]
    looks = set()
    for seed in range(len(STYLES)):
        left, middle, right = (light.style for light in styled(lights, seed))
        assert left == right != middle
        looks.add(middle)
    assert looks == set(STYLES)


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
