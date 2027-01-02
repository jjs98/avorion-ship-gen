"""Turret bases get the sizes of turrets, and point defence and lasers get places."""

import pytest

from avogen.build import mounts, turrets
from avogen.build.blocks import TURRET_BASE
from avogen.build.blocks import check_ship
from avogen.interior.layout import InteriorOptions
from avogen.interior.targets import Targets, build_with_targets
from avogen.shipfile import Block, Ship


def block(lower, upper, kind=1, color="ff808080", parent=0, number=0, look=1, up=3):
    return Block(number, parent, tuple(map(float, lower)), tuple(map(float, upper)), kind, 0,
                 look, up, color)


def slab(*more, half=(6, 2, 15)):
    x, y, z = half
    blocks = [block((-x, -y, -z), (x, y, z), parent=-1), *more]
    for number, b in enumerate(blocks):
        b.id = number
    return Ship(blocks)


def base(at, edge, up=1):
    """A turret base that stands on the slab."""
    x, z = at
    low, high = sorted((2 * up, 2.3 * up))
    return block((x - edge / 2, low, z - edge / 2), (x + edge / 2, high, z + edge / 2), TURRET_BASE)


def bases(ship, role=None):
    return [b for b in ship.blocks
            if b.type == TURRET_BASE and (role is None or b.mount == role)]


def edges(ship, role=None):
    return sorted(round(b.size[0], 6) for b in bases(ship, role))


@pytest.mark.parametrize("edge, size", [
    (0.6, 0.5), (0.9, 1), (1.5, 1.5), (1.75, 2), (2.4, 2.5), (3.1, 3), (3.4, 3.5), (6, 4)])
def test_a_base_gets_the_size_of_a_turret(edge, size):
    ship = mounts.fit(slab(base((0, 0), edge)), extra=False)
    found, = bases(ship)
    assert found.size[0] == pytest.approx(size) and found.size[2] == pytest.approx(size)
    assert found.lower[0] == pytest.approx(-size / 2)
    assert check_ship(ship) == []


def test_bases_above_and_below_are_equal():
    ship = mounts.fit(slab(base((0, 1), 0.8), base((0, 0), 1.75, up=-1)), extra=False)
    assert edges(ship) == [2, 2]
    # far apart they are different turrets
    ship = mounts.fit(slab(base((0, 10), 0.8), base((0, -5), 1.75, up=-1)), extra=False)
    assert edges(ship) == [1, 2]


def test_a_pair_stays_a_mirror_image():
    ship = mounts.fit(slab(base((4, 3), 1.2), base((-4, 3), 1.2)), extra=False)
    left, right = sorted(bases(ship), key=lambda b: b.lower[0])
    assert left.lower[0] == pytest.approx(-right.upper[0]) and left.lower[2] == right.lower[2]
    assert edges(ship) == [1, 1]


def test_a_base_on_a_narrow_ridge_gets_hull_below_it():
    ridge = block((-0.4, 2, -8), (0.4, 3.5, 8))
    top = block((-0.4, 3.5, -0.4), (0.4, 3.6, 0.4), TURRET_BASE)
    ship = mounts.fit(slab(ridge, top, base((0, 0), 2, up=-1)), extra=False)
    assert edges(ship) == [2, 2] and check_ship(ship) == []


def test_places_for_point_defence_and_lasers():
    ship = mounts.fit(slab())
    assert edges(ship, mounts.DEFENCE) == [0.5] * 4 and edges(ship, mounts.LASER) == [1, 1]
    up = [b for b in bases(ship, mounts.DEFENCE) if b.upper[1] == pytest.approx(2)]
    down = [b for b in bases(ship, mounts.DEFENCE) if b.lower[1] == pytest.approx(-2)]
    assert len(up) == len(down) == 2
    assert check_ship(ship) == []
    assert edges(mounts.fit(slab(half=(9, 3, 30))), mounts.LASER) == [2, 2]


@pytest.mark.parametrize("half, main, laser", [(15, 0.5, 0.5), (30, 1, 1), (60, 2, 2)])
def test_turrets_stay_small_on_a_giant_ship(half, main, laser):
    ship = mounts.fit(slab(base((0, 0), 3.4), half=(9, 2, half)), giant=True)
    assert edges(ship, "") == [main] and edges(ship, mounts.LASER) == [laser] * 2
    assert edges(ship, mounts.DEFENCE) == [0.5] * 4
    assert check_ship(ship) == []


def test_without_a_place_the_ship_stays_as_it_is():
    plain = slab()
    assert mounts.fit(plain, extra=False) is plain
    thin = slab(half=(0.1, 0.1, 15))
    assert mounts.fit(thin) is thin


def test_a_base_behind_a_wall_moves_out_of_its_shadow():
    wall = block((-2, 2, 2), (0.2, 5, 3))
    ship = mounts.fit(slab(wall, base((0.6, 0), 1)), extra=False)
    assert mounts.blind(ship) == [] and len(bases(ship)) == 1
    assert check_ship(ship) == []


def test_bases_with_hull_ahead_are_named():
    wall = block((-6, 2, 2), (6, 5, 3))
    (x, y, z), = mounts.blind(slab(wall, base((0, 0), 1)))
    assert (x, z) == (0, 0) and y == pytest.approx(2.3)
    # behind it or far below its line of fire a wall does no harm
    assert mounts.blind(slab(wall, base((0, 8), 1))) == []
    assert mounts.blind(slab(block((-6, 2, 10), (6, 3, 11)), base((0, -8), 1))) == []
    # places that are added have a free view
    ship = mounts.fit(slab(wall))
    assert len(bases(ship)) == 6 and mounts.blind(ship) == []


def test_windows_are_not_built_over():
    glass = [block((-6, 2, -15), (6, 2.2, 15), 170)]
    ship = mounts.fit(slab(*glass))
    assert sum(b.type == 170 for b in ship.blocks) == 1
    assert all(b.lower[1] == pytest.approx(-2) for b in bases(ship))


@pytest.mark.parametrize("kind, laser", [("quad", "laser"), ("mining", "mining")])
def test_the_designs_go_by_what_the_base_is_for(kind, laser):
    ship = turrets.equip(mounts.fit(slab(base((0, 0), 2))), kind)
    role = {b.id: b.mount for b in ship.blocks}
    paint = turrets.paint_of(ship)
    wanted = {"": kind, "laser": laser, "defence": "defence"}
    assert len(ship.turrets) == 7
    for turret in ship.turrets:
        assert turret.barrel == turrets.design(wanted[role[turret.block]], turret.size, paint).barrel


def test_bases_do_not_grow_with_the_targets():
    result = build_with_targets(
        slab(base((0, 0), 2), half=(4, 2, 9)), InteriorOptions(), Targets(min_slots=5), fitted=mounts.fit)
    assert result.scale > 1.05 and all(c.met for c in result.checks)
    assert set(edges(result.result.ship)) <= set(mounts.SIZES)
    assert edges(result.result.ship, mounts.DEFENCE) == [0.5] * 4


def test_a_turret_behind_another_is_named():
    (x, y, z), = mounts.shadowed(slab(base((0, 0), 1), base((0, 3), 1)))
    assert (x, z) == (0, 0) and y == pytest.approx(2.3)
    # side by side, and far enough to the side
    assert mounts.shadowed(slab(base((0, 0), 1), base((1.5, 0), 1))) == []
    assert mounts.shadowed(slab(base((0, 0), 1), base((1.5, 4), 1))) == []
    # on opposite sides
    assert mounts.shadowed(slab(base((0, 0), 1, up=-1), base((0, 3), 1))) == []
    # raised above the one ahead
    pedestal = block((-1, 2, -1), (1, 3, 1))
    raised = block((-0.5, 3, -0.5), (0.5, 3.3, 0.5), TURRET_BASE)
    assert mounts.shadowed(slab(pedestal, raised, base((0, 3), 1))) == []


@pytest.mark.parametrize("half, own", [
    ((1, 2, 15), [(0, 3)]), ((1, 2, 15), [(0, 3), (0, -8)]), ((1.5, 2, 6), []),
    ((2, 2, 8), [(0, 8)])])
def test_added_turrets_stand_in_no_line_of_fire(half, own):
    turrets_of_own = [block((x - 1, half[1], z - 1), (x + 1, half[1] + 0.3, z + 1), TURRET_BASE)
                      for x, z in own]
    ship = mounts.fit(slab(*turrets_of_own, half=half))
    assert len(bases(ship)) > len(own) and mounts.shadowed(ship) == []
    assert check_ship(ship) == []
