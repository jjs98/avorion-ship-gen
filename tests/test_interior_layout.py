"""Armour and interior of a finished hull."""

import functools
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from avogen.blockshapes import block_vertices, shape_of
from avogen.build.blocks import MAX_BLOCKS, check_ship, link
from avogen.interior import layout
from avogen.interior.layout import _LEVELS, Analysis, _Cube, _Hull, _Packing, _rest, _stern, brighten, build_interior
from avogen.interior.lights import tint
from avogen.interior.options import ALWAYS, CLASSES, LABELS, InteriorOptions
from avogen.model.parts import Model, circle
from avogen.shipfile import Block, Ship, read_ship, write_ship

RED, GREY, BLUE = "ffc03020", "ff808080", "ff2040fa"
ARMOR_TYPES = {8, 104, 105, 106, 107, 110, 111, 113}
FUNCTIONAL = {3, 5, 6, 7, 10, 14, 15, 17, 18, 19, 20, 50, 51, 52, 53, 54, 55, 56, 57, 58}
STEP = 0.2


def ship_of(*specs):
    blocks = [
        Block(0, -1, tuple(map(float, lower)), tuple(map(float, upper)), type_id, 0, look, up, color)
        for type_id, lower, upper, color, look, up in specs
    ]
    return link(blocks, [(b.lower, b.upper, block_vertices(b)) for b in blocks])


def box(lower, upper, color=GREY, type_id=1):
    return type_id, lower, upper, color, 1, 3


def nose():
    """A wedge in front of the body whose full face lies on it."""
    for look, up in ((l, u) for l in range(6) for u in range(6) if l // 2 != u // 2):
        wedge = Block(0, -1, (-4, -3, 12), (4, 3, 16), 100, 0, look, up, RED)
        if sum(v[2] == 12 for v in block_vertices(wedge)) == 4:
            return 100, wedge.lower, wedge.upper, RED, look, up


def hull_specs():
    return [box((-4, -3, -12), (4, 3, 0)), box((-4, -3, 0), (4, 3, 12), RED), nose()]


SYMMETRIC = ship_of(*hull_specs())
# with a cockpit on one side and a thin colour field on top
SHIP = ship_of(*hull_specs(), box((4, 0, 2), (6, 1.5, 6), BLUE), box((-1, 3, -4), (1, 3.25, 4), BLUE))


@functools.cache
def built(ship_class="warship", armor=None, material=1, extras=(), symmetric=False):
    options = InteriorOptions(
        ship_class=ship_class, armor=armor, material=material, extras=frozenset(extras))
    return build_interior(SYMMETRIC if symmetric else SHIP, options)


def raster(ship):
    """(occupied, colour) at the centres of a fine point grid."""
    axes = [np.arange(low + STEP / 2, high, STEP) for low, high in ((-5, 7), (-4, 4), (-13, 17))]
    occupied = np.zeros([len(a) for a in axes], bool)
    colour = np.zeros(occupied.shape, object)
    for b in ship.blocks:
        index = [np.flatnonzero((a > low) & (a < high)) for a, low, high in zip(axes, b.lower, b.upper)]
        inside = np.ones([len(i) for i in index], bool)
        if shape_of(b.type) != "Box":
            points = np.stack(np.meshgrid(*(a[i] for a, i in zip(axes, index)), indexing="ij"), -1)
            planes = ConvexHull(np.array(block_vertices(b))).equations
            inside = (points @ planes[:, :3].T + planes[:, 3] <= 1e-9).all(-1)
        region = np.ix_(*index)
        occupied[region] |= inside
        colour[region] = np.where(inside, b.color, colour[region])
    return occupied, colour


def surface(occupied):
    padded = np.pad(occupied, 1)
    hidden = np.ones_like(occupied)
    for axis in range(3):
        for shift in (1, -1):
            hidden &= np.roll(padded, shift, axis)[1:-1, 1:-1, 1:-1]
    return occupied & ~hidden


def functional(ship):
    return [b for b in ship.blocks if b.type in FUNCTIONAL]


def volume(blocks):
    return sum(float(np.prod(b.size)) for b in blocks)


def test_switched_off_leaves_the_hull_alone():
    result = build_interior(SHIP, InteriorOptions(enabled=False))
    assert result.ship == layout._bare(SHIP).ship and result.placed == {} and result.values.mass > 0


@pytest.mark.parametrize("ship_class", list(CLASSES))
def test_shape_and_visible_colours_stay(ship_class):
    result = built(ship_class)
    assert check_ship(result.ship) == []
    assert len(result.ship.blocks) <= MAX_BLOCKS
    before, colour = raster(SHIP)
    after, new_colour = raster(result.ship)
    # only the light over the engines at the stern lies a little deeper than the hull
    changed = np.argwhere(before != after)
    assert len(changed) and set(changed[:, 2]) == {np.argwhere(before)[:, 2].min()}
    seen = surface(before) & after
    seen[:, :, changed[0, 2]:changed[0, 2] + 2] = False
    wanted = np.array([brighten(c, 1) for c in colour[seen]], object)
    assert np.array_equal(new_colour[seen], wanted)


@pytest.mark.parametrize("ship_class", list(CLASSES))
def test_balance_of_energy_and_crew(ship_class):
    values = built(ship_class).values
    assert values.energy_yield >= values.energy_use * (1 + CLASSES[ship_class].reserve)
    assert values.crew_places >= values.crew_needed
    assert values.thrust > 0 and values.cargo >= 0


def test_engines_look_back_into_empty_space():
    result = built("fighter")
    assert [e for e in engines_of(result) if not standing_behind(result.ship, e)]
    assert all((b.look, b.up) == (1, 3) for b in result.ship.blocks if b.type in (3, 7))


def test_gyros_turn_about_all_three_axes():
    looks = {b.look // 2 for b in built("warship").ship.blocks if b.type == 14}
    assert looks == {0, 1, 2}


def larger(factor):
    return replace(SYMMETRIC, blocks=[
        replace(b, lower=tuple(v * factor for v in b.lower), upper=tuple(v * factor for v in b.upper))
        for b in SYMMETRIC.blocks])


def turning(result):
    return min(result.values.yaw, result.values.pitch)


@pytest.mark.parametrize("ship_class", list(CLASSES))
def test_a_slow_ship_gets_more_gyros(ship_class):
    ship, options = larger(3), InteriorOptions(ship_class=ship_class)
    plain = layout._build(ship, options, Analysis())
    nimble = build_interior(ship, options)
    assert turning(plain) < 2 * np.pi / 12
    assert turning(nimble) > min(1.3 * turning(plain), 2 * np.pi / 12)
    for name in ("acceleration", "brake"):
        assert getattr(nimble.values, name) >= 0.6 * min(plain.values.acceleration, plain.values.brake)
    assert check_ship(nimble.ship) == []
    assert bool({layout._THIN_ARMOR, layout._NO_ARMOR} & {*nimble.notes}) == (
        armour_volume(nimble.ship) < 0.9 * armour_volume(plain.ship))


@pytest.mark.parametrize("amounts", [{"Gyro": "less"}, {"Engine": "more"}])
def test_the_choice_of_the_user_comes_before_turning(amounts):
    ship, options = larger(3), InteriorOptions(amounts=amounts)
    assert build_interior(ship, options).placed == layout._build(ship, options, Analysis()).placed


def test_chosen_armour_stays():
    result = build_interior(larger(3), InteriorOptions(armor="medium"))
    assert layout._THIN_ARMOR not in result.notes
    assert armour_volume(result.ship) == pytest.approx(
        armour_volume(layout._build(larger(3), InteriorOptions(armor="medium"), Analysis()).ship), rel=0.05)


def test_the_centre_of_mass_stays_near_the_middle():
    ship = built("warship").ship
    weights = [float(np.prod(b.size)) for b in ship.blocks]
    com = sum(w * (b.lower[0] + b.upper[0]) / 2 for w, b in zip(weights, ship.blocks)) / sum(weights)
    assert abs(com) <= 0.05 * 28


def test_a_symmetric_hull_gets_a_symmetric_interior():
    ship = built("warship", symmetric=True).ship

    def key(b, sign):
        x = sorted((round(sign * b.lower[0], 4) + 0, round(sign * b.upper[0], 4) + 0))
        return (b.type, *x, *(round(v, 4) for v in (*b.lower[1:], *b.upper[1:])))

    blocks = [b for b in ship.blocks if b.type != 100 and b.type != 104 and b.type != 14]
    assert sorted(key(b, 1) for b in blocks) == sorted(key(b, -1) for b in blocks)


LEVELS = ("none", "low", "medium", "high")
# a thick box with a flat stern, and a flat one
BLOCK = ship_of(box((-5, -4, -12), (5, 4, 0)), box((-5, -4, 0), (5, 4, 12), RED))
FLAT = ship_of(box((-6, -1, -14), (6, 1, 14)))


def armour_volume(ship):
    return volume([b for b in ship.blocks if b.type in ARMOR_TYPES])


@pytest.mark.parametrize("ship", [SHIP, BLOCK, FLAT], ids=["ship", "block", "flat"])
def test_armour_levels_add_armour_and_leave_room(ship):
    results = [build_interior(ship, InteriorOptions(armor=level)) for level in LEVELS]
    armour = [armour_volume(r.ship) for r in results]
    assert armour[0] == 0
    assert armour[2] > 1.15 * armour[1] > 0 and armour[3] > 1.15 * armour[2]
    for result, share in zip(results[1:], (0.75, 0.6, 0.45)):
        assert result.interior >= share * results[0].interior


@pytest.mark.parametrize("level", LEVELS[1:])
def test_only_the_outer_layer_is_armour(level):
    ship = build_interior(BLOCK, InteriorOptions(armor=level)).ship
    reach = {"low": 0.007, "medium": 0.015, "high": 0.03}[level] * 24 + 0.35
    for b in ship.blocks:
        if b.type in ARMOR_TYPES:
            # some point of every armour block is that close to the outside
            assert min(*(b.lower[a] - low for a, low in enumerate((-5, -4, -12))),
                       *(high - b.upper[a] for a, high in enumerate((5, 4, 12)))) <= reach, b


@pytest.mark.parametrize("ship_class", list(CLASSES))
@pytest.mark.parametrize("ship", [SHIP, BLOCK], ids=["ship", "block"])
def test_the_interior_is_filled_with_components(ship, ship_class):
    result = build_interior(ship, InteriorOptions(ship_class=ship_class))
    assert result.filled >= 0.85
    assert check_ship(result.ship) == []


@pytest.mark.parametrize("ship_class", list(CLASSES))
def test_engines_fill_a_quarter_of_the_stern(ship_class):
    result = build_interior(BLOCK, InteriorOptions(ship_class=ship_class))
    shown = sum(b.size[0] * b.size[1] for b in result.ship.blocks if b.type == 3 and b.lower[2] < -11.5)
    assert shown >= 0.25 * 10 * 8
    assert result.stern == pytest.approx(shown / 80, abs=0.01)


def nacelles():
    """A body between two nacelles. Each stern has small steps and a second colour, the body's
    in the middle of its face, a nacelle's around a deep mouth."""
    specs = [box((-2, -2, -8), (2, 2, 10)), box((-1, -1, -8.25), (1, 1, -8), BLUE)]
    for side in (-1, 1):
        def beam(x0, x1, y0, y1, z0, z1, color=GREY):
            low, high = sorted((side * x0, side * x1))
            return box((low, y0, z0), (high, y1, z1), color)

        specs += [
            beam(2, 5, -0.5, 0.5, -6, -2), beam(5, 9, -2, 2, -9, 8),
            # the rim around the mouth of the nacelle
            beam(5, 6, -2, 2, -10, -9, RED), beam(8, 9, -2, 2, -10, -9),
            beam(6, 8, -2, -1, -10, -9, RED), beam(6, 8, 1, 2, -10, -9),
        ]
    return ship_of(*specs)


def test_each_housing_at_the_stern_gets_one_large_engine():
    result = build_interior(nacelles(), InteriorOptions())
    assert check_ship(result.ship) == []
    engines = [b for b in result.ship.blocks if b.type == 3]
    assert rows_of(engines) <= 6
    # most of the back of each nacelle (4 x 4) and of the body (4 x 4), seen from behind
    for x, back in ((-7, -10), (0, -8.25), (7, -10)):
        face = [b for b in engines if b.lower[0] < x < b.upper[0]
                and b.lower[2] == pytest.approx(back, abs=0.3)]
        assert len(face) == 1, x
        width, height, deep = face[0].size
        # the mouth of a nacelle is 2 x 2
        assert width * height >= (8 if x == 0 else 3) and deep >= 1
    # nothing sticks out of the outline, and both sides are the same
    assert min(b.lower[2] for b in result.ship.blocks) == -10
    sides = [sorted(tuple(round(v, 3) + 0 for v in (
        sign * (b.lower[0] + b.upper[0]) / 2, *b.size, b.lower[2])) for b in engines)
        for sign in (1, -1)]
    assert sides[0] == sides[1]


def engines_of(result):
    return [b for b in result.ship.blocks if b.type == 3]


def saucer():
    """A thin disc over two slender nacelles: next to no room for cargo, many gaps."""
    specs = [box((-5, -0.5, 0), (5, 0.5, 15)), box((-3.5, -0.5, -2), (3.5, 0.5, 0)),
             box((-1, -2, -8), (1, -0.5, 4))]
    for side in (-1, 1):
        for x0, x1, y0, y1, z0, z1 in ((3, 4.5, -2, -0.5, -15, 2), (1, 3, -1.7, -1.1, -6, -3)):
            low, high = sorted((side * x0, side * x1))
            specs.append(box((low, y0, z0), (high, y1, z1)))
    return ship_of(*specs)


def rows_of(engines):
    """How many engines there are if the tiles of one count as one."""
    left, rows = list(engines), 0
    while left:
        rows, row = rows + 1, [left.pop()]
        for b in row:
            beside = [o for o in left if (o.lower[2], o.upper[2]) == (b.lower[2], b.upper[2])
                      and all(o.lower[a] <= b.upper[a] + 1e-6 and o.upper[a] >= b.lower[a] - 1e-6
                              for a in (0, 1))]
            row += beside
            left = [o for o in left if o not in beside]
    return rows


# thrust when every gap still got an engine of its own
@pytest.mark.parametrize("ship_class, before", [
    ("fighter", 9.615e7), ("freighter", 5.669e7), ("warship", 3.876e7), ("miner", 4.107e7)])
def test_few_large_engines_do_not_cost_thrust(ship_class, before):
    result = build_interior(saucer(), InteriorOptions(ship_class=ship_class))
    # gyros and dampeners got more of the room since
    assert result.values.thrust >= 0.75 * before
    assert result.values.energy_yield >= result.values.energy_use
    engines = engines_of(result)
    assert rows_of(engines) <= 16
    assert min(min(b.size) for b in engines) > 0.29


def pyramid(steps):
    """A stern that gets smaller in steps, down to a point if there are many."""
    specs, deep = [box((-7, -7, -2), (7, 7, 15))], 13 / (steps - 1)
    for i in range(1, steps):
        half = 7 - i * 7 / steps
        specs.append(box((-half, -half, -2 - i * deep), (half, half, -2 - (i - 1) * deep)))
    return ship_of(*specs)


@pytest.mark.parametrize("steps", [7, 14])
@pytest.mark.parametrize("ship_class", list(CLASSES))
def test_a_stepped_stern_gets_no_needles(steps, ship_class):
    result = build_interior(pyramid(steps), InteriorOptions(ship_class=ship_class))
    assert check_ship(result.ship) == []
    assert 0 < rows_of(engines_of(result)) <= 20
    for b in seen_from_behind(result.ship):
        assert b.size[2] <= 6.5 * min(b.size[:2]) and min(b.size[:2]) >= 0.45, b.size


def slope(lower, upper, color, *full):
    """A wedge in the box with full faces at the given (axis, coordinate)."""
    for look, up in ((l, u) for l in range(6) for u in range(6) if l // 2 != u // 2):
        points = block_vertices(Block(0, -1, lower, upper, 100, 0, look, up, color))
        if all(sum(p[axis] == value for p in points) == 4 for axis, value in full):
            return 100, lower, upper, color, look, up


def nozzles(uneven=0.0):
    """Two nacelles whose mouths are funnels of wedges and steps in several colours. The steps
    of the left one lie deeper by `uneven`."""
    specs = [box((-2, -2, -4), (2, 2, 12))]
    for side in (-1, 1):
        def at(x0, x1):
            return sorted((side * x0, side * x1))

        def beam(x0, x1, y0, y1, z0, z1, color=GREY):
            low, high = at(x0, x1)
            return box((low, y0, z0), (high, y1, z1), color)

        deep = -9 + (uneven if side < 0 else 0)
        low, high = at(5.5, 8.5)
        specs += [
            beam(2, 5, -0.5, 0.5, -3, 2), beam(5, 9, -2, 2, -8.4, 8),
            beam(5, 5.5, -2, 2, -10, -8.4, RED), beam(8.5, 9, -2, 2, -10, -8.4, RED),
            beam(5.5, 8.5, -2, -1.5, -10, -8.4, RED), beam(5.5, 8.5, 1.5, 2, -10, -8.4, RED),
            slope((low, 0.5, -9.8), (high, 1.5, -8.4), RED, (1, 1.5), (2, -8.4)),
            slope((low, -1.5, -9.8), (high, -0.5, -8.4), BLUE, (1, -1.5), (2, -8.4)),
            beam(5.5, 6.5, -0.5, 0.5, deep, -8.4), beam(6.5, 7.5, -0.5, 0.5, deep - 0.2, -8.4, RED),
            beam(7.5, 8.5, -0.5, 0.5, deep + 0.1, -8.4, BLUE),
        ]
    return ship_of(*specs)


def standing_behind(ship, engine):
    """Blocks between the stern face of the engine and empty space, but for the thin light over
    the engine with its ring and cross."""
    return [b for b in ship.blocks if b.lower[2] < engine.lower[2] - 0.5 and all(
        min(b.upper[a], engine.upper[a]) - max(b.lower[a], engine.lower[a]) > 1e-6 for a in (0, 1))]


@pytest.mark.parametrize("uneven", [0.0, 0.3])
@pytest.mark.parametrize("ship_class", ["warship", "freighter"])
def test_a_mouth_of_wedges_and_steps_gets_one_large_engine(ship_class, uneven):
    result = build_interior(nozzles(uneven), InteriorOptions(ship_class=ship_class))
    assert check_ship(result.ship) == []
    faces = {}
    for side in (-1, 1):
        found = [b for b in engines_of(result)
                 if 5 <= side * (b.lower[0] + b.upper[0]) / 2 <= 9 and b.lower[2] < -8]
        assert len(found) == 1
        width, height, _ = found[0].size
        # the mouth is 3 x 3
        assert width >= 1.5 and height >= 1.5
        assert standing_behind(result.ship, found[0]) == []
        faces[side] = (*(round(v, 4) for v in found[0].size), round(found[0].lower[2], 4))
    assert faces[-1] == faces[1]


def test_no_side_of_a_pair_is_covered_if_their_steps_differ():
    # the back of the left wing ends a little further back
    specs = [box((-2, -2, -4), (2, 2, 12)), box((2, -2, -8), (8, 2, 8)),
             box((-8, -2, -8.2), (-2, 2, 8))]
    result = build_interior(ship_of(*specs), InteriorOptions())
    back = [b for b in engines_of(result) if b.lower[2] < -7]
    assert len(back) == 2
    assert [standing_behind(result.ship, b) for b in back] == [[], []]


def test_what_an_engine_leaves_of_a_wedge_is_a_wedge_or_a_box():
    wedge = slope((-2, -2, -4), (2, 2, 0), RED, (1, -2), (2, 0))
    hull = _Hull(ship_of(wedge, box((-2, -2, 0), (2, 2, 12))), "none")
    block = next(b for b in hull.blocks if b.type == 100)
    cells = lambda lower, upper: tuple(zip(*((s.start, s.stop) for s in hull.grid.region(lower, upper))))
    whole = cells(block.lower, block.upper)

    def rest(lower, upper):
        return [(*hull.grid.bounds(part), kind) for part, kind in
                _rest(hull, block, whole, [cells(lower, upper)])]

    assert rest((-2, -2, 1), (2, 2, 3)) == [((-2, -2, -4), (2, 2, 0), 100)]
    # beside the engine the slope goes on
    assert rest((-2, -2, -4), (0, 2, 3)) == [((0, -2, -4), (2, 2, 0), 100)]
    # above it is a smaller slope, below nearly all was solid, and behind it nothing stays
    above, = rest((-2, -2, -4), (2, 0, 3))
    assert above[2] == 100 and above[0][1] == pytest.approx(0, abs=0.1)
    below = [r for r in rest((-2, -1.5, -4), (2, 2, 3))]
    assert [r[2] for r in below] == [1]


def test_nothing_stands_in_front_of_a_side_hangar_beside_the_housings():
    # glowing blocks close the bow, so the hangar has to open to the side
    specs = [box((-3, -3, -12), (3, 3, 12)), box((-3, -3, 12), (3, 3, 12.5), BLUE, 150)]
    for side in (-1, 1):
        low, high = sorted((side * 3, side * 9))
        specs += [box((low, -3, -12.4), (high, 0, 12)),
                  box((low, -3, 12), (high, 0, 12.5), BLUE, 150)]
    result = build_interior(ship_of(*specs), InteriorOptions(material=3, select={"Hangar": True}))
    assert check_ship(result.ship) == []
    hangars = [b for b in result.ship.blocks if b.type == 10]
    assert hangars and all(b.look // 2 == 2 for b in hangars)
    assert len([b for b in engines_of(result) if b.lower[2] < -11.5]) >= 3
    for hangar in hangars:
        side = 1 if hangar.lower[0] + hangar.upper[0] > 0 else -1
        for b in result.ship.blocks:
            beyond = b.lower[0] >= hangar.upper[0] - 1e-6 if side > 0 else (
                b.upper[0] <= hangar.lower[0] + 1e-6)
            across = all(min(b.upper[a], hangar.upper[a]) - max(b.lower[a], hangar.lower[a]) > 1e-6
                         for a in (1, 2))
            assert not (beyond and across), b


def test_an_engine_does_not_fill_the_step_in_front_of_a_side_door():
    # the wings end a small step before the body, but not in their upper part
    specs = [box((-6, -6, -30), (6, 6, 30))]
    for side in (-1, 1):
        low, high = sorted((side * 6, side * 20))
        specs += [box((low, -6, -29), (high, 2, 30)), box((low, 2, -30), (high, 6, 30))]
    hull = _Hull(ship_of(*specs), "none")

    def in_front_of_the_door(look):
        packing = _Packing(hull)
        cells = [hull.grid.region((x, -1, -30), (x + 2, 1, -29)) for x in (-6, 4)]
        for region in cells:
            packing.taken[region] = True
            packing.cubes.append(_Cube("Hangar", tuple(zip(*((s.start, s.stop) for s in region))),
                                       look=look))
        assert packing.engines(3000, 20) > 0
        return packing.taken[hull.grid.region((6, -1, -30), (20, 1, -29))].any()

    # a door to the front has nothing to do with it
    assert in_front_of_the_door(1) and not in_front_of_the_door(5)


def test_a_ship_without_mirror_plane_gets_an_engine_per_housing():
    ship = ship_of(box((-1, -3, -15), (9, 3, 15)), box((9, -3, -14), (15, 3, 6)))
    assert not _Hull(ship, "high").symmetric
    result = build_interior(ship, InteriorOptions())
    assert check_ship(result.ship) == []
    back = sorted((b.lower[0], b.size[0] * b.size[1]) for b in engines_of(result)
                  if b.lower[2] < -13.5)
    assert len(back) == 2
    # most of 10 x 6, and of 6 x 6 without the room beside the first
    assert back[0][1] > 40 and back[1][0] > 9 and back[1][1] > 10


def test_an_engine_that_sticks_out_counts_as_seen_from_behind():
    # the back of the body has a smaller plate on it
    ship = ship_of(box((-2, -2, -8), (2, 2, 10)), box((-1, -1, -8.25), (1, 1, -8), BLUE))
    hull = _Hull(ship, "none")
    packing = _Packing(hull)
    (x0, y0, z0), (x1, y1, _) = (tuple(hull.grid.index(a, p[a]) for a in range(3))
                                 for p in ((-2, -2, -8.25), (2, 2, 10)))
    body, deep = hull.grid.index(2, -8), hull.grid.index(2, -4)
    packing.cubes = [_Cube("Engine", ((x0, y0, z0), (x1, y1, deep)))]
    assert _stern(hull, packing) == pytest.approx(1)
    # flush with the body it is hidden behind the plate, 4 of 16
    packing.cubes = [_Cube("Engine", ((x0, y0, body), (x1, y1, deep)))]
    assert _stern(hull, packing) == pytest.approx(0.75)
    packing.cubes = [_Cube("Engine", ((x0, y0, body + 1), (x1, y1, deep)))]
    assert _stern(hull, packing) == 0


def test_turret_bases_sit_flush_on_top_and_below_in_pairs():
    result = build_interior(BLOCK, InteriorOptions(extras=frozenset({"TurretBase"})))
    bases = [b for b in result.ship.blocks if b.type == 20]
    top = [b for b in bases if b.upper[1] == 4]
    below = [b for b in bases if b.lower[1] == -4]
    assert top and below and len(top) + len(below) == len(bases)
    for side in (top, below):
        assert sorted((b.lower[0], b.lower[2]) for b in side) == sorted((-b.upper[0], b.lower[2]) for b in side)
    assert check_ship(result.ship) == []


@pytest.mark.parametrize("ship", [BLOCK, FLAT, ship_of(box((-1, -1, -3), (1, 1, 3)))], ids=["block", "flat", "small"])
def test_torpedoes_and_hangar_hold_something_or_are_left_out(ship):
    options = InteriorOptions(material=3, select={"Hangar": True, "Torpedoes": True})
    result = build_interior(ship, options)
    for names, types, value in (
            (("TorpedoStorage", "TorpedoLauncher"), (18, 19), result.values.torpedoes),
            (("Hangar",), (10,), result.values.hangar)):
        if value >= 1:
            assert any(b.type in types for b in result.ship.blocks)
        else:
            assert not any(b.type in types for b in result.ship.blocks)
            assert not any(n in result.placed for n in names)
            assert any(("Torpedo" if 19 in types else "Hangar") in note for note in result.notes)


@pytest.mark.parametrize("ship_class", list(CLASSES))
def test_every_chosen_component_is_placed_or_reported(ship_class):
    result = built(ship_class)
    for name in CLASSES[ship_class].defaults(1):
        word = LABELS[name]
        name = "TorpedoStorage" if name == "Torpedoes" else name
        assert result.placed.get(name, 0) > 0 or any(word in note for note in result.notes), name
    assert result.placed["Engine"] > 0 and result.placed["Generator"] > 0


@pytest.mark.parametrize("ship_class", ["freighter", "miner"])
def test_cargo_is_one_large_block(ship_class):
    result = build_interior(BLOCK, InteriorOptions(ship_class=ship_class))
    assert sum(b.type == 5 for b in result.ship.blocks) == 1


def test_a_flat_freighter_fills_its_cargo():
    # a stepped disc: the room falls into many pieces, most of them small
    model = Model("808080")
    model.prism("y", circle(0, 0, 25, sides=16), -1, 1)
    for i in range(1, 7):
        model.prism("y", circle(0, 0, 25 - i * 3, sides=16), i, i + 1)
    result = build_interior(model.ship(50), InteriorOptions(ship_class="freighter"))
    assert result.placed["CargoBay"] >= 0.3 * result.interior
    assert sum(b.type == 5 for b in result.ship.blocks) <= 16


def test_turret_bases_are_made_of_the_highest_material():
    hull = Ship([*BLOCK.blocks, Block(
        len(BLOCK.blocks), 0, (-1, 4, -2), (1, 4.6, 0), 20, 0, 1, 3, "ff808080")])
    options = InteriorOptions(material=0, others=(1,))
    result = build_interior(hull, options)
    assert [b.material for b in result.ship.blocks if b.type == 20] == [1]
    assert {b.material for b in result.ship.blocks if b.type in (1, 8)} == {0}
    # a part that the main material does not offer comes from the other one
    assert result.placed.get("IntegrityGenerator") and not any("unlocked" in n for n in result.notes)
    assert check_ship(result.ship) == []


def test_without_a_shield_the_interior_has_fewer_blocks():
    weak, strong = (len(build_interior(saucer(), InteriorOptions(
        ship_class="fighter", material=m)).ship.blocks) for m in (1, 2))
    assert weak < strong


def test_freighter_and_miner_carry_cargo():
    freighter, miner = built("freighter"), built("miner")
    interior = sum(freighter.placed.values())
    assert freighter.placed["CargoBay"] >= 0.45 * interior
    assert miner.placed["CargoBay"] >= 0.2 * sum(miner.placed.values())


def test_unbuildable_blocks_take_the_next_lower_material():
    result = built("warship")
    assert {b.material for b in result.ship.blocks if b.type == 15} == {0}
    assert any("Inertia dampener" in note and "Iron" in note for note in result.notes)


def test_without_a_lower_material_the_higher_one_is_named():
    assert "ShieldGenerator" not in built("warship").placed
    options = InteriorOptions(ship_class="warship", material=1, select={"ShieldGenerator": True})
    result = build_interior(SHIP, options)
    assert {b.material for b in result.ship.blocks if b.type == 50} == {2}
    assert any("Shield" in n and "Naonite" in n and "unlocked" in n for n in result.notes)


@pytest.mark.parametrize("material, armour, name", [(2, 1, "Titanium"), (4, 3, "Trinium"), (6, 5, "Ogonite")])
def test_armour_material_that_exists(material, armour, name):
    result = built("warship", material=material)
    assert {b.material for b in result.ship.blocks if b.type in ARMOR_TYPES} == {armour}
    assert any("Armor" in note and name in note for note in result.notes)


def test_colours_are_brightened_without_hue_shift():
    assert brighten("ff808080", 1) == "ff8f8f8f"
    assert brighten("ff2040fa", 1) == "ff2141ff"
    assert brighten("ff646464", 2) == "ff6c6c6c"


@pytest.mark.parametrize("specs", [
    [box((-6, 0, -12), (6, 0.25, 12))],
    [box((-0.5, -0.5, -1), (0.5, 0.5, 1))],
], ids=["plate", "tiny"])
def test_no_room_inside_is_no_error(specs):
    result = build_interior(ship_of(*specs), InteriorOptions())
    assert check_ship(result.ship) == []
    assert result.notes


def test_too_much_for_the_space_keeps_the_mandatory_parts():
    everything = ("Academy", "CloningPod", "Transporter", "Assembly", "TurretBase")
    options = InteriorOptions(
        ship_class="warship", material=4, extras=frozenset(everything),
        amounts={name: "more" for name in ("Engine", "CargoBay", "ShieldGenerator", "Quarters")},
        select={"Hangar": True, "CargoBay": True})
    result = build_interior(ship_of(box((-1.5, -1.5, -5), (1.5, 1.5, 5))), options)
    assert check_ship(result.ship) == []
    assert result.placed["Engine"] > 0 and result.placed["Generator"] > 0
    for name in (*everything, "Hangar", "CargoBay"):
        assert result.placed.get(name, 0) > 0 or any(LABELS[name] in note for note in result.notes), name


def test_a_hull_with_gaps_stays_without_interior():
    apart = ship_of(*hull_specs())
    far = apart.blocks[0]
    apart.blocks.append(Block(9, far.id, (20, 0, 0), (21, 1, 1), 1, 0, 1, 3, GREY))
    result = build_interior(apart, InteriorOptions())
    assert result.ship == layout._bare(apart).ship and result.placed == {} and result.notes


@pytest.mark.parametrize("armor", ["none", "high"])
def test_a_built_hull_gets_an_interior(armor):
    model = Model()
    model.ball((0, 0, 0), (5, 2.5, 12))
    hull = model.ship()
    result = build_interior(hull, InteriorOptions(armor=armor, material=6))
    assert check_ship(result.ship) == []
    assert result.placed["Engine"] > 0 and result.placed["Generator"] > 0


def test_brightening_two_materials_stays_within_the_colour_limit():
    shades = [f"ff{n:02x}{n:02x}{n:02x}" for n in range(20, 180, 20)]
    specs = [box((-4, -3, z), (4, 3, z + 3), shade) for z, shade in zip(range(-12, 12, 3), shades)]
    result = build_interior(ship_of(*specs), InteriorOptions(material=2))
    assert check_ship(result.ship) == []


def test_one_hangar_door_is_free_up_to_the_edge_of_the_ship():
    options = InteriorOptions(ship_class="warship", material=3, armor="low", select={"Hangar": True})
    result = build_interior(SHIP, options)
    hangars = [b for b in result.ship.blocks if b.type == 10]
    assert hangars

    for hangar in hangars:
        axis = 2 if hangar.look // 2 == 0 else 0
        assert clear_beyond(result.ship, hangar, axis, 1) or clear_beyond(result.ship, hangar, axis, -1)


def clear_beyond(ship, block, axis, direction):
    """Whether nothing is in front of this face of the block up to the edge of the ship."""
    others = [a for a in range(3) if a != axis]
    return not any(
        (b.upper[axis] > block.upper[axis] + 1e-6 if direction > 0
         else b.lower[axis] < block.lower[axis] - 1e-6)
        and all(b.lower[a] < block.upper[a] - 1e-6 and b.upper[a] > block.lower[a] + 1e-6 for a in others)
        for b in ship.blocks if b is not block)


def plain(x, y, z):
    return ship_of(box((-x / 2, -y / 2, -z / 2), (x / 2, y / 2, z / 2)))


@pytest.mark.parametrize("size", [(8, 6, 24), (20, 10, 60), (120, 60, 300)])
def test_a_hangar_with_a_free_door_next_to_engines_and_launcher(size):
    options = InteriorOptions(ship_class="warship", select={"Hangar": True}, extras=frozenset({"TurretBase"}))
    result = build_interior(plain(*size), options)
    hangars = [b for b in result.ship.blocks if b.type == 10]
    assert hangars, result.notes
    for hangar in hangars:
        axis = 2 if hangar.look // 2 == 0 else 0
        assert clear_beyond(result.ship, hangar, axis, 1) or clear_beyond(result.ship, hangar, axis, -1)
    assert any(b.type == 3 for b in result.ship.blocks)
    launchers = [b for b in result.ship.blocks if b.type == 18]
    assert launchers and all(launcher_is_free(result.ship, b) for b in launchers)
    assert check_ship(result.ship) == []


def launcher_is_free(ship, block):
    """Torpedoes leave to a side, along up x look; never to the bow or the stern."""
    unit = lambda k: np.eye(3)[k // 2] * (1 if k % 2 else -1)
    out = np.cross(unit(block.up), unit(block.look))
    axis = int(np.argmax(np.abs(out)))
    return axis != 2 and clear_beyond(ship, block, axis, int(out[axis]))


@pytest.mark.parametrize("size", [(8, 6, 24), (22, 8.8, 30), (6, 20, 30), (4, 4, 60)])
@pytest.mark.parametrize("ship_class", ["warship", "fighter"])
def test_the_integrity_field_reaches_every_block(size, ship_class):
    result = build_interior(plain(*size), InteriorOptions(
        ship_class=ship_class, select={"IntegrityGenerator": True}))
    fields = [b for b in result.ship.blocks if b.type == 53]
    reach = lambda b: ((np.add(b.lower, b.upper) / 2), 4.6875 * np.array(b.size))
    for block in result.ship.blocks:
        assert any((np.array(block.lower) < at + half).all() and (np.array(block.upper) > at - half).all()
                   for at, half in map(reach, fields)), block
    assert not any("ntegrity field" in note for note in result.notes)


def test_a_warship_turns_about_equally_fast_about_every_axis():
    values = build_interior(plain(12, 6, 30), InteriorOptions(ship_class="warship")).values
    rates = values.yaw, values.pitch, values.roll
    assert min(rates) > 0.6 and max(rates) < 1.6 * min(rates)


@pytest.mark.parametrize("ship_class", ["fighter", "warship"])
def test_a_ship_stops_within_seconds(ship_class):
    values = build_interior(plain(12, 6, 30), InteriorOptions(ship_class=ship_class)).values
    assert values.max_velocity / values.brake < 7
    assert values.energy_yield >= values.energy_use


def test_a_launcher_without_a_free_side_is_left_out_with_a_note():
    result = build_interior(SHIP, InteriorOptions(ship_class="warship"))
    launchers = [b for b in result.ship.blocks if b.type == 18]
    assert all(launcher_is_free(result.ship, b) for b in launchers)
    if not launchers:
        assert any("Torpedo" in note for note in result.notes)


def test_engines_that_cannot_be_seen_are_noted():
    # blocks that are neither hull nor light keep their place
    ship = ship_of(box((-4, -3, -12), (4, 3, 12)), box((-4, -3, -16), (4, 3, -12), BLUE, 5))
    result = build_interior(ship, InteriorOptions())
    assert result.stern == 0 and result.placed["Engine"] > 0
    assert any("from behind" in note for note in result.notes)
    assert not any("from behind" in note for note in build_interior(BLOCK, InteriorOptions()).notes)


def tiled():
    """A hull of about 1500 blocks: a body with speckled tiles on its top and bottom."""
    specs = [box((-6, -4, -18), (6, 4, 18))]
    for x in range(-6, 6):
        for z in range(-18, 18):
            for low, high in ((4, 4.25), (-4.25, -4)):
                specs.append(box((x, low, z), (x + 1, high, z + 1), BLUE if (x + z) % 2 else RED))
    for y in range(-4, 4):
        for z in range(-18, 18):
            for low, high in ((6, 6.25), (-6.25, -6)):
                specs.append(box((low, y, z), (high, y + 1, z + 1), BLUE if (y + z) % 2 else RED))
    return ship_of(*specs)


@pytest.mark.parametrize("options", [
    InteriorOptions(),
    InteriorOptions(material=4, extras=frozenset({"Academy", "TurretBase"}),
                    amounts={"Engine": "more", "Thruster": "more"}),
], ids=["plain", "much"])
def test_a_hull_with_many_blocks_still_gets_an_interior(options):
    hull = tiled()
    assert len(hull.blocks) > 1400
    result = build_interior(hull, options)
    assert result.ship is not hull, result.notes
    for name in ("Engine", "Generator", "Quarters", "Thruster", "Gyro", "EnergyContainer"):
        assert result.placed.get(name, 0) > 0, name
    assert check_ship(result.ship) == []


def test_a_hull_without_room_for_blocks_says_what_to_do(monkeypatch):
    monkeypatch.setattr(layout, "MAX_BLOCKS", 2000)
    hull = tiled()
    filler = [
        box((-6 + i / 4, -4 + j / 2, 18), (-5.75 + i / 4, -3.5 + j / 2, 18.25), BLUE if (i + j) % 2 else RED)
        for i in range(48) for j in range(16)
    ]
    full = ship_of(*[box(b.lower, b.upper, b.color) for b in hull.blocks], *filler)
    assert len(full.blocks) > 2000
    result = build_interior(full, InteriorOptions())
    assert result.ship == layout._bare(full).ship and any("coarser steps" in note for note in result.notes)


@pytest.mark.parametrize("armor", [None, "none"])
def test_a_thin_needle_has_an_interior_that_grows_with_its_length(armor):
    results = [build_interior(plain(4, 4, length), InteriorOptions(armor=armor)) for length in (100, 200, 400)]
    interior = [r.interior for r in results]
    assert interior[0] > 0 and interior[1] >= interior[0] and interior[2] >= interior[1]
    assert all(r.placed["Engine"] > 0 and r.placed["Generator"] > 0 for r in results)


@pytest.mark.parametrize("ship_class", ["freighter", "fighter"])
def test_mandatory_parts_get_their_share_before_everything_else(ship_class):
    everything = ("Academy", "CloningPod", "Transporter", "Assembly", "TurretBase")
    names = ("CargoBay", "ShieldGenerator", "IntegrityGenerator", "ComputerCore", "HyperspaceCore", "Hangar")
    options = InteriorOptions(
        ship_class=ship_class, material=4, extras=frozenset(everything),
        select={name: True for name in (*names, "Torpedoes")}, amounts={name: "more" for name in names})
    result = build_interior(BLOCK, options)
    shares = CLASSES[ship_class].shares
    total = sum(shares[n] for n in (*ALWAYS, *names, "Torpedoes"))
    for name in ALWAYS:
        assert result.placed.get(name, 0) >= 0.4 * shares[name] / total * result.interior, name


CHOICES = ("CargoBay", "ShieldGenerator", "IntegrityGenerator", "ComputerCore", "HyperspaceCore",
           "Torpedoes", "Hangar")
EVERYTHING = ("Academy", "CloningPod", "Transporter", "Assembly", "TurretBase")


def everything_more(ship_class):
    return InteriorOptions(
        ship_class=ship_class, material=4, extras=frozenset(EVERYTHING),
        select={name: True for name in CHOICES},
        amounts={name: "more" for name in (*ALWAYS, *CHOICES, *EVERYTHING)})


def speckled(width, height, length):
    """A body with tiles in two colours on its top and bottom: many blocks, but not too many."""
    x, y, z = width // 2, height // 2, length // 2
    specs = [box((-x, -y, -z), (x, y, z))]
    for i in range(-x, x):
        for k in range(-z, z):
            for low, high in ((y, y + 0.25), (-y - 0.25, -y)):
                specs.append(box((i, low, k), (i + 1, high, k + 1), BLUE if (i + k) % 2 else RED))
    return ship_of(*specs)


@pytest.mark.parametrize("ship_class", list(CLASSES))
@pytest.mark.parametrize("hull", [
    lambda: BLOCK, lambda: speckled(12, 8, 40), tiled], ids=["block", "speckled", "tiled"])
def test_with_everything_on_no_mandatory_part_or_gyro_axis_loses_out(hull, ship_class):
    result = build_interior(hull(), everything_more(ship_class))
    assert check_ship(result.ship) == []
    turns = _Hull(hull(), "none").turns()
    shares = CLASSES[ship_class].shares
    unit = 0.95 * result.interior / sum(shares[n] for n in (*ALWAYS, *CHOICES))
    reached = {n: result.placed.get(n, 0) / (unit * shares[n]) for n in ALWAYS}
    for axis in range(3):
        turning = volume([b for b in result.ship.blocks if b.type == 14 and b.look // 2 == axis])
        reached[f"Gyro {axis}"] = turning / (unit * shares["Gyro"] * turns[axis])
    assert min(reached.values()) >= 0.6, reached
    values = result.values
    assert values.energy_yield >= values.energy_use * (1 + CLASSES[ship_class].reserve)
    assert values.crew_places >= values.crew_needed
    for name in (*CHOICES, *EVERYTHING):
        part = "TorpedoStorage" if name == "Torpedoes" else name
        assert result.placed.get(part, 0) > 0 or any(LABELS[name] in n for n in result.notes), name


def test_trimming_keeps_every_gyro_axis_and_the_reserved_volume():
    packing = _Packing(_Hull(BLOCK, "none"))
    middle = packing.half
    for n, (look, up) in enumerate(((1, 3), (3, 5), (5, 1))):
        packing._commit("Gyro", ((middle + 2, 4 + n, 20), (middle + 3, 5 + n, 21)), look=look, up=up)
    for n in range(4):
        packing._commit("Quarters", ((middle + 4, 4 + n, 30), (middle + 5, 5 + n, 31)))
        packing._commit("Academy", ((middle + 4, 4 + n, 40), (middle + 6, 5 + n, 42)))
    packing.keep = {"Quarters": 0.75 * packing.volume("Quarters")}
    packing.trim(1000)
    assert {c.look // 2 for c in packing.cubes if c.name == "Gyro"} == {0, 1, 2}
    assert sum(c.name == "Quarters" for c in packing.cubes) == 6
    assert sum(c.name == "Academy" for c in packing.cubes) == 2


def test_an_unknown_amount_is_named():
    with pytest.raises(ValueError, match="amount.*lots.*Engine"):
        InteriorOptions(amounts={"Engine": "lots"})


@pytest.mark.parametrize("enabled", [True, False])
def test_a_ship_without_blocks_is_an_error_in_plain_words(enabled):
    with pytest.raises(ValueError, match="no blocks"):
        build_interior(Ship([]), InteriorOptions(enabled=enabled))


@pytest.mark.parametrize("material", [1, 4])
def test_armour_has_no_camouflage(material, tmp_path):
    # without a second colour the game darkens a pattern into the armour
    slopes = [
        (type_id, (x, 3, z), (x + 2, 5, z + 2), GREY, 1, 3)
        for type_id, x, z in ((100, -4, -8), (101, -1, -8), (102, 2, -8), (103, -4, -4),
                              (108, -1, -4), (109, 2, -4), (112, -4, 0))]
    glow = Block(0, -1, (-1, 3, 6), (1, 4, 8), 150, 0, 1, 3, RED, "80112233")
    blocks = [*ship_of(*hull_specs(), *slopes).blocks, glow]
    hull = link(blocks, [(b.lower, b.upper, block_vertices(b)) for b in blocks])
    write_ship(build_interior(hull, InteriorOptions(material=material)).ship, tmp_path / "ship.xml")
    built_blocks = read_ship(tmp_path / "ship.xml").blocks
    armour = [b for b in built_blocks if b.type in ARMOR_TYPES]
    assert {b.type for b in armour} == ARMOR_TYPES
    assert all(b.secondary_color == "ff" + b.color[2:] for b in armour)
    others = [b for b in built_blocks if b.type not in ARMOR_TYPES]
    assert {b.secondary_color for b in others if b.type != 150} == {None}
    assert [b.secondary_color for b in others if b.type == 150 and b.lower[2] > 5] == ["80112233"]


def test_a_full_hull_gets_smaller_mandatory_parts_instead_of_none(monkeypatch):
    # the limit lies just below what the reserved volumes need
    hull = tiled()
    monkeypatch.setattr("avogen.interior.layout._LEVELS", (replace(_LEVELS[4], optional=False),) * 7)
    needed = len(build_interior(hull, InteriorOptions(ship_class="fighter")).ship.blocks)
    monkeypatch.setattr("avogen.interior.layout.MAX_BLOCKS", needed - 40)
    result = build_interior(hull, InteriorOptions(ship_class="fighter"))
    assert result.ship is not hull and len(result.ship.blocks) <= needed - 40
    assert all(result.placed.get(name, 0) > 0 for name in ALWAYS)
    assert {b.look // 2 for b in result.ship.blocks if b.type == 14} == {0, 1, 2}


def test_all_of_a_curved_glowing_stern_becomes_engines():
    light = "ff56aeff"
    ship = ship_of(
        box((-6, -1, 0), (6, 1, 20)),
        *(box((side * x - 0.75, -0.6, -1.5 + 0.35 * x), (side * x + 0.75, 0.6, 0), light, 150)
          for x in (0.75, 2.25, 3.75) for side in (-1, 1)))
    result = build_interior(ship, InteriorOptions())
    assert check_ship(result.ship) == []
    engines = [b for b in result.ship.blocks if b.type == 3]
    assert min(b.lower[0] for b in engines) == pytest.approx(-4.5)
    # what still glows lies over an engine
    for lit in (b for b in result.ship.blocks if b.type in (150, 151)):
        assert any(e.lower[2] == pytest.approx(lit.upper[2]) and e.lower[0] <= lit.lower[0] + 1e-6
                   and e.upper[0] >= lit.upper[0] - 1e-6 for e in engines)


def astern(ship):
    """The light and its struts, where the hull ends at z = 0."""
    return [b for b in ship.blocks if b.type != 3 and b.lower[2] < -1e-6]


def test_engines_side_by_side_get_one_strip_of_light():
    light = "ff56aeff"
    ship = ship_of(
        box((-6, -2, 0), (6, 2, 20)),
        box((-2, -1, -0.6), (2, 1, 0), light, 150),
        *(box((min(a, b), -0.6, -0.4), (max(a, b), 0.6, 0), light, 150)
          for a, b in ((2, 5), (-2, -5))))
    result = build_interior(ship, InteriorOptions())
    assert check_ship(result.ship) == []
    strip = astern(result.ship)
    engines = [b for b in result.ship.blocks if b.type == 3 and b.lower[2] < 1]
    assert min(b.lower[0] for b in strip) == -5 and max(b.upper[0] for b in strip) == 5
    # as high as the largest engine everywhere, and in front of all of them
    assert {(b.lower[1], b.upper[1]) for b in strip} == {(-1, 1)}
    assert {shape_of(b.type) for b in strip} == {"Box", "Edge"}
    assert len({b.upper[1] - b.lower[1] for b in engines}) == 2
    assert min(b.lower[2] for b in engines) > min(b.lower[2] for b in strip)
    assert result.stern > 0 and "Glow" not in result.placed


def test_a_round_nozzle_gets_one_plate_of_light():
    light = "ff56aeff"
    ring = [((3, -1), (5, 1)), ((3.4, 1), (4.6, 1.6)), ((3.4, -1.6), (4.6, -1))]
    ship = ship_of(
        box((-6, -2.5, 0), (6, 2.5, 20)),
        *(box((min(s * a[0], s * b[0]), a[1], -0.5), (max(s * a[0], s * b[0]), b[1], 0), light, 150)
          for a, b in ring for s in (-1, 1)))
    result = build_interior(ship, InteriorOptions())
    assert check_ship(result.ship) == []
    lit = [b for b in astern(result.ship) if b.lower[0] > 0]
    assert (min(b.lower[0] for b in lit), max(b.upper[0] for b in lit)) == (3, 5)
    assert (min(b.lower[1] for b in lit), max(b.upper[1] for b in lit)) == (-1.6, 1.6)
    # nothing glows in the very corners
    assert sum(b.type == 151 for b in lit) == 8
    for x in (3, 5):
        for y in (-1.6, 1.6):
            assert not any(p[:2] == pytest.approx((x, y)) for b in lit for p in block_vertices(b))


def test_a_strip_of_light_follows_a_round_stern():
    light = "ff56aeff"
    ship = ship_of(
        box((-6, -2, 0), (6, 2, 20)),
        box((-2, -0.6, -1.0), (2, 0.6, 0), light, 150),
        *(box((min(a, b), -0.6, -0.5), (max(a, b), 0.6, 0), light, 150)
          for a, b in ((2, 5), (-2, -5))))
    result = build_interior(ship, InteriorOptions())
    assert check_ship(result.ship) == []
    points = [p for b in astern(result.ship) for p in block_vertices(b)]
    assert min(p[2] for p in points) == -1
    # from the middle outwards it is never behind the line from (2, -1) to (5, -0.5)
    assert all(p[2] >= -1 + (abs(p[0]) - 2) / 6 - 0.03 for p in points if abs(p[0]) > 2)
    assert any(b.type == 151 for b in result.ship.blocks)


def test_engines_inside_keep_their_flames_below_the_surface():
    hull = Analysis().hull(ship_of(box((-6, -2, 0), (6, 2, 30))), "none")
    lines = hull.grid.lines
    cells = [[int(np.abs(line - v).argmin()) for line, v in zip(lines, corner)]
             for corner in ((-4, -1.4, 10), (4, 1.4, 14))]
    whole = hull.grid.bounds(cells)
    tiles = hull.tiles(cells)
    volume = lambda a, b: np.prod(np.subtract(b, a))
    assert 2 < len(tiles) <= 16
    assert sum(volume(*t) for t in tiles) == pytest.approx(volume(*whole))
    for lower, upper in tiles:
        edge = max(upper[0] - lower[0], upper[1] - lower[1])
        assert abs(lower[1] + upper[1]) / 2 + 0.7 * edge < 2
    # far below the surface one block is enough
    deep = Analysis().hull(ship_of(box((-6, -6, 0), (6, 6, 30))), "none")
    middle = [[int(np.abs(line - v).argmin()) for line, v in zip(deep.grid.lines, corner)]
              for corner in ((-1, -1, 10), (1, 1, 14))]
    assert len(deep.tiles(middle)) == 1


def test_only_the_glowing_part_of_the_stern_gets_engines():
    ship = ship_of(
        box((-6, -1, 0), (6, 1, 20)), box((-3, 1, 7), (3, 3, 18)),
        box((-3, -0.8, -0.3), (3, 0.8, 0), "ff56aeff", 150))
    result = build_interior(ship, InteriorOptions())
    assert check_ship(result.ship) == []
    strip = [b for b in result.ship.blocks if b.type == 150]
    assert strip and {b.color for b in strip} == {tint(1, "ff56aeff")}
    assert min(b.lower[2] for b in astern(result.ship)) == pytest.approx(-0.3)
    assert {b.lower[2] < 1 for b in seen_from_behind(result.ship)} == {True}
    behind = [b for b in result.ship.blocks if b.type == 3
              and b.lower[2] == pytest.approx(strip[0].upper[2])]
    assert {b.color for b in behind} == {brighten(tint(1, "ff56aeff"), 1)}


def test_a_step_far_ahead_of_the_stern_gets_no_engine():
    ship = ship_of(box((-6, -3, 0), (6, 3, 24)), box((-2, 3, 12), (2, 5, 20)))
    seen = seen_from_behind(build_interior(ship, InteriorOptions()).ship)
    assert seen and all(b.lower[2] < 2.4 for b in seen)


def seen_from_behind(ship):
    """The engines with nothing but their light behind them."""
    return [e for e in ship.blocks if e.type == 3 and not standing_behind(ship, e)]


@pytest.mark.parametrize("end", [12, 1])
def test_a_body_that_ends_before_glowing_nacelles_keeps_its_engine(end):
    # two nacelles with a small light at the stern, two decks of a body between them
    specs = [box((-3, 1, end), (3, 5, 36)), box((-3, -5, end), (3, -1, 36)),
             box((-1, -1, end + 8), (1, 1, 34))]
    for side in (-1, 1):
        def part(x0, x1, y0, y1, z0, z1, *rest):
            low, high = sorted((side * x0, side * x1))
            return box((low, y0, z0), (high, y1, z1), *rest)

        specs += [part(6, 9, -1.5, 1.5, 0, 30), part(3, 6, 1, 1.5, 22, 28),
                  part(6.5, 8.5, -1, 1, -0.3, 0, "ff56aeff", 150)]
    ship = build_interior(ship_of(*specs), InteriorOptions()).ship
    assert check_ship(ship) == []
    seen = seen_from_behind(ship)
    assert any(abs(b.lower[0] + b.upper[0]) > 10 for b in seen)
    middle = [b for b in seen if abs(b.lower[0] + b.upper[0]) < 6]
    # if the body ends at the stern as well, only what glows there is an engine
    assert {b.lower[1] > 0 for b in middle} == ({True, False} if end == 12 else set())


def test_a_fighter_with_far_wings_gives_up_its_armour_to_turn():
    wings = [box((s * 13 - 0.5, -17, -9), (s * 13 + 0.5, 17, 9)) for s in (1, -1)]
    arms = [box((4, -2, -2), (12.5, 2, 2)), box((-12.5, -2, -2), (-4, 2, 2))]
    ship = ship_of(box((-4, -4, -4), (4, 4, 4)), *arms, *wings)
    armoured = build_interior(ship, InteriorOptions(ship_class="fighter", armor="low"))
    nimble = build_interior(ship, InteriorOptions(ship_class="fighter"))
    assert layout._NO_ARMOR in nimble.notes and layout._NO_ARMOR not in armoured.notes
    assert not any(b.type in layout._ARMOR_TYPES for b in nimble.ship.blocks)
    assert any(b.type in layout._ARMOR_TYPES for b in armoured.ship.blocks)
    for name in ("yaw", "pitch", "acceleration", "brake"):
        assert getattr(nimble.values, name) > getattr(armoured.values, name)


def test_a_compact_fighter_keeps_its_armour():
    ship = ship_of(box((-3, -2, -10), (3, 2, 10)))
    result = build_interior(ship, InteriorOptions(ship_class="fighter"))
    assert any(b.type in layout._ARMOR_TYPES for b in result.ship.blocks)


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("armor", ["none", "low"])
def test_the_hull_has_no_windows_and_no_computing_power(armor, enabled):
    wedge = slope((-2, -2, -4), (2, 2, 0), RED, (1, -2), (2, 0))
    ship = ship_of(wedge, box((-2, -2, 0), (2, 2, 12)))
    result = build_interior(ship, InteriorOptions(armor=armor, enabled=enabled))
    assert not {b.type for b in result.ship.blocks} & {*layout.PLAIN_OF}
    assert any(b.type == 122 for b in result.ship.blocks)
    if not enabled:
        assert result.values.processing_power == result.values.energy_use == 0
        assert result.values.mass == pytest.approx(layout.ship_values(ship).mass)
