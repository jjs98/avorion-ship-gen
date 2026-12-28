"""Armour and interior of a finished hull."""

import functools

import numpy as np
import pytest
import trimesh
from scipy.spatial import ConvexHull

from avogen.blockshapes import block_vertices, shape_of
from avogen.build.hull import MAX_BLOCKS, HullOptions, build_ship, check_ship, link
from avogen.interior.layout import brighten, build_interior
from avogen.interior.options import CLASSES, LABELS, InteriorOptions
from avogen.shipfile import Block, Ship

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


def test_switched_off_leaves_the_ship_as_it_is():
    result = build_interior(SHIP, InteriorOptions(enabled=False))
    assert result.ship is SHIP and result.placed == {} and result.values.mass > 0


@pytest.mark.parametrize("ship_class", list(CLASSES))
def test_shape_and_visible_colours_stay(ship_class):
    result = built(ship_class)
    assert check_ship(result.ship) == []
    assert len(result.ship.blocks) <= MAX_BLOCKS
    before, colour = raster(SHIP)
    after, new_colour = raster(result.ship)
    assert np.array_equal(before, after)
    seen = surface(before)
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
    engines = [b for b in result.ship.blocks if b.type == 3]
    seen = [
        e for e in engines if not any(
            o is not e and o.upper[2] <= e.lower[2] + 1e-6
            and all(o.lower[a] < e.upper[a] - 1e-6 and o.upper[a] > e.lower[a] + 1e-6 for a in (0, 1))
            for o in result.ship.blocks)
    ]
    assert seen
    assert all((b.look, b.up) == (1, 3) for b in result.ship.blocks if b.type in (3, 7))


def test_gyros_turn_about_all_three_axes():
    looks = {b.look // 2 for b in built("warship").ship.blocks if b.type == 14}
    assert looks == {0, 1, 2}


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


def test_four_armour_levels_give_more_and_more_armour():
    shares = [
        volume([b for b in built(armor=level).ship.blocks if b.type in ARMOR_TYPES])
        for level in ("none", "low", "medium", "high")
    ]
    assert shares[0] == 0 and shares == sorted(shares) and len(set(shares)) == 4


@pytest.mark.parametrize("ship_class", list(CLASSES))
def test_every_chosen_component_is_placed_or_reported(ship_class):
    result = built(ship_class)
    for name in CLASSES[ship_class].defaults(1):
        name = "TorpedoStorage" if name == "Torpedoes" else name
        assert result.placed.get(name, 0) > 0 or any(LABELS[name] in note for note in result.notes), name
    assert result.placed["Engine"] > 0 and result.placed["Generator"] > 0


def test_freighter_and_miner_carry_cargo():
    freighter, miner = built("freighter"), built("miner")
    interior = sum(freighter.placed.values())
    assert freighter.placed["CargoBay"] >= 0.45 * interior
    assert miner.placed["CargoBay"] >= 0.2 * sum(miner.placed.values())


def test_unbuildable_choices_take_the_next_material_with_a_note():
    assert "ShieldGenerator" not in built("warship").placed
    options = InteriorOptions(ship_class="warship", material=1, select={"ShieldGenerator": True})
    result = build_interior(SHIP, options)
    shields = [b for b in result.ship.blocks if b.type == 50]
    assert shields and {b.material for b in shields} == {2}
    assert any("Schild" in note and "Naonit" in note for note in result.notes)


def test_armour_material_that_exists():
    result = built("warship", material=4)
    assert {b.material for b in result.ship.blocks if b.type in ARMOR_TYPES} == {5}
    assert any("Panzerung" in note and "Ogonit" in note for note in result.notes)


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


def test_same_input_same_ship():
    first = built("miner").ship
    second = build_interior(SHIP, InteriorOptions(ship_class="miner")).ship
    assert first.blocks == second.blocks


def test_a_hull_with_gaps_stays_without_interior():
    apart = ship_of(*hull_specs())
    far = apart.blocks[0]
    apart.blocks.append(Block(9, far.id, (20, 0, 0), (21, 1, 1), 1, 0, 1, 3, GREY))
    result = build_interior(apart, InteriorOptions())
    assert result.ship is apart and result.placed == {} and result.notes


@pytest.mark.parametrize("armor", ["none", "high"])
def test_a_built_hull_gets_an_interior(armor):
    mesh = trimesh.creation.icosphere(subdivisions=2)
    mesh.apply_scale((5, 2.5, 12))
    hull = build_ship(mesh, None, HullOptions(resolution=128, detail=300)).ship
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

    def free(door, axis, direction):
        others = [a for a in range(3) if a != axis]
        return not any(
            (b.upper[axis] > door.upper[axis] + 1e-6 if direction > 0
             else b.lower[axis] < door.lower[axis] - 1e-6)
            and all(b.lower[a] < door.upper[a] - 1e-6 and b.upper[a] > door.lower[a] + 1e-6 for a in others)
            for b in result.ship.blocks if b is not door)

    for hangar in hangars:
        axis = 2 if hangar.look // 2 == 0 else 0
        assert free(hangar, axis, 1) or free(hangar, axis, -1)
