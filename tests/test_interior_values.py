"""Values of a finished ship, checked against the game's numbers in data/components.json."""

import json

import pytest

from avogen.blockshapes import block_vertices
from avogen.calibration import components, probes
from avogen.interior.values import ship_values
from avogen.shipfile import Block, Ship

DATA = json.loads((probes.DATA_DIR / "components.json").read_text(encoding="utf-8"))
TYPES = json.loads((probes.DATA_DIR / "block_types.json").read_text(encoding="utf-8"))


def ship(specs):
    return components.make_ship(TYPES, specs)


def one(type_id, material=1, lower=(0, 0, 0), upper=(4, 4, 4), look=1, up=3):
    return Block(0, -1, lower, upper, type_id, material, look, up, "ff808080")


@pytest.mark.parametrize("check", DATA["checks"], ids=lambda c: c["name"])
def test_values_of_the_check_ships_match_the_game(check):
    values = ship_values(ship(check["blocks"]))
    measured = check["measured"]
    pairs = {
        "mass": values.mass, "max_velocity": values.max_velocity, "acceleration": values.acceleration,
        "brake": values.brake, "yaw": values.yaw, "pitch": values.pitch, "roll": values.roll,
        "processing_power": values.processing_power, "energy_produced": values.energy_yield,
        "energy_required": values.energy_use, "energy_stored": values.stored_energy,
        "engineers": values.engineers, "mechanics": values.mechanics, "crew_places": values.crew_places,
        "money": values.money, "resources": values.resources, "shield": values.shield,
        "cargo": values.cargo, "hangar": values.hangar,
    }
    for key, value in pairs.items():
        assert value == pytest.approx(measured[key], rel=0.05, abs=0.006), key
    assert values.sockets == check["sockets"]
    assert values.crew_needed == measured["engineers"] + measured["mechanics"]
    # the freighter is 65 long, just beyond the measured edge length
    assert not values.estimated or check["name"] == "check/freighter"


def test_thrust_drain_comes_on_top_of_the_rest_demand():
    values = ship_values(ship([("Engine", 1, (0, 0, 0), (4, 4, 4)), ("Thruster", 1, (0, 0, 4), (4, 4, 4))]))
    drain = DATA["components"]
    expected = 64 * (drain["Engine"]["energy_drain"]["1"] + drain["Thruster"]["energy_drain"]["1"])
    assert values.energy_use_thrust - values.energy_use == pytest.approx(expected)


@pytest.mark.parametrize("type_id, share", [(100, 1 / 2), (101, 1 / 6), (108, 1 / 4), (151, 1 / 2), (104, 1 / 2)])
def test_slanted_blocks_weigh_their_shape(type_id, share):
    box = ship_values(Ship([one(8 if type_id == 104 else 1)]))
    assert ship_values(Ship([one(type_id)])).mass == pytest.approx(box.mass * share, rel=1e-3)


def test_slanted_blocks_have_the_inertia_of_their_shape():
    from avogen.interior.values import shape_moments

    block = one(100, lower=(-2, -2, -2), upper=(2, 2, 2))
    volume, centre, spread = shape_moments(block)
    # a triangular prism: centroid = mean of its corners, less spread than the box
    corners = block_vertices(block)
    assert volume == pytest.approx(32)
    assert centre == pytest.approx([sum(c[a] for c in corners) / 6 for a in range(3)])
    long = [a for a in range(3) if abs(centre[a]) < 1e-9]
    assert len(long) == 1
    assert spread[long[0]] == pytest.approx(16 / 12)
    for axis in {0, 1, 2} - set(long):
        assert spread[axis] == pytest.approx(16 / 18)


def test_unknown_and_glowing_blocks_count_as_hull_and_are_named():
    values = ship_values(Ship([one(0), one(150, lower=(4, 0, 0), upper=(8, 4, 4))]))
    hull = ship_values(Ship([one(1, upper=(8, 4, 4))]))
    assert values.mass == pytest.approx(hull.mass)
    assert values.estimated and "0" in values.estimated[0] and "150" in values.estimated[0]


def test_places_are_rounded_per_block():
    # each block holds 4 / 1.9 = 2.1 places; together they would give one more
    quarters = [("Quarters", 1, (x, 0, 0), (1, 2, 2)) for x in range(10)]
    assert ship_values(ship(quarters)).crew_places == 4 + 10 * 2


def test_ships_beyond_the_measured_size_are_marked():
    values = ship_values(Ship([one(1, upper=(4, 4, 80))]))
    assert any("64" in note for note in values.estimated)


def test_predict_ship_takes_every_hull_block():
    specs = [["Hull", 1, [0, 0, 0], [4, 4, 4]], ["EdgeHull", 1, [4, 0, 0], [4, 4, 4]]]
    assert components.predict_ship(specs, DATA)["mass"] == pytest.approx(64 * 1.5 * 30, rel=1e-3)
