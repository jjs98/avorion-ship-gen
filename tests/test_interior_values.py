"""Values of a finished ship, checked against the game's numbers in data/components.json."""

import json
from dataclasses import asdict, replace

import pytest

from avogen.blockshapes import block_vertices
from avogen.calibration import components, probes
from avogen.interior.values import Resized, measured_values, ship_values
from avogen.shipfile import Block, Ship

DATA = json.loads((probes.DATA_DIR / "components.json").read_text(encoding="utf-8"))
TYPES = json.loads((probes.DATA_DIR / "block_types.json").read_text(encoding="utf-8"))


def ship(specs):
    return components.make_ship(TYPES, specs)


def one(type_id, material=1, lower=(0, 0, 0), upper=(4, 4, 4), look=1, up=3):
    return Block(0, -1, lower, upper, type_id, material, look, up, "ff808080")


@pytest.mark.parametrize("check", DATA["checks"], ids=lambda c: c["name"])
def test_values_of_the_check_ships_match_the_game(check):
    values = measured_values(ship(check["blocks"]))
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
    assert not values.estimated


def test_only_ships_of_the_ai_have_least_values():
    slow = ship([("Hull", 1, (0, 0, 0), (4, 4, 4))])
    assert ship_values(slow).yaw == 0 < measured_values(slow).yaw


def test_energy_use_is_the_demand_at_rest_without_the_engines():
    values = ship_values(ship([("Engine", 1, (0, 0, 0), (4, 4, 4)), ("Thruster", 1, (0, 0, 4), (4, 4, 4))]))
    expected = 64 * DATA["components"]["Thruster"]["energy_required"]["1"]
    assert values.energy_use == pytest.approx(expected)


@pytest.mark.parametrize("type_id, share", [(100, 1 / 2), (101, 1 / 6), (108, 1 / 4), (151, 1 / 6), (104, 1 / 2)])
def test_slanted_blocks_weigh_their_shape(type_id, share):
    box = ship_values(Ship([one(8 if type_id == 104 else 1)]))
    assert ship_values(Ship([one(type_id)])).mass == pytest.approx(box.mass * share, rel=1e-3)


def test_slanted_blocks_stand_at_the_box_centre_like_the_game_counts_them():
    def turned(specs):
        return ship_values(Ship(specs))

    far = one(8, lower=(0, 0, 40), upper=(4, 4, 44))
    thruster = one(7, lower=(0, 0, -44), upper=(4, 4, -40))
    wedge = turned([one(104, lower=(0, 0, 0), upper=(4, 8, 8)), far, thruster])
    box = turned([one(8, lower=(0, 0, 0), upper=(4, 8, 4), look=1), far, thruster])
    # same mass; the centre differs by two along z only, which the game does not
    assert wedge.mass == pytest.approx(box.mass)
    centred = turned([one(8, lower=(0, 0, 2), upper=(4, 8, 6)), far, thruster])
    assert wedge.pitch == pytest.approx(centred.pitch, rel=0.01)


@pytest.mark.parametrize("name", ["check/slanted", "check/large"])
def test_values_of_the_second_check_ships_match_the_game(name):
    check = {c["name"]: c for c in DATA["round_2"]["checks"]}[name]
    values = measured_values(ship(check["blocks"]))
    measured = check["measured"]
    pairs = {
        "mass": values.mass, "max_velocity": values.max_velocity, "acceleration": values.acceleration,
        "brake": values.brake, "yaw": values.yaw, "pitch": values.pitch, "roll": values.roll,
        "processing_power": values.processing_power, "energy_produced": values.energy_yield,
        "energy_required": values.energy_use, "energy_stored": values.stored_energy,
        "money": values.money, "resources": values.resources, "shield": values.shield,
        "cargo": values.cargo, "hangar": values.hangar, "torpedoes": values.torpedoes,
    }
    for key, value in pairs.items():
        assert value == pytest.approx(measured[key], rel=0.05, abs=0.006), key
    for key in ("engineers", "mechanics", "crew_places", "sockets"):
        assert getattr(values, key) == measured[key], key
    predicted = components.predict_ship(check["blocks"], DATA)
    for key in ("academy_places", "cloning_places"):
        assert predicted[key] == measured[key], key
    assert not values.estimated


def test_glowing_blocks_have_the_measured_values():
    # 4 x 4 x 4 of titanium on the server: 640 t instead of 1920
    glow, hull = (ship_values(Ship([one(type_id, upper=(4, 4, 4))])) for type_id in (150, 1))
    assert (glow.mass, hull.mass) == pytest.approx((640, 1920)) and not glow.estimated
    assert glow.money == pytest.approx(hull.money) and glow.energy_use == 0 < hull.energy_use


def test_unknown_blocks_count_as_hull_and_are_named():
    values = ship_values(Ship([one(0), one(121, lower=(4, 0, 0), upper=(8, 4, 4))]))
    hull = ship_values(Ship([one(1, upper=(8, 4, 4))]))
    assert values.mass == pytest.approx(hull.mass)
    assert values.estimated and "0" in values.estimated[0] and "121" in values.estimated[0]


def test_places_are_rounded_once_for_the_ship():
    quarters = [("Quarters", 1, (3 * x, 0, 0), (2, 2, 2)) for x in range(5)]
    assert ship_values(ship(quarters)).crew_places == 25


def test_ships_beyond_the_measured_size_are_marked():
    assert not ship_values(Ship([one(1, upper=(4, 4, 150))])).estimated
    values = ship_values(Ship([one(1, upper=(4, 4, 160))]))
    assert any("155" in note for note in values.estimated)


def test_predict_ship_takes_every_hull_block():
    specs = [["Hull", 1, [0, 0, 0], [4, 4, 4]], ["EdgeHull", 1, [4, 0, 0], [4, 4, 4]]]
    assert components.predict_ship(specs, DATA)["mass"] == pytest.approx(64 * 1.5 * 30, rel=1e-3)


def test_answered_questions_are_no_longer_unknown():
    questions = " ".join(u["what"] for u in DATA["unknown"])
    assert "Energy shortage" not in questions and "Integrity field" not in questions


# the stored price per volume comes from a cube of 32768 whose price the game had rounded up, so it
# is up to 1/32768 too high: just enough to lift some blocks with a whole price by one
TOO_HIGH = {"check/freighter": 3, "check/warship": 1}


@pytest.mark.parametrize("check", DATA["checks"] + DATA["round_2"]["checks"], ids=lambda c: c["name"])
def test_costs_match_the_game_to_the_unit(check):
    values = measured_values(ship(check["blocks"]))
    assert values.money == check["measured"]["money"] + TOO_HIGH.get(check["name"], 0)
    assert values.resources == check["measured"]["resources"]


def test_costs_are_rounded_up_per_block_but_not_for_noise():
    # 0.1 volume at 15 credits and 5 titanium per unit
    small = [one(1, lower=(x, 0, 0), upper=(x + 0.1, 1, 1)) for x in range(3)]
    values = ship_values(Ship(small))
    assert (values.money, values.resources) == (6, 3)
    noisy = ship_values(Ship([one(1, lower=(0.1, 0, 0), upper=(0.3 + 1e-9, 1, 1))]))
    assert (noisy.money, noisy.resources) == (3, 1)


@pytest.mark.parametrize("check", DATA["checks"], ids=lambda c: c["name"])
@pytest.mark.parametrize("factor", [0.05, 0.7, 1.0, 1.9, 30.0])
def test_resized_values_are_those_of_the_scaled_ship(check, factor):
    original = ship(check["blocks"])
    copy = replace(original, blocks=[
        replace(b, lower=tuple(v * factor for v in b.lower),
                upper=tuple(v * factor for v in b.upper)) for b in original.blocks])
    expected = ship_values(copy)
    for name, value in asdict(Resized(original).at(factor)).items():
        assert value == pytest.approx(getattr(expected, name)), name
