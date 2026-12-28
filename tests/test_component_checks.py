"""Second round of block measurements; the sample numbers were recorded in the game."""

import json
import math

import pytest

from avogen.calibration import component_checks as checks
from avogen.calibration import components

# single cores of 512 volume: a of range = a + 1.5 ln(volume), per material
CORES = {"2": {"a": -1.12, "b": 1.5}, "3": {"a": -0.51, "b": 1.5},
         "4": {"a": 0.108, "b": 1.5}, "6": {"a": 1.31, "b": 1.5}}
# the game shows these rounded: half a step of its display
SHOWN = {"yaw": 0.005, "pitch": 0.005, "roll": 0.005, "brake": 0.005, "acceleration": 0.5,
         "max_velocity": 0.5}
EXACT = ("engineers", "mechanics", "crew_places", "academy_places", "cloning_places", "sockets")


def data():
    return json.loads(components.OUTPUT.read_text(encoding="utf-8"))


def assert_matches(predicted, measured, context):
    assert set(EXACT) <= set(measured)
    for key, value in measured.items():
        if key in EXACT:
            assert predicted[key] == value, (context, key)
        else:
            slack = max(0.005 * abs(value), SHOWN.get(key, 0) + 1e-9)
            assert predicted[key] == pytest.approx(value, abs=slack), (context, key)


@pytest.mark.parametrize("cores, measured", [
    ([(2, 512), (6, 512)], 10.94),
    ([(6, 512), (2, 512)], 10.94),
    ([(2, 512), (6, 64)], 8.98),
    ([(2, 64), (6, 512)], 10.71),
    ([(3, 512), (4, 512)], 10.22),
    ([(2, 512), (3, 512), (6, 512)], 11.28),
])
def test_jump_range_of_mixed_cores(cores, measured):
    assert checks.jump_range(cores, CORES) == pytest.approx(measured, abs=0.012)


def test_places_are_rounded_in_total_not_per_block():
    content = data()
    # five quarters of 8 volume: 4 + floor(40 / 1.9), per block it would be 4 + 5 * 4
    blocks = [["Quarters", 1, [3 * i, 0, 0], [2, 2, 2]] for i in range(5)]
    assert checks.game_values(blocks, content)["crew_places"] == 25
    blocks = [["Academy", 3, [3 * i, 0, 0], [2, 2, 2]] for i in range(7)]
    values = checks.game_values(blocks, content)
    assert values["academy_places"] == 5
    assert values["energy_required"] == pytest.approx(5 * 5e6)


def test_shaped_blocks_count_as_boxes_and_hangars_with_their_full_volume():
    content = data()
    pair = [["Hull", 3, [0, 0, -20], [4, 4, 4]], ["EdgeArmor", 3, [0, 0, 20], [8, 6, 10], 1, 3]]
    box = [pair[0], ["Armor", 3, [0, 0, 20], [8, 6, 5]]]
    values = checks.game_values(pair, content)
    # same mass as a box of half the volume, standing at the same centre
    assert values["mass"] == pytest.approx(checks.game_values(box, content)["mass"], rel=1e-5)
    hangar = checks.game_values([["Hangar", 3, [0, 0, 0], [20, 14, 24]]], content)
    per_volume = content["components"]["Hangar"]["money"]["3"]
    assert hangar["money"] == math.ceil(per_volume * 20 * 14 * 24)


def test_field_protects_every_block_that_reaches_into_it():
    generator = ["IntegrityGenerator", 3, [0, 0, 0], [2, 4, 8]]  # half extent 9.375, 18.75, 37.5
    block = lambda z, depth: ["Hull", 3, [0, 0, z], [1, 1, depth]]
    assert checks.in_field(block(37, 0.25), generator, 4.6875)
    assert checks.in_field(block(40, 8), generator, 4.6875)  # its centre is outside
    assert not checks.in_field(block(40, 4), generator, 4.6875)


def test_round_2_only_adds_to_the_file():
    content = data()
    assert {"components", "formulas", "checks", "unknown", "round_2"} <= set(content)
    assert len(content["checks"]) == 3
    assert all(u["what"] and u["reason"] for u in content["round_2"]["unknown"])


def test_all_orientations_of_engine_and_thruster_measured_alike():
    turned = data()["round_2"]["orientation"]
    assert turned["orientations"] == 24 and turned["differing"] == []


@pytest.mark.parametrize("name", ["check/slanted", "check/large"])
def test_new_check_ships_match(name):
    content = data()
    check = {c["name"]: c for c in content["round_2"]["checks"]}[name]
    assert_matches(checks.game_values(check["blocks"], content), check["measured"], name)


def test_large_check_ship_is_large_and_complete():
    check = {c["name"]: c for c in data()["round_2"]["checks"]}["check/large"]
    ends = [(b[2][2] - b[3][2] / 2, b[2][2] + b[3][2] / 2) for b in check["blocks"]]
    assert max(e[1] for e in ends) - min(e[0] for e in ends) >= 150
    assert {b[0] for b in check["blocks"]} >= set(components.COMPONENTS)
    assert check["protected"] == check["protected_predicted"]


def test_generator_output_of_the_consumption_at_rest_is_enough():
    ladder = data()["round_2"]["energy"]["ladder"]
    assert {e["ship"] for e in ladder} == {"thrusters", "mixed", "engine"}
    for step in ladder:
        if step["share"] >= 1:
            for key in ("thrust", "yaw", "pitch"):
                assert step[key] is None or step[key] == pytest.approx(1, abs=0.02), step
    short = [e for e in ladder if e["share"] <= 0.5]
    assert all(e["yaw"] < 0.9 for e in short) and any(e["thrust"] == 0 for e in short)


@pytest.mark.game
def test_second_round_repeats_in_the_game(tmp_path, monkeypatch):
    monkeypatch.setattr(checks, "RAW_FILE", tmp_path / "raw.json")
    checks.collect()
    stored = data()
    found = checks.evaluate(json.loads((tmp_path / "raw.json").read_text(encoding="utf-8")), stored)
    assert found["orientation"] == stored["round_2"]["orientation"]
    for check in found["checks"]:
        assert_matches(checks.game_values(check["blocks"], stored), check["measured"], check["name"])
        assert check.get("protected") == check.get("protected_predicted")
