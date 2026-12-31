"""Target values: scale the ship until it gives what the user asks for."""

import functools
import math
import re
from dataclasses import replace
from pathlib import Path

import pytest

from avogen.blockshapes import block_vertices
from avogen.build.blocks import MAX_BLOCKS, check_ship, link
from avogen.interior import layout
from avogen.interior.layout import build_interior
from avogen.interior.layout import _bare
from avogen.interior.options import CLASSES, InteriorOptions
from avogen.interior.targets import (
    AGILITY, FIGHTER_SPACE, KNOWLEDGE, Targets, build_with_targets, impossible,
)
from avogen.interior.values import Resized, ship_values
from avogen.shipfile import Block, Ship

GREY, RED = "ff808080", "ffc03020"


def ship_of(*boxes):
    blocks = [Block(0, -1, tuple(map(float, lower)), tuple(map(float, upper)), 1, 0, 1, 3, color)
              for lower, upper, color in boxes]
    return link(blocks, [(b.lower, b.upper, block_vertices(b)) for b in blocks])


HULL = ship_of(((-5, -4, -15), (5, 4, 0), GREY), ((-5, -4, 0), (5, 4, 15), RED))


@functools.cache
def plain(ship_class="warship", material=1):
    return build_interior(HULL, InteriorOptions(ship_class=ship_class, material=material))


@functools.cache
def aimed(ship_class="warship", material=1, **targets):
    options = InteriorOptions(ship_class=ship_class, material=material)
    return build_with_targets(HULL, options, Targets(**targets))


def check(result, name):
    return next(c for c in result.checks if c.name == name)


def length(ship):
    return max(b.upper[2] for b in ship.blocks) - min(b.lower[2] for b in ship.blocks)


def mirrored_blocks(ship, sign):
    return sorted(
        (b.type, *sorted((round(sign * b.lower[0], 3) + 0, round(sign * b.upper[0], 3) + 0)),
         *(round(v, 3) for v in (*b.lower[1:], *b.upper[1:])))
        for b in ship.blocks if b.type != 14)


@pytest.mark.parametrize("ship_class", list(CLASSES))
def test_without_targets_the_ship_is_that_of_build_interior(ship_class):
    result = build_with_targets(HULL, InteriorOptions(ship_class=ship_class), Targets())
    expected = plain(ship_class)
    assert result.result.ship.blocks == expected.ship.blocks
    assert result.result.notes == expected.notes
    assert result.scale == 1 and result.checks == [] and result.notes == [] and result.builds == 1


@pytest.mark.parametrize("ship_class", list(CLASSES))
def test_a_faster_ship_can_be_had(ship_class):
    wanted = round(plain(ship_class).values.max_velocity) + 80
    result = aimed(ship_class, min_speed=wanted)
    found = check(result, "speed")
    assert found.met and found.reason is None and found.wanted == wanted
    assert found.reached == result.result.values.max_velocity >= wanted
    assert result.scale > 1.1 and result.builds <= 4
    assert check_ship(result.result.ship) == []
    assert len(result.result.ship.blocks) <= MAX_BLOCKS
    assert length(result.result.ship) == pytest.approx(length(HULL) * result.scale)
    assert any("length" in note and f"{length(HULL):.0f}" in note for note in result.notes)


@pytest.mark.parametrize("ship_class", list(CLASSES))
def test_more_slots_than_the_knowledge_allows_are_impossible(ship_class):
    options = InteriorOptions(ship_class=ship_class, material=1)
    targets = Targets(min_slots=KNOWLEDGE[1] + 1)
    messages = impossible(options, targets)
    assert len(messages) == 1 and "building knowledge" in messages[0] and str(KNOWLEDGE[1]) in messages[0]
    result = build_with_targets(HULL, options, targets)
    found = check(result, "slots")
    assert not found.met and found.reason == messages[0]
    # nothing to search: the ship stays as it is
    assert result.scale == 1 and result.builds == 1
    assert result.result.ship.blocks == plain(ship_class).ship.blocks


def test_a_lower_wish_does_not_weaken_the_ship():
    result = aimed(min_speed=80, min_slots=1)
    assert result.scale == 1 and all(c.met for c in result.checks)
    assert result.result.ship.blocks == plain().ship.blocks


def test_slots_can_be_met_by_growing():
    result = aimed(material=6, min_slots=9)
    assert check(result, "slots").met and result.result.values.sockets >= 9
    assert result.scale > 1


def test_a_speed_no_size_gives_does_not_grow_the_ship():
    result = aimed(min_speed=5000)
    found = check(result, "speed")
    # the second build shows what more engines would give
    assert result.scale == 1 and result.builds == 2 and not found.met
    assert "at most about" in found.reason and "m/s at length 1000" in found.reason
    assert result.result.ship.blocks == plain().ship.blocks


def test_the_other_targets_size_the_ship_beside_an_unreachable_one():
    alone = aimed(material=6, min_slots=9)
    both = aimed(material=6, min_slots=9, min_speed=5000)
    assert both.scale == alone.scale and check(both, "slots").met
    assert not check(both, "speed").met and "at most about" in check(both, "speed").reason


def test_much_longer_ships_name_the_target_that_asks_for_it():
    result = aimed(min_speed=1100, min_slots=2)
    assert check(result, "speed").met and result.scale > 5
    note = next(n for n in result.notes if "5 times" in n)
    assert "speed" in note and f"{length(HULL):.0f}" in note
    assert f"{length(result.result.ship):.0f}" in note


def test_the_cost_limit_wins_over_slots():
    limit = plain(material=6).values.money
    result = aimed(material=6, max_credits=limit, min_slots=12)
    money, slots = check(result, "credits"), check(result, "slots")
    assert money.met and result.result.values.money <= limit
    assert not slots.met and "cost limit" in slots.reason


def test_the_cost_limit_shrinks_the_ship():
    limit = plain().values.money / 3
    result = aimed(max_credits=limit)
    assert result.scale < 1 and check(result, "credits").met
    assert limit / 2 < result.result.values.money <= limit


def test_the_material_limit_shrinks_the_ship():
    limit = plain().values.resources / 3
    result = aimed(max_material=limit)
    assert result.scale < 1 and result.result.values.resources <= limit


def test_a_limit_nothing_can_keep_is_reported():
    result = aimed(max_credits=1)
    found = check(result, "credits")
    assert not found.met and found.reason
    assert check_ship(result.result.ship) == []


def test_speed_comes_before_agility():
    start = plain().values
    speed = round(start.max_velocity) + 150
    agility = (start.yaw, start.pitch, start.roll)
    alone = aimed(min_agility=agility)
    assert check(alone, "agility").met and alone.scale == 1
    both = aimed(min_speed=speed, min_agility=agility)
    assert check(both, "speed").met
    found = check(both, "agility")
    assert not found.met and found.reason


def test_slots_come_before_speed():
    limit = 3 * plain(material=6).values.money
    slots_only = aimed(material=6, max_credits=limit, min_slots=8)
    assert check(slots_only, "slots").met
    both = aimed(material=6, max_credits=limit, min_slots=8, min_speed=900)
    assert check(both, "slots").met and not check(both, "speed").met


def test_agility_adds_gyros_and_thrusters_without_shrinking():
    start = plain().values
    wanted = 1.1 * min(start.yaw, start.pitch, start.roll)
    result = aimed(min_agility=(wanted, wanted, wanted))
    assert result.scale == 1
    assert min(result.result.values.yaw, result.result.values.pitch) > min(start.yaw, start.pitch)


def test_torpedoes_are_switched_on():
    result = aimed("fighter", min_torpedoes=20)
    assert check(result, "torpedoes").met and result.result.values.torpedoes >= 20
    assert "TorpedoStorage" not in plain("fighter").placed


def test_torpedoes_switched_off_stay_off():
    options = InteriorOptions(select={"Torpedoes": False})
    result = build_with_targets(HULL, options, Targets(min_torpedoes=20))
    found = check(result, "torpedoes")
    assert not found.met and "switched off" in found.reason
    assert result.result.values.torpedoes == 0 and result.scale == 1


def test_fighters_get_a_hangar():
    result = aimed(material=3, min_fighters=12)
    found = check(result, "fighters")
    assert found.met and found.reached >= 12
    assert result.result.values.hangar >= 12 * FIGHTER_SPACE
    assert FIGHTER_SPACE == 1
    assert any("small fighters" in note and "up to 8" in note for note in result.notes)


def test_a_material_without_hangars_has_no_fighters():
    result = aimed(material=1, min_fighters=12)
    found = check(result, "fighters")
    assert not found.met and "Trinium" in found.reason and result.scale == 1


def test_a_tiny_ship_grows():
    tiny = ship_of(((-0.5, -0.5, -1), (0.5, 0.5, 1), GREY))
    result = build_with_targets(tiny, InteriorOptions(), Targets(min_slots=4, min_speed=300))
    assert all(c.met for c in result.checks), result.checks
    assert result.scale > 3 and check_ship(result.result.ship) == []


def test_a_hull_at_the_block_limit_has_no_room():
    boxes = [((x, y, z), (x + 1, y + 1, z + 1), GREY)
             for x in range(10) for y in range(10) for z in range(MAX_BLOCKS // 100)]
    # blocks that are neither hull nor light keep their place: nothing can be merged or filled
    full = ship_of(*boxes)
    full.blocks = [replace(b, type=5) for b in full.blocks]
    result = build_with_targets(full, InteriorOptions(), Targets(min_speed=300))
    found = check(result, "speed")
    assert not found.met and "blocks" in found.reason
    assert result.scale == 1 and result.builds == 1 and len(result.result.ship.blocks) == MAX_BLOCKS


def test_the_result_is_symmetric_and_keeps_colours():
    result = aimed("fighter", min_speed=round(plain("fighter").values.max_velocity) + 80)
    ship = result.result.ship
    assert mirrored_blocks(ship, 1) == mirrored_blocks(ship, -1)
    assert {b.color for b in ship.blocks} == {b.color for b in plain("fighter").ship.blocks}


def test_same_input_same_result():
    wanted = round(plain("miner").values.max_velocity) + 80
    options = InteriorOptions(ship_class="miner")
    again = build_with_targets(HULL, options, Targets(min_speed=wanted))
    first = aimed("miner", min_speed=wanted)
    assert again.result.ship.blocks == first.result.ship.blocks and again.scale == first.scale


def test_the_values_are_those_of_the_returned_ship():
    result = aimed(material=6, min_slots=9)
    assert result.result.values == ship_values(result.result.ship)


def test_agility_words_are_the_slowest_axis():
    result = aimed(min_agility="low")
    found = check(result, "agility")
    assert found.wanted == "low" and found.met
    values = result.result.values
    assert found.reached == min(values.yaw, values.pitch, values.roll) >= AGILITY["low"]


def test_turning_faster_than_the_game_allows_is_impossible():
    assert impossible(InteriorOptions(), Targets(min_agility=(5.0, 1.0, 1.0)))


def test_without_an_interior_there_is_no_speed():
    options = InteriorOptions(enabled=False)
    assert impossible(options, Targets(min_speed=300, min_torpedoes=5, min_slots=3))
    result = build_with_targets(HULL, options, Targets(min_speed=300))
    assert result.result.ship == _bare(HULL).ship and not check(result, "speed").met


@pytest.mark.parametrize("field", [
    "max_credits", "max_material", "min_slots", "min_fighters", "min_torpedoes", "min_speed"])
@pytest.mark.parametrize("value", [-1, math.nan, math.inf, 1e30, "lots", True])
def test_invalid_values_are_refused_in_german(field, value):
    with pytest.raises(ValueError, match="Target"):
        Targets(**{field: value})


@pytest.mark.parametrize("value", ["very", (1.0, 2.0), (-1.0, 0.5, 0.5), (math.nan, 1, 1), 2.0])
def test_invalid_agility_is_refused(value):
    with pytest.raises(ValueError, match="Target"):
        Targets(min_agility=value)


def test_fractional_slots_are_refused():
    with pytest.raises(ValueError, match="whole"):
        Targets(min_slots=2.5)


def test_check_is_called_before_every_build():
    calls = []
    wanted = round(plain().values.max_velocity) + 80
    result = build_with_targets(
        HULL, InteriorOptions(), Targets(min_speed=wanted), check=lambda: calls.append(1))
    assert len(calls) == result.builds > 1
    calls.clear()
    build_with_targets(HULL, InteriorOptions(), Targets(), check=lambda: calls.append(1))
    assert len(calls) == 1


def test_check_stops_between_builds():
    class Stopped(Exception):
        pass

    calls = []

    def stop():
        calls.append(1)
        if len(calls) == 2:
            raise Stopped

    with pytest.raises(Stopped):
        build_with_targets(HULL, InteriorOptions(), Targets(min_speed=600), check=stop)
    assert len(calls) == 2


@pytest.mark.parametrize("ship_class", ["fighter", "freighter"])
def test_the_computer_core_stays_when_a_build_breaks_the_limit(ship_class):
    free = aimed(ship_class, 6, min_slots=8)
    assert any("computer core" in note for note in free.notes)
    limit = free.result.values.money * 1.03
    limited = aimed(ship_class, 6, min_slots=8, max_credits=limit)
    assert check(limited, "slots").met and check(limited, "credits").met
    assert limited.result.values.money <= limit


def highest(result):
    """The highest value that the reason of a missed speed names."""
    return int(re.search(r"at most about (\d+) m/s", check(result, "speed").reason)[1])


def test_the_highest_speed_is_that_with_more_engines():
    best = highest(aimed("freighter", 3, min_speed=5000))
    options = InteriorOptions(ship_class="freighter", material=3, amounts={"Engine": "more"})
    chosen = highest(build_with_targets(HULL, options, Targets(min_speed=5000)))
    assert best == pytest.approx(chosen, rel=0.01)
    largest = build_interior(
        scaled(HULL, 1000 / length(HULL)), options).values.max_velocity
    assert best == pytest.approx(largest, rel=0.01) and best <= largest


def test_a_speed_that_needs_more_engines_is_reached():
    options = InteriorOptions(ship_class="freighter", material=3)
    large = scaled(HULL, 1000 / length(HULL))
    normal = build_interior(large, options).values.max_velocity
    more = build_interior(large, replace(options, amounts={"Engine": "more"})).values.max_velocity
    result = aimed("freighter", 3, min_speed=round((normal + more) / 2))
    assert check(result, "speed").met, check(result, "speed").reason
    assert length(result.result.ship) <= 1000.001


def scaled(ship, factor):
    return replace(ship, blocks=[
        replace(b, lower=tuple(v * factor for v in b.lower),
                upper=tuple(v * factor for v in b.upper)) for b in ship.blocks])


def test_a_huge_ship_shrinks_below_a_tenth():
    huge = scaled(HULL, 2000 / length(HULL))
    result = build_with_targets(huge, InteriorOptions(material=3), Targets(max_credits=50000))
    assert check(result, "credits").met and 25000 < result.result.values.money <= 50000
    assert 5 <= length(result.result.ship) < 200


@pytest.mark.parametrize("long", [2000, 30, 4])
def test_a_limit_that_no_length_keeps_leaves_the_size(long):
    ship = scaled(HULL, long / length(HULL))
    options = InteriorOptions(material=3)
    result = build_with_targets(ship, options, Targets(max_credits=10, min_speed=3000))
    assert result.scale == 1 and length(result.result.ship) == pytest.approx(long)
    assert result.result.ship.blocks == build_interior(ship, options).ship.blocks
    reason = check(result, "credits").reason
    assert f"length {min(long, 5)}" in reason
    # the cost named is that of the smallest ship
    smallest = build_interior(scaled(HULL, min(long, 5) / length(HULL)), options).values.money
    assert int(re.search(r"still ([\d,]+)", reason)[1].replace(",", "")) == pytest.approx(smallest, rel=0.01)
    assert "cannot be kept" in check(result, "speed").reason
    assert not any("change the length" in note for note in result.notes)


def test_the_other_limit_still_holds_beside_one_that_no_length_keeps():
    limit = plain().values.resources / 2
    result = aimed(max_credits=1, max_material=limit)
    assert not check(result, "credits").met and check(result, "material").met
    assert limit / 3 < result.result.values.resources <= limit


def test_a_reason_names_only_the_limit_that_binds():
    values = plain(material=6).values
    result = aimed(material=6, max_credits=1e12, max_material=values.resources, min_slots=12)
    reason = check(result, "slots").reason
    assert "the material limit does" in reason and "cost limit" not in reason
    result = aimed(material=6, max_credits=values.money, max_material=1e12, min_slots=12)
    reason = check(result, "slots").reason
    assert "the cost limit does" in reason and "material limit" not in reason


def test_two_binding_limits_are_plural():
    values = plain(material=6).values
    result = aimed(
        material=6, max_credits=values.money, max_material=values.resources, min_slots=12)
    assert "the cost limit and the material limit do" in check(result, "slots").reason


def test_the_size_is_not_blamed_for_agility_missed_anyway():
    alone = check(aimed(min_agility=(3.95, 3.95, 3.95)), "agility")
    assert not alone.met and "sluggish" not in alone.reason
    both = aimed(min_agility=(3.95, 3.95, 3.95), min_speed=round(plain().values.max_velocity) + 80)
    found = check(both, "agility")
    assert both.scale > 1.1 and not found.met
    assert "sluggish" not in found.reason and "this shape" in found.reason


def test_the_size_is_blamed_for_agility_it_costs():
    start = plain().values
    result = aimed(min_agility=(start.yaw, start.pitch, start.roll), min_speed=1000)
    assert "sluggish" in check(result, "agility").reason


def test_the_hull_is_analysed_once(monkeypatch):
    made = []
    original = layout._Hull.__init__

    def counted(self, *args):
        made.append(1)
        original(self, *args)

    monkeypatch.setattr(layout._Hull, "__init__", counted)
    result = build_with_targets(HULL, InteriorOptions(material=6), Targets(min_slots=9))
    assert result.builds > 1 and len(made) == 1


@pytest.mark.parametrize("ship_class", list(CLASSES))
def test_a_reused_analysis_is_that_of_the_scaled_hull(ship_class):
    options = InteriorOptions(ship_class=ship_class, material=3)
    analysis = layout.Analysis()
    build_interior(HULL, options, analysis)
    armor = CLASSES[ship_class].armor
    for factor in (0.6, 1.37, 12.0):
        ship = scaled(HULL, factor)
        reused, fresh = analysis.hull(ship, armor), layout._Hull(ship, armor)
        for name in ("full", "occupied", "color", "armour", "inner_usable"):
            assert (getattr(reused, name) == getattr(fresh, name)).all(), name
        for name in ("length", "skin", "interior", "volumes"):
            assert getattr(reused, name) == pytest.approx(getattr(fresh, name)), name
        assert check_ship(build_interior(ship, options, analysis).ship) == []
    # doubling is exact in floating point: no tie in the packing falls another way
    double = scaled(HULL, 2)
    assert (build_interior(double, options, analysis).ship.blocks
            == build_interior(double, options).ship.blocks)


def test_a_hull_analysed_much_larger_is_analysed_again():
    analysis = layout.Analysis()
    large = analysis.hull(scaled(HULL, 10), "low")
    assert analysis.hull(HULL, "low").grid.lines[0][-1] == pytest.approx(5)
    assert len(analysis.hulls) == 2 and analysis.hulls[0][1] is large


def test_a_level_with_far_too_many_blocks_is_not_tried_again():
    analysis = layout.Analysis()
    analysis.note(3, MAX_BLOCKS + 1)
    assert not analysis.crowded
    analysis.note(3, round(1.2 * MAX_BLOCKS))
    assert analysis.crowded == {3: round(1.2 * MAX_BLOCKS)}


def test_a_limit_that_leaves_room_without_any_gain_is_still_the_reason():
    tiny = scaled(HULL, 4 / length(HULL))
    options = InteriorOptions(ship_class="fighter", material=3)
    limit = 2.9 * build_interior(tiny, options).values.resources
    result = build_with_targets(tiny, options, Targets(max_material=limit, min_slots=5))
    found = check(result, "slots")
    assert check(result, "material").met and not found.met
    assert "the material limit does" in found.reason


def test_the_resources_add_up_and_scale_with_the_ship():
    values = plain().values
    assert values.by_material[1] > 0 and values.by_material[0] > 0  # dampeners are of iron
    assert sum(values.by_material) == values.resources
    ship = plain().ship
    assert Resized(ship).at(1.5).by_material == ship_values(scaled(ship, 1.5)).by_material


def test_a_limit_for_one_resource_shrinks_the_ship():
    titanium = plain().values.by_material[1]
    result = aimed(max_titanium=titanium / 2, max_iron=1e6)
    assert all(c.met for c in result.checks) and result.scale < 1
    assert check(result, "titanium").reached == result.result.values.by_material[1] <= titanium / 2


def test_a_resource_that_the_ship_needs_cannot_be_forbidden():
    found = check(aimed(max_titanium=0), "titanium")
    assert not found.met and "Titanium" in found.reason
    assert check(aimed(max_avorion=0), "avorion").met
