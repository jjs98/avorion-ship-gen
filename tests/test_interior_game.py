"""Generated ships checked in the game. The unit tests read records as the eich server writes them."""

import pytest

from avogen.blockshapes import block_vertices
from avogen.build.blocks import check_ship, link
from avogen.calibration import server
from avogen.calibration import ship_checks as checks
from avogen.interior.layout import build_interior
from avogen.interior.options import OPTIONAL, EXTRAS, InteriorOptions
from avogen.interior.values import measured_values
from avogen.shipfile import Block, Ship

GREY, RED = "ff808080", "ffc03020"


def block(lower, upper, type_id=1, look=1, up=3, color=GREY):
    return Block(0, -1, tuple(map(float, lower)), tuple(map(float, upper)), type_id, 1, look, up, color)


def record_of(ship):
    return {"blocks": [
        [b.id, b.parent, b.type, b.material, b.color, b.color, *b.lower, *b.upper, b.look, b.up]
        for b in ship.blocks
    ]}


def two_blocks():
    return Ship([block((0, 0, 0), (2, 2, 2)), Block(1, 0, (2, 0, 0), (4, 2, 2), 8, 3, 1, 3, RED)])


def test_loaded_blocks_are_compared_field_by_field():
    ship = two_blocks()
    record = record_of(ship)
    assert checks.differences(ship, record) == []
    record["blocks"][1][4] = "ff000000"
    assert checks.differences(ship, record) == ["Block 1: color ffc03020 -> ff000000"]
    del record["blocks"][1]
    assert checks.differences(ship, record) == ["Block 1: missing in the game"]


def test_orientation_is_only_dropped_where_it_means_nothing():
    plain = Ship([block((0, 0, 0), (2, 2, 2), 1, 3, 5)])
    record = record_of(plain)
    record["blocks"][0][12:14] = [5, 3]  # the game's own default: looking to +z, up +y
    assert checks.differences(plain, record) == []
    gyro = Ship([block((0, 0, 0), (2, 2, 2), 14, 3, 5)])
    record = record_of(gyro)
    record["blocks"][0][12:14] = [5, 3]
    assert checks.differences(gyro, record) == ["Block 0: look 3 -> 5", "Block 0: up 5 -> 3"]


def test_connection_errors_of_the_log_become_records():
    log = 'x\ngap: Error while reassigning parents for part: Found a group of blocks\nAVOCAL|{"kind":"done"}\n'
    assert server.parse_records(log) == [
        {"kind": "log", "message": "gap: Error while reassigning parents for part: Found a group of blocks"},
        {"kind": "done"},
    ]


def test_overlapping_boxes_of_shaped_blocks_are_counted():
    ship = Ship([
        block((0, 0, 0), (2, 2, 2), 100), block((0, 0, 0), (2, 2, 2), 100),
        block((2, 0, 0), (4, 2, 2)),
    ])
    assert checks.overlapping_pairs(ship) == 1


def test_values_are_compared_with_the_rounding_of_the_display():
    found = checks.compare({"yaw": 0.204, "mass": 110.0, "sockets": 5}, {"yaw": 0.2, "mass": 100.0, "sockets": 4})
    assert found["yaw"]["off"] == 0
    assert found["mass"]["off"] == pytest.approx(0.1)
    assert found["sockets"]["off"] == 1


def test_hangar_start_is_placed_on_a_face_of_its_block():
    ship = Ship([block((0, 0, 0), (4, 4, 4), 10), block((0, 0, -2), (4, 4, 0))])
    found = checks.doors(ship, [[2, 2, 5]])
    assert found == [{"face": "+z", "distance": 1.0, "free_ahead": True}]
    assert checks.doors(ship, [[2, 2, -3]]) == [{"face": "-z", "distance": 3.0, "free_ahead": False}]


def small_hull():
    """A hull of boxes with two wedges that share one bounding box and make up a box."""
    parts = [block((-10, -6, -24), (10, 6, 0)), block((-10, -6, 0), (10, 6, 24), color=RED)]
    wedges = [
        block((-4, -2, 24), (4, 2, 30), 100, look, up, RED)
        for look, up in checks.complementary_wedges()
    ]
    parts += wedges
    return link(parts, [(b.lower, b.upper, block_vertices(b)) for b in parts])


def test_complementary_wedges_share_a_box_without_overlapping():
    hull = small_hull()
    assert check_ship(hull) == []
    assert checks.overlapping_pairs(hull) == 1


@pytest.mark.game
def test_generated_ship_in_the_game():
    options = InteriorOptions(
        material=3, extras=frozenset(EXTRAS), select=dict.fromkeys(OPTIONAL, True))
    ship = build_interior(small_hull(), options).ship
    assert checks.overlapping_pairs(ship) >= 1
    record = checks.run({"small": ship})["ships"]["small"]

    assert checks.differences(ship, record) == []
    assert not record.get("loose")
    assert record["flown"]["blocks"] == len(ship.blocks)
    assert record["flown"]["wreckage"] == 0
    assert record["flown"]["speed"] == pytest.approx(record["craft"]["MaxVelocity"], rel=0.05)

    values = measured_values(ship)
    found = checks.compare(checks.predicted(values), checks.measured(record))
    assert {k: v for k, v in found.items() if k in checks.EXACT and v["off"]} == {}
    assert {k: v for k, v in found.items() if k not in checks.EXACT and v["off"] > 0.05} == {}
    assert record["craft"]["ProducedEnergy"] > record["craft"]["RequiredEnergy"]
    assert record["crew_ideal"]["size"] <= record["quarters"]
    assert any(door["free_ahead"] for door in checks.doors(ship, record["hangar_starts"]))
