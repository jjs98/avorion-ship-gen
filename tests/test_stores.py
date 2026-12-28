"""Hangar space of fighters and storage of torpedoes, as recorded in the game."""

import json

from avogen.calibration import components, stores

RECORD = {
    "diameter_range": [1.0, 3.0],
    "fighters": [[1.0, 5.0], [2.0, 11.0]],
    "torpedoes": [["Orca", "Nuclear", 1.0], ["Hawk", "Anti-Matter", 25.0]],
    "hangar": {"space": 100.0, "free_before": 100.0, "free_after": 89.0, "volume": 11.0},
    "storage": {"free_before": 50.0, "free_after": 25.0, "size": 25.0},
}


def test_record_becomes_round_3():
    found = stores.evaluate(RECORD)
    assert found["fighter_volume"] == [{"diameter": 1.0, "volume": 5.0}, {"diameter": 2.0, "volume": 11.0}]
    assert found["torpedo_size"]["Hawk"]["Anti-Matter"] == 25.0
    assert found["confirmed"] == {"hangar": True, "torpedo_storage": True}


def test_data_file_holds_the_sizes():
    content = json.loads(components.OUTPUT.read_text(encoding="utf-8"))["round_3"]
    assert len(content["fighter_volume"]) == 5
    assert len(content["torpedo_size"]) == 9
    assert content["confirmed"] == {"hangar": True, "torpedo_storage": True}
