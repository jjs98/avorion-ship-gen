import pytest

from avogen.calibration import probes
from avogen.calibration.server import CalibrationError
from avogen.shipfile import ship_to_xml


def test_volume_exponent():
    assert probes.volume_exponent([1, 2, 4], [5, 40, 320]) == pytest.approx(1.0)
    assert probes.volume_exponent([1, 2, 4], [5, 20, 80]) == pytest.approx(2 / 3)


def test_cube_probe():
    b = probes.cube_probe(3, 2, 4.0).blocks[0]
    assert b.size == (4.0, 4.0, 4.0) and (b.type, b.material, b.parent) == (3, 2, -1)


def test_block_type_names(tmp_path):
    html = tmp_path / "e.html"
    html.write_text("<p>enum BlockShading </p><p>Cargo</p><p>enum BlockType </p><p>Hull</p>"
                    "<p>Engine</p><p>enum BlockType2 </p><p>Other</p>")
    assert probes.read_block_type_names(html) == {
        "BlockType": ["Hull", "Engine"],
        "BlockType2": ["Other"],
    }


def test_measure_plans_merges_records_and_fills_unread_values(monkeypatch):
    records = [
        {"kind": "plan", "id": "a", "money": 1},
        {"kind": "plan", "id": "b", "money": 2},
        {"kind": "ship", "id": "b", "sockets": 4},
        {"kind": "ship", "id": "a", "sockets": 5, "yaw": 0.5},
        {"kind": "done"},
    ]
    monkeypatch.setattr(probes, "run_probe", lambda input_lua: records)
    a, b = probes.measure_plans([{"id": "a", "xml": "<x/>"}, {"id": "b", "xml": "<x/>"}])
    assert (a["id"], a["money"], a["sockets"], a["yaw"], a["max_velocity"]) == ("a", 1, 5, 0.5, None)
    assert (b["id"], b["money"], b["sockets"], b["yaw"]) == ("b", 2, 4, None)


def test_measure_plans_reports_server_errors(monkeypatch):
    records = [{"kind": "error", "id": "a", "message": "kaputt"}, {"kind": "done"}]
    monkeypatch.setattr(probes, "run_probe", lambda input_lua: records)
    with pytest.raises(CalibrationError, match="kaputt"):
        probes.measure_plans([{"id": "a", "xml": "<x/>"}])


@pytest.mark.game
def test_measurements_are_repeatable():
    ship = {"id": "a", "xml": ship_to_xml(probes.cube_probe(3, 0, 4.0))}
    first = probes.measure_plans([ship])
    assert first == probes.measure_plans([ship])
    assert first[0]["sockets"] is not None and first[0]["money"] > 0
