import json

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


def test_fit_box_with_ship_base():
    # Generator energyYield, iron: every ship has 5e8 without any generator
    values = [1.1e9, 5.3e9, 3.89e10]
    k, t = probes.fit_box([2, 4, 8], values, base=5e8)
    assert (k, t) == pytest.approx((75e6, 0))
    assert probes.volume_exponent([2, 4, 8], [v - 5e8 for v in values]) == pytest.approx(1.0)


def test_fit_box_with_wall_thickness():
    # CargoBay cargoHold: only the inner volume counts
    values = [11.8125, 150.0625, 1476.5625]
    k, t = probes.fit_box([2, 4, 8], values)
    assert (k, t) == pytest.approx((3.5, 0.5))
    assert probes.volume_exponent([e - t for e in (2, 4, 8)], values) == pytest.approx(1.0)


def test_predict_counts_base_once_and_wall_per_block():
    blocks = [(3, 5, 10), (4, 4, 4)]
    assert probes.predict(blocks, 0.5, 0.5, base=100) == pytest.approx(100 + 53.4375 + 21.4375)


def test_socket_thresholds():
    samples = [(50, 1), (70, 2), (90, 2), (130, 4)]
    two, three, four, five = probes.socket_thresholds(samples)[:4]
    assert two == {"sockets": 2, "processing_power": 70, "below": 50, "bracket_width": 20}
    assert (three["processing_power"], three["below"]) == (130, 90)
    assert (four["processing_power"], four["below"]) == (130, 90)
    assert (five["processing_power"], five["below"], five["bracket_width"]) == (None, 130, None)
    assert [t["sockets"] for t in probes.socket_thresholds(samples)] == list(range(2, 16))


@pytest.mark.game
def test_measurements_are_repeatable():
    ship = {"id": "a", "xml": ship_to_xml(probes.cube_probe(3, 0, 4.0))}
    first = probes.measure_plans([ship])
    assert first == probes.measure_plans([ship])
    assert first[0]["sockets"] is not None and first[0]["money"] > 0


def test_committed_measurements_carry_the_caveats(monkeypatch):
    monkeypatch.setattr(probes, "_from_log", lambda pattern: "Veteran")
    path = probes.DATA_DIR / "measurements.json"
    notes = json.loads(path.read_text(encoding="utf-8"))["conditions"]["notes"]
    assert notes == probes._conditions()["notes"]
    text = " ".join(notes)
    for fact in ("SUM over x/y/z", "block shape", "orientation", "0.2", "7.5", "floor(0.75*V)+1"):
        assert fact in text
