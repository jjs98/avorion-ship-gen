"""Evaluation of the component measurements; the sample numbers were recorded in the game."""

import json
import math

import pytest

from avogen.calibration import components, probes

VOLUMES = [64, 512, 4096, 32768]
DATA = probes.DATA_DIR / "components.json"


def data():
    return json.loads(DATA.read_text(encoding="utf-8"))


def test_allowed_materials_reads_what_force_material_left():
    # Academy (type 57) becomes blank hull (2) below Trinium
    record = {"allowed": [2, 2, 2, 57, 57, 57, 57]}
    assert components.allowed_materials(record, 57) == [3, 4, 5, 6]


def test_fit_ceil_finds_the_volume_per_crew_member():
    assert components.fit_ceil(VOLUMES, [1, 6, 46, 365]) == 90  # engineers of engines
    assert components.fit_ceil(VOLUMES, [1, 4, 28, 219]) == 150  # engineers of thrusters
    assert components.fit_ceil(VOLUMES, [1, 1, 7, 55]) == 600  # mechanics of hull
    # one member at any size is the minimum every ship needs, not a need of the block
    assert components.fit_ceil(VOLUMES, [1, 1, 1, 1]) == 0


def test_fit_floor_finds_the_volume_per_place():
    assert components.fit_floor(VOLUMES, [37, 273, 2159, 17250], base=4) == 1.9  # quarters
    assert components.fit_floor(VOLUMES, [6, 53, 431, 3449]) == 9.5  # academy


def test_fit_log_of_the_jump_range():
    a, b = components.fit_log(VOLUMES, [5.12, 8.24, 11.36, 14.48])
    assert b == pytest.approx(1.5, abs=0.01)
    assert a + b * math.log(1024) == pytest.approx(9.28, abs=0.01)  # two cores of 512


def test_fit_speed():
    thrusts = [2e6, 1.6e7, 1.28e8, 1.024e9, 8.192e9, 6.5536e10, 5.24288e11]
    speeds = [93.23, 170.55, 337.47, 538.86, 745.95, 953.79, 1161.72]
    speed = components.fit_speed(thrusts, speeds)
    assert (speed["base"], speed["slope"]) == pytest.approx((75, 100), rel=1e-3)
    assert speed["scale"] == pytest.approx(1e7, rel=1e-3)


def test_fit_inertia():
    # (mass, size, centre relative to the centre of mass) per block and the game's inertia
    hull, pod = 15360, 960
    ships = [
        ([(hull, (8, 8, 8), (0, 0, 0)), (pod, (4, 4, 4), (0, 0, z)), (pod, (4, 4, 4), (0, 0, -z))], i)
        for z, i in ((8, (24.96e6, 24.96e6, 12.672e6)), (16, (61.824e6, 61.824e6, 12.672e6)))
    ]
    own, offset = components.fit_inertia(ships)
    assert (own, offset) == pytest.approx((6.25, 100), rel=1e-3)


def test_thruster_force_splits_by_the_inverse_edges():
    block = ["Thruster", 1, [0, 0, 0], [2, 4, 8]]
    force = components.axis_force(block, {"1": 1.5e6})
    assert force == pytest.approx((54.86e6, 27.43e6, 13.71e6), rel=1e-3)


@pytest.mark.parametrize("look, axis", [(0, 0), (1, 0), (3, 1), (4, 2)])
def test_directional_force_and_gyro_follow_look(look, axis):
    for name in ("DirectionalThruster", "Gyro"):
        force = components.axis_force([name, 1, [0, 0, 0], [4, 4, 4], look, 1 if look // 2 else 3], {"1": 2.0})
        assert force == tuple(128.0 if a == axis else 0.0 for a in range(3))


def test_file_names_every_component_with_the_required_fields():
    content = data()
    assert set(content["components"]) == set(components.COMPONENTS)
    fields = {
        "type", "materials", "stat", "k", "t", "density", "durability", "money", "resources",
        "crew", "quarters", "orientation", "exposed",
    }
    for name, entry in content["components"].items():
        assert fields <= set(entry), name
        for key in ("density", "durability", "money", "resources"):
            assert set(entry[key]) == {str(m) for m in entry["materials"]}, (name, key)
    assert content["unknown"] and all(u["what"] and u["reason"] for u in content["unknown"])
    assert content["components"]["Armor"]["materials"] == [0, 1, 3, 5]
    assert content["components"]["Academy"]["materials"] == [3, 4, 5, 6]


def test_predictions_of_the_check_ships_stay_within_five_percent():
    content = data()
    assert len(content["checks"]) == 3
    for check in content["checks"]:
        predicted = components.predict_ship(check["blocks"], content)
        measured = check["measured"]
        assert set(measured) >= {
            "mass", "max_velocity", "acceleration", "brake", "yaw", "pitch", "roll", "processing_power",
            "energy_produced", "energy_required", "engineers", "mechanics", "crew_places", "money",
        }
        for key, value in measured.items():
            # the game shows turn rates with two decimals
            assert predicted[key] == pytest.approx(value, rel=0.05, abs=0.006), (check["name"], key)
        assert predicted["sockets"] == check["sockets"]


@pytest.mark.game
def test_new_blocks_are_measured_and_predicted_in_the_game(tmp_path, monkeypatch):
    monkeypatch.setattr(components, "RAW_FILE", tmp_path / "raw.json")
    components.collect()
    content = components.evaluate(json.loads((tmp_path / "raw.json").read_text(encoding="utf-8")))
    stored = data()
    assert {n: c["materials"] for n, c in content["components"].items()} == {
        n: c["materials"] for n, c in stored["components"].items()
    }
    for check in content["checks"]:
        predicted = components.predict_ship(check["blocks"], stored)
        for key, value in check["measured"].items():
            assert predicted[key] == pytest.approx(value, rel=0.05, abs=0.006), (check["name"], key)
