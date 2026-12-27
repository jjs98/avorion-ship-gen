import json
import os
from pathlib import Path

import pytest

from avogen.blockshapes import block_vertices, rotation, shape_of
from avogen.calibration import probes, shapes
from avogen.calibration.server import CalibrationError
from avogen.shipfile import Block, ShipFormatError, read_ship

DATA = Path(__file__).resolve().parents[1] / "data"
TYPES = DATA / "block_types.json"
SHAPES = DATA / "block_shapes.json"
OWN_SHIPS = sorted((Path(os.environ.get("APPDATA", "")) / "Avorion/ships").glob("*.xml"))


def make_block(type, look=1, up=3, lower=(0, 0, 0), upper=(2, 4, 6)):
    return Block(
        id=0, parent=-1, lower=lower, upper=upper, type=type,
        material=0, look=look, up=up, color="ff808080",
    )


def test_edge_default_orientation_drops_the_two_low_x_high_y_corners():
    block = make_block(type=100, look=1, up=3, lower=(0, 0, 0), upper=(2, 4, 6))
    assert set(block_vertices(block)) == {
        (0, 0, 0), (0, 0, 6), (2, 0, 0), (2, 0, 6), (2, 4, 0), (2, 4, 6)}


def test_turned_edge():
    # up = -y mirrors the default edge top to bottom (and z, which an edge does not show)
    block = make_block(type=100, look=1, up=2)
    assert set(block_vertices(block)) == {
        (0, 4, 0), (0, 4, 6), (2, 4, 0), (2, 4, 6), (2, 0, 0), (2, 0, 6)}


def test_unknown_type_is_a_box():
    assert shape_of(99999) == "Box" and shape_of(0) == "Box"


def test_every_type_has_a_shape():
    types = json.loads(TYPES.read_text())
    measured = json.loads(SHAPES.read_text())
    ids = {str(t) for t in types.values()} | {"0"}
    assert ids <= set(measured["types"])
    assert ids <= set(measured["volume_factors"])


def test_look_and_up_on_the_same_axis_is_an_error():
    with pytest.raises(ValueError):
        rotation(1, 0)


@pytest.mark.parametrize("look,up", [(-1, 3), (1, 6)])
def test_unknown_axis_code_is_an_error(look, up):
    with pytest.raises(ValueError):
        rotation(look, up)


def test_default_orientation_is_the_identity():
    assert rotation(1, 3) == ((1, 0, 0), (0, 1, 0), (0, 0, 1))


@pytest.mark.skipif(not OWN_SHIPS, reason="keine Avorion-Schiffe auf diesem Rechner")
@pytest.mark.parametrize("path", OWN_SHIPS, ids=lambda p: p.stem)
def test_vertices_of_real_ships_stay_inside_their_box(path):
    try:
        ship = read_ship(path)
    except ShipFormatError:
        pytest.skip("Schiffsdatei ist nicht lesbar")
    for block in ship.blocks:
        vertices = block_vertices(block)
        assert len(vertices) >= 4
        for vertex in vertices:
            assert all(v in (lo, hi) for v, lo, hi in zip(vertex, block.lower, block.upper))


@pytest.mark.parametrize("name", ["Box", "Edge", "Corner", "TwistedCorner1"])
def test_fit_finds_the_corners_of_a_shape_from_its_hits(name):
    corners = json.loads(SHAPES.read_text())["corners"]
    rays = shapes.rays(shapes.HALF)
    hits = shapes.hit_distances(shapes.corner_points(corners[name], shapes.HALF), rays)
    assert shapes.best_fit(hits, rays, shapes.all_corner_sets(), shapes.HALF) == (tuple(corners[name]), 1.0)


def test_too_many_ships_for_the_grid_is_an_error():
    scans = [{"id": str(i), "xml": ""} for i in range(344)]
    with pytest.raises(CalibrationError, match="343"):
        probes._probe(scans=scans)


def test_only_the_known_types_are_unmeasurable_and_every_shape_matches_its_name():
    measured = json.loads(SHAPES.read_text())
    holo = {"190", "191", "192", "193", "194", "199", "200", "203"}
    assert set(measured["unfitted"]) == holo | {"500"}
    assert set(measured["assumed"]) == holo | {"500"}
    names = {0: "Typ 0", **{type_id: name for name, type_id in json.loads(TYPES.read_text()).items()}}
    by_name = ("TwistedCorner1", "TwistedCorner2", "FlatCorner", "InnerCorner", "OuterCorner", "Corner", "Edge")
    for type_id, name in names.items():
        expected = next((shape for shape in by_name if shape in name), "Box")
        assert measured["types"][str(type_id)] == expected, name


def test_wrong_number_of_hits_is_an_error(monkeypatch):
    monkeypatch.setattr(probes, "_probe", lambda **kwargs: [{"kind": "scan", "id": "a", "hits": [1.0]}])
    with pytest.raises(CalibrationError, match="Strahlen"):
        shapes.scan({"a": shapes.single_block(1)}, shapes.HALF)
