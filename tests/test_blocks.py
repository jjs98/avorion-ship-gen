"""The check of a ship, and that the game sees its blocks as we do."""

import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from avogen.blockshapes import block_vertices
from avogen.build.blocks import MAX_BLOCKS, check_ship
from avogen.calibration.probes import measure_plans
from avogen.model.parts import Model
from avogen.shipfile import Block, Ship, ship_to_xml

FIXTURES = Path(__file__).parent / "fixtures"
WHITE = "ffffffff"


def test_fixture_matches_block_vertices():
    generator = runpy.run_path(str(FIXTURES / "make_block_vertices.py"))
    data = json.loads((FIXTURES / "block_vertices.json").read_text())
    assert len(data["cases"]) == 8 * 24
    assert data["cases"] == json.loads(json.dumps(generator["cases"]()))


def block(id, parent, lower, upper, type=1, look=1, up=3):
    return Block(id, parent, lower, upper, type, 0, look, up, WHITE)


def test_check_ship_finds_faults():
    root = block(0, -1, (0, 0, 0), (1, 1, 1))
    good = block(1, 0, (1, 0, 0), (2, 1, 1))
    assert check_ship(Ship([root, good])) == []

    def says(text, *blocks):
        assert any(text in error for error in check_ship(Ship(list(blocks))))

    says("keine Blöcke")
    says("überlappen", root, replace(good, lower=(0.5, 0, 0)))
    says("berührt", root, replace(good, lower=(1.5, 0, 0)))
    says("berührt", root, replace(good, lower=(1, 1, 1), upper=(2, 2, 2)))  # edge only
    says("Größe", root, replace(good, upper=(1, 1, 1)))
    says("Achse", root, replace(good, look=2, up=3))
    says("Wurzel", root, replace(good, parent=-1))
    says("fehlt", root, replace(good, parent=7))
    says("doppelt", root, replace(good, id=0))
    nan = float("nan")
    says("Koordinate", root, replace(good, upper=(nan, 1, 1)))
    says("Koordinate", replace(root, lower=(nan,) * 3, upper=(nan,) * 3))
    # two blocks that are each other's parent
    third = block(2, 1, (2, 0, 0), (3, 1, 1))
    says("nicht am Baum", root, replace(good, parent=2), third)


def chain(count, color=lambda i: WHITE):
    return Ship([
        replace(block(i, i - 1, (i, 0, 0), (i + 1, 1, 1)), color=color(i)) for i in range(count)
    ])


def test_check_ship_limits_colours_and_blocks():
    assert check_ship(chain(8, lambda i: f"ff00000{i}")) == []
    assert any("Farben" in e for e in check_ship(chain(9, lambda i: f"ff00000{i}")))
    assert any("Zu viele" in e for e in check_ship(chain(MAX_BLOCKS + 1)))


def edge_with_face(z, points):
    """A wedge in the box z..z+1 whose face at its lower z has exactly these (x, y) corners."""
    for look in range(6):
        for up in range(6):
            if look // 2 != up // 2:
                candidate = block(1, 0, (0, 0, z), (1, 1, z + 1), type=100, look=look, up=up)
                if {(x, y) for x, y, at in block_vertices(candidate) if at == z} == points:
                    return candidate
    raise AssertionError("no such orientation")


def test_touching_needs_a_common_area():
    # the upper face of the default wedge is the triangle below the diagonal
    wedge = block(0, -1, (0, 0, 0), (1, 1, 1), type=100)
    assert {(x, y) for x, y, z in block_vertices(wedge) if z == 1} == {(0, 0), (1, 0), (1, 1)}
    same = edge_with_face(1, {(0, 0), (1, 0), (1, 1)})
    assert check_ship(Ship([wedge, same])) == []
    # the complementary triangle shares only the diagonal, although the boxes share a face
    complement = edge_with_face(1, {(0, 0), (0, 1), (1, 1)})
    assert any("berührt" in error for error in check_ship(Ship([wedge, complement])))


def test_overlap_uses_the_exact_shape():
    def overlaps(a, b):
        return any("überlappen" in error for error in check_ship(Ship([a, b])))

    # the default wedge drops the corners at low x and high y; its complement is that half
    wedge = block(0, -1, (0, 0, 0), (1, 1, 1), type=100)
    rest = {(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 1, 0), (1, 1, 1)}
    complement = next(
        other for look in range(6) for up in range(6) if look // 2 != up // 2
        for other in [block(1, 0, (0, 0, 0), (1, 1, 1), type=100, look=look, up=up)]
        if set(block_vertices(other)) == rest)
    assert not overlaps(wedge, complement)
    assert overlaps(wedge, replace(wedge, id=1, parent=0))


@pytest.mark.game
def test_game_loads_a_built_ship_completely():
    model = Model()
    model.ball((0, 0, 0), (3, 2, 6))
    model.tube("z", [(-9, 0, 0, 1), (-4, 0, 0, 2)])
    model.prism("y", [(1, -3), (1, 2), (7, -3)], -.3, .3, mirror=True)
    ship = model.ship(30)
    [record] = measure_plans([{"id": "ship", "xml": ship_to_xml(ship)}])

    points = [np.asarray(block_vertices(block), float) for block in ship.blocks]
    size = np.ptp(np.concatenate(points), axis=0)
    volume = sum(ConvexHull(p).volume for p in points)
    stats = record["stats"]
    assert [stats["width"], stats["height"], stats["length"]] == pytest.approx(size, rel=1e-3)
    # a block the game drops or turns differently would change the volume
    assert stats["volume"] == pytest.approx(volume, rel=1e-3)
