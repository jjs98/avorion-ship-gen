"""Ships modelled from basic shapes."""

import math

import numpy as np
import pytest
from PIL import Image

from avogen.build.blocks import TURRET_BASE
from avogen.build.blocks import BuildError, check_ship
from avogen import cli as commands
from avogen.model import picture
from avogen.model.parts import Model, Piece, _halved, _meet, _split, _without, circle, rounded

WEDGE = Piece((0, 0, 0), (4, 2, 1), "a0a0a0", "hull", "Edge", (1, 1, 0))


def volume(pieces):
    share = {"Box": 1, "Edge": 1 / 2, "Corner": 1 / 6, "InnerCorner": 5 / 6}
    return sum(math.prod(np.subtract(p.upper, p.lower)) * share[p.shape] for p in pieces)


@pytest.mark.parametrize("empty", [(1, 1, 0), (-1, 1, 0), (1, -1, 0), (0, -1, -1), (-1, 0, 1)])
@pytest.mark.parametrize("axis", range(3))
def test_a_wedge_is_cut_exactly(empty, axis):
    wedge = Piece((0, 0, 0), (4, 2, 1), "", "hull", "Edge", empty)
    parts = _split(wedge, axis, 0.3 * wedge.upper[axis])
    assert volume(parts) == pytest.approx(volume([wedge]))
    assert not any(_meet(a, b) for i, a in enumerate(parts) for b in parts[i + 1:])
    # nothing sticks out: the other half of the box stays free
    other = Piece((0, 0, 0), (4, 2, 1), "", "hull", "Edge", tuple(-e for e in empty))
    assert not any(_meet(p, other) for p in parts)


@pytest.mark.parametrize("shape", ["Corner", "InnerCorner"])
@pytest.mark.parametrize("empty", [(1, 1, 1), (-1, 1, -1)])
def test_a_corner_is_halved_exactly(shape, empty):
    piece = Piece((0, 0, 0), (4, 2, 1), "", "hull", shape, empty)
    assert volume(_halved(piece)) == pytest.approx(volume([piece]))


def test_a_box_fills_the_free_half_of_a_wedge():
    rest = _without(Piece((0, 0, 0), (4, 2, 1), "", "hull"), [WEDGE])
    assert volume(rest) == pytest.approx(4)
    # also if it only covers a part of it
    rest = _without(Piece((1, 0.5, 0), (5, 2, 1), "", "hull"), [WEDGE])
    assert not any(_meet(p, WEDGE) for p in rest)
    # what the wedge fills above y = 0.5 and beyond x = 1: a triangle of 2 x 1
    assert volume(rest) == pytest.approx(4 * 1.5 - 1)


def test_a_circle_becomes_a_prism_with_its_area():
    model = Model()
    model.prism("z", circle(0, 0, 2, sides=24), 0, 3)
    assert volume(model.pieces) == pytest.approx(3 * 24 * 4 * math.tan(math.pi / 24))


@pytest.mark.parametrize("radius, flat", [(1, ""), ((1, 1, 4), "-z"), ((1, 1, 0), ""), (9, "-y")])
def test_a_box_gets_round_edges(radius, flat):
    model = Model(raster=0.05)
    model.box((-3, 3), (-2, 2), (-8, 8), round=radius, flat=flat)
    assert 0.5 * 6 * 4 * 16 < volume(model.pieces) < 0.99 * 6 * 4 * 16
    ship = model.ship()
    assert check_ship(ship) == [] and len(ship.blocks) < 130
    size = [max(b.upper[a] for b in ship.blocks) - min(b.lower[a] for b in ship.blocks) for a in range(3)]
    assert size == pytest.approx([6, 4, 16])


def test_a_flat_side_stays_whole():
    model = Model()
    model.box((-3, 3), (-2, 2), (-8, 8), round=(0, 0, 3), flat="-z")
    assert volume(model.pieces) == pytest.approx(6 * 4 * 16)  # nothing to round along one axis
    model = Model()
    model.box((-3, 3), (-2, 2), (-8, 8), round=(0, 1, 3), flat="-z")
    rear = [p for p in model.pieces if p.lower[2] == -8]
    assert sum(p.upper[1] - p.lower[1] for p in rear if p.shape == "Box") > 2
    assert volume(model.pieces) < 6 * 4 * 16


def test_an_outline_gets_round_corners():
    square = [(0, 0), (4, 0), (4, 4), (0, 4)]
    assert rounded(square, 0) == square
    found = rounded(square, [1, 0, 0, 9], steps=3)
    assert len(found) == 4 + 2 + 4 and (4, 0) in found and (0, 0) not in found
    assert found[0] == (0, 1) and found[3] == (1, 0)


def test_a_leaning_strut_has_its_area():
    model = Model()
    model.prism("z", [(0, 0), (1, 0), (5, 4), (4, 4)], 0, 1)
    assert volume(model.pieces) == pytest.approx(4)


def test_a_ball_is_whole_and_can_be_halved():
    whole, half = Model(), Model()
    whole.ball((1, 2, 3), 2)
    half.ball((1, 2, 3), 2, keep="+z")
    # its flat sides touch the ball, so it is a little larger
    assert 1 < volume(whole.pieces) / (4 / 3 * math.pi * 8) < 1.1
    assert volume(half.pieces) == pytest.approx(volume(whole.pieces) / 2)
    assert min(p.lower[2] for p in half.pieces) == 3


def small_ship():
    model = Model("c0c4c8", raster=0.1)
    model.tube("z", [(-10, 0, 0, 1), (-4, 0, 0, 2), (5, 0, 0, 2)])
    model.ball((0, 0, 5), 2, "3080ff", "glass", keep="+z")
    model.prism("y", [(1.5, -6), (1.5, 2), (7, -5), (7, -7)], -0.3, 0.3, mirror=True)
    model.prism("z", circle(5, 0, 0.8), -8, -2, mirror=True)
    model.paint((-9, 9), (-9, 9), (-3, -2.5), "ff0000")
    model.box((-0.6, 0.6), (-0.6, 0.6), (-10.4, -10), "20a0ff", "glow")
    model.turret(0, 2, 0, 1)
    return model


def test_parts_that_reach_into_each_other_make_a_valid_ship():
    ship = small_ship().ship(40)
    assert check_ship(ship) == []
    size = np.ptp([v for b in ship.blocks for v in (b.lower, b.upper)], axis=0)
    assert size[2] == pytest.approx(40, abs=1e-3)
    assert {"ffc0c4c8", "ff3080ff", "ffff0000", "ff20a0ff"} == {b.color for b in ship.blocks}
    assert sum(b.type == TURRET_BASE for b in ship.blocks) == 1
    # mirrored, up to some cuts where parts meet
    places = {(round(b.lower[0], 3), *b.lower[1:]) for b in ship.blocks}
    twins = sum((round(-b.upper[0], 3), *b.lower[1:]) in places for b in ship.blocks)
    assert twins > 0.95 * len(ship.blocks)


def test_the_raster_keeps_the_edges_together():
    model = Model(raster=0.25)
    model.tube("z", [(0, 0, 0, 1), (9, 0.3, 0.2, 3)])
    model.ball((0, 0, 9), 3, keep="+z")
    edges = np.array([v for p in model.pieces for v in (*p.lower, *p.upper)]) / 0.25
    assert np.abs(edges - np.round(edges)).max() < 1e-6
    assert check_ship(model.ship()) == []


def test_loose_parts_are_named():
    model = Model()
    model.box((-1, 1), (-1, 1), (0, 5))
    model.box((3, 4), (-1, 1), (0, 5))
    with pytest.raises(BuildError, match=r"is loose: 1 blocks from \[3\.0"):
        model.ship()


def test_cut_makes_room():
    model = Model()
    model.box((-2, 2), (-2, 2), (-2, 2))
    model.cut((-1, 1), (-1, 1), (0, 9))
    assert volume(model.pieces) == pytest.approx(64 - 8)
    assert check_ship(model.ship()) == []


SCRIPT = '''
from avogen.model.parts import Model
m = Model("c0c4c8", raster=.1)
m.box((-3, 3), (-1.5, 1.5), (-8, 6))
m.prism("y", [(-3, 6), (3, 6), (0, 10)], -1.5, 1.5)
m.turret(0, 1.5, 0, 1)
ship = {"length": 40, "ship_class": "freighter"}
templates = {"top": "top.png"}
'''


def test_the_commands_make_a_finished_ship(tmp_path, capsys):
    script = tmp_path / "ship.py"
    script.write_text(SCRIPT, encoding="utf-8")
    Image.new("RGB", (50, 40), "red").save(tmp_path / "top.png")
    assert commands.main(["preview", str(script), "--views", "top"]) == 0
    with Image.open(tmp_path / "hull.png") as image:
        assert image.size == (960, 360)
        assert image.convert("RGB").getpixel((720, 180)) == (255, 0, 0)
    assert commands.main(["build", str(script), "--views", "top"]) == 0
    assert "system slots" in capsys.readouterr().out
    ship = commands.read_ship(tmp_path / "ship.xml")
    assert check_ship(ship) == [] and ship.turrets
    assert {3, 14} <= {b.type for b in ship.blocks}  # engines and gyros
    folder = tmp_path / "ships"
    folder.mkdir()
    for name in ("Barge", "Barge (2)"):  # never overwritten
        assert commands.main(
            ["save", str(tmp_path / "ship.xml"), "Barge", "--folder", str(folder)]) == 0
        assert (folder / f"{name}.xml").is_file()


@pytest.mark.parametrize("material, length, least", [
    ("Naonite", 40, 1000), ("Naonite", 25, 600), ("Titanium", 40, None)])
def test_a_plain_hull_with_a_shield_is_named(tmp_path, capsys, material, length, least):
    script = tmp_path / "ship.py"
    script.write_text(SCRIPT.replace('"length": 40', f'"length": {length}, "material": "{material}"'),
                      encoding="utf-8")
    Image.new("RGB", (50, 40), "red").save(tmp_path / "top.png")
    assert commands.main(["preview", str(script), "--views", "top"]) == 0
    out = capsys.readouterr().out
    assert ("Small details are missing" in out) == bool(least)
    assert not least or f"at least {least}" in out


def test_an_unknown_view_is_an_error(tmp_path, capsys):
    script = tmp_path / "ship.py"
    script.write_text(SCRIPT.replace('"top":', '"across":'), encoding="utf-8")
    assert commands.main(["preview", str(script)]) == 1
    assert "across" in capsys.readouterr().err


def test_the_picture_shows_port_on_the_left_from_behind():
    model = Model("808080")
    model.box((-1, 1), (-1, 1), (-5, 5))
    model.box((1, 5), (-1, 1), (-1, 1), "ff0000")
    image = np.array(picture.view(picture.triangles(model.ship()), picture.VIEWS["back"], (100, 100)))
    red = (image[..., 0] > 60) & (image[..., 1] < 20)
    assert red[:, :50].sum() > 0 and red[:, 50:].sum() < red[:, :50].sum()


def test_slants_through_steps_leave_no_needles():
    model = Model(raster=0.1)
    for radius, low in ((11.8, 1.6), (9.2, 2.05), (6.6, 2.5)):
        model.prism("y", circle(0, 0, radius, sides=16), low, low + 0.45)
    model.prism("y", [(-11, 10.6), (-12, 7.6), (-15.6, 7.6), (-6.4, 2.6), (-3.8, 5.2)], 1.6, 2.9)
    ship = model.ship(50)
    assert check_ship(ship) == []
    assert min(sorted(b.size)[1] for b in ship.blocks) >= 0.001


def test_slants_side_by_side_come_to_an_end():
    model = Model(raster=0.06)
    model.prism("x", [(0, 13.86), (17.28, 9.9), (16.3, 9.3), (0, 12.9)], 0, 1)
    model.prism("x", [(0, 13.86), (17.28, 9.9), (15.1, 8.7), (0.7, 12.2)], 0, 1)
    assert len(model.pieces) < 1500
