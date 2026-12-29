"""Turret designs: their parts, where they stand, and the file."""

import pytest

from avogen.app import jobs
from avogen.app.interior import InteriorSettings
from avogen.build import turrets
from avogen.interior.options import CLASSES
from avogen.shipfile import Block, Ship, ShipFormatError, read_ship, write_ship

PAINT = turrets.Paint("ffb0b0b0", "ff555555", "ffa03020", "ffa0d0f0", 1)
HULL = Block(0, -1, (-3, -1, -5), (3, 1, 5), 1, 1, 1, 3, "ffb0b0b0")
STRIPE = Block(5, 0, (-3, -1, 5), (3, 1, 6), 1, 1, 1, 3, "ffa03020")


def base(number, lower, upper):
    return Block(number, 0, lower, upper, turrets.TURRET_BASE, 1, 1, 3, "ffb0b0b0")


TOP = base(1, (-0.8, 1, -0.8), (0.8, 1.4, 0.8))
BELOW = base(2, (-0.8, -1.4, -0.8), (0.8, -1, 0.8))
LEFT = base(3, (-3.4, -0.6, -0.6), (-3, 0.6, 0.6))
TINY = base(4, (2, 1, 2), (2.4, 1.1, 2.4))


@pytest.mark.parametrize("kind", turrets.KINDS)
def test_a_design_fits_its_size_and_what_the_game_takes(kind):
    small, large = (turrets.design(kind, size, PAINT) for size in (1.0, 2.0))
    parts = (small.base, small.body, small.barrel)
    assert sum(len(p.blocks) for p in parts) <= 250
    for part in parts:
        assert [b.id for b in part.blocks] == list(range(len(part.blocks)))
        assert part.blocks[0].parent == -1
        assert all(0 <= b.parent < b.id for b in part.blocks[1:])
        assert all(min(b.size) > 0 for b in part.blocks)
    for b in small.base.blocks:
        assert min(b.lower[0], b.lower[2]) >= -0.5 and max(b.upper[0], b.upper[2]) <= 0.5
    assert min(b.lower[1] for b in small.base.blocks) == 0
    # the shots leave in front of the barrels
    front = max(b.upper[2] for b in small.barrel.blocks)
    assert small.muzzles and (kind == "mining" or all(m[2] >= front for m in small.muzzles))
    assert large.barrel.position == pytest.approx([2 * v for v in small.barrel.position])


def test_every_base_with_room_gets_the_kind_in_the_colours_of_the_ship():
    ship = turrets.equip(Ship([HULL, TOP, BELOW, LEFT, TINY, STRIPE]), "twin")
    assert [(t.block, t.size) for t in ship.turrets] == [(1, 1.5), (2, 1.5), (3, 1.0)]
    colors = {b.color for t in ship.turrets for b in t.body.blocks}
    assert {"ffb0b0b0", "ffa03020"} <= colors
    assert turrets.equip(Ship([HULL]), "twin").turrets == []


@pytest.mark.parametrize("stand, axis, direction", [(TOP, 1, 1), (BELOW, 1, -1), (LEFT, 0, -1)])
def test_a_turret_stands_outside_and_looks_to_the_bow(stand, axis, direction):
    ship = turrets.equip(Ship([HULL, stand]), "cannon")
    blocks = turrets.shown(ship)
    face = (stand.upper if direction > 0 else stand.lower)[axis]
    ends = [direction * (v - face) for b in blocks for v in (b.lower[axis], b.upper[axis])]
    assert min(ends) == pytest.approx(0) and max(ends) > 0.5
    assert max(b.upper[2] for b in blocks) > -min(b.lower[2] for b in blocks)


def test_the_designs_are_in_the_file(tmp_path):
    ship = turrets.equip(Ship([HULL, TOP]), "quad")
    write_ship(ship, tmp_path / "a.xml")
    found = read_ship(tmp_path / "a.xml")
    write_ship(found, tmp_path / "b.xml")
    text = (tmp_path / "a.xml").read_text(encoding="utf-8")
    assert text == (tmp_path / "b.xml").read_text(encoding="utf-8")
    assert text.count("<turretDesign ") == 1 and 'blockIndex="1"' in text
    assert found.blocks == read_ship(tmp_path / "b.xml").blocks and len(found.turrets) == 1


def test_a_broken_design_is_an_error_of_the_file(tmp_path):
    ship = turrets.equip(Ship([HULL, TOP]), "quad")
    write_ship(ship, tmp_path / "a.xml")
    text = (tmp_path / "a.xml").read_text(encoding="utf-8").replace('blockIndex="1"', "")
    (tmp_path / "b.xml").write_text(text, encoding="utf-8")
    with pytest.raises(ShipFormatError):
        read_ship(tmp_path / "b.xml")


def test_the_kind_follows_the_class_until_one_is_chosen():
    assert set(turrets.OF_CLASS) == set(CLASSES) and set(turrets.OF_CLASS.values()) <= set(turrets.KINDS)
    assert InteriorSettings(ship_class="miner").turret_kind() == "mining"
    assert InteriorSettings(ship_class="miner", turret="missile").turret_kind() == "missile"
    assert jobs._equip(Ship([HULL, TOP]), "none").turrets == []
