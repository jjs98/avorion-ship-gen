import os
from pathlib import Path

import pytest

from avogen.shipfile import Ship, ShipFormatError, read_ship, write_ship

XML = '<?xml version="1.0" encoding="utf-8"?>\n{open}<plan accumulateHealth="true" convex="false">' \
      '<item parent="-1" index="7"><block lx="-1" ly="-1" lz="-1" ux="1" uy="1" uz="1.50000024" ' \
      'index="999" material="6" look="1" up="3" color="ffbfaea3"/></item></plan>{close}'


@pytest.mark.parametrize("o,c", [("", ""), ("<ship_design>", "</ship_design>")])
def test_reads_both_roots_and_unknown_type(tmp_path, o, c):
    p = tmp_path / "s.xml"; p.write_text(XML.format(open=o, close=c), encoding="utf-8")
    b = read_ship(p).blocks[0]
    assert (b.id, b.parent, b.type, b.material, b.secondary_color) == (7, -1, 999, 6, None)
    assert b.upper[2] == 1.50000024


def test_roundtrip_is_lossless(tmp_path):
    p = tmp_path / "s.xml"; p.write_text(XML.format(open="", close=""), encoding="utf-8")
    ship = read_ship(p); out = tmp_path / "o.xml"; write_ship(ship, out)
    assert read_ship(out) == ship
    assert "<ship_design>" in out.read_text(encoding="utf-8")
    assert "secondaryColor" not in out.read_text(encoding="utf-8")


def test_write_never_overwrites(tmp_path):
    out = tmp_path / "o.xml"; out.write_text("x")
    with pytest.raises(FileExistsError):
        write_ship(Ship([]), out)
    assert out.read_text() == "x"


def test_broken_file_raises(tmp_path):
    p = tmp_path / "s.xml"; p.write_text("<nope/>")
    with pytest.raises(ShipFormatError):
        read_ship(p)


SHIPS = sorted((Path(os.environ.get("APPDATA", "")) / "Avorion/ships").glob("*.xml"))


@pytest.mark.skipif(not SHIPS, reason="keine Avorion-Schiffe auf diesem Rechner")
@pytest.mark.parametrize("path", SHIPS, ids=lambda p: p.stem)
def test_real_ships_roundtrip(path, tmp_path):
    ship = read_ship(path); write_ship(ship, tmp_path / "o.xml")
    assert len(ship.blocks) > 0 and read_ship(tmp_path / "o.xml") == ship
