import os

import pytest

from avogen.app import export
from avogen.app.export import ExportError, save_ship
from avogen.shipfile import Block, Ship, read_ship, ship_to_xml


def ship(**values) -> Ship:
    values = {"type": 1, "material": 0, "look": 1, "up": 3, "color": "ff112233"} | values
    return Ship([Block(id=0, parent=-1, lower=(-1.5, -2, -3), upper=(1.5, 2, 3), **values)])


@pytest.fixture
def ships(tmp_path):
    folder = tmp_path / "ships"
    folder.mkdir()
    return folder


def names(folder):
    return sorted(p.name for p in folder.iterdir())


def test_written_file_is_readable_and_equal(ships):
    assert save_ship(ship(), ships, "  Schöner Frachter  ") == "Schöner Frachter"
    assert names(ships) == ["Schöner Frachter.xml"]
    assert ship_to_xml(read_ship(ships / "Schöner Frachter.xml")) == ship_to_xml(ship())


def test_taken_names_get_a_number_whatever_the_case(ships):
    (ships / "ALPHA.XML").write_text("alt", encoding="utf-8")
    assert save_ship(ship(), ships, "Alpha") == "Alpha (2)"
    assert save_ship(ship(), ships, "alpha") == "alpha (3)"
    assert (ships / "ALPHA.XML").read_text(encoding="utf-8") == "alt"


def test_a_file_created_meanwhile_is_not_overwritten(ships, monkeypatch):
    publish = export._publish

    def raced(temporary, target):
        if target.name == "Alpha.xml":
            target.write_text("fremd", encoding="utf-8")
        publish(temporary, target)

    monkeypatch.setattr(export, "_publish", raced)
    assert save_ship(ship(), ships, "Alpha") == "Alpha (2)"
    assert (ships / "Alpha.xml").read_text(encoding="utf-8") == "fremd"
    assert names(ships) == ["Alpha (2).xml", "Alpha.xml"]


@pytest.mark.parametrize("name", [
    "", "   ", "..", "..\\x", "../x", "a/b", "a\\b", "C:x", "a*b", "a?b", 'a"b', "a<b", "a>b",
    "a|b", "a\nb", "a\x00b", "a\ud800", "CON", "con", "Nul.txt", "com1", "LPT9 .x", "CONIN$",
    "Punkt.", "x" * 81,
])
def test_invalid_names_are_rejected_and_nothing_is_written(ships, name):
    with pytest.raises(ExportError) as error:
        save_ship(ship(), ships, name)
    assert error.value.status == 422
    assert names(ships) == [] and names(ships.parent) == ["ships"]


@pytest.mark.parametrize("name", ["Console", "COM10", "Mk. 2", "x" * 80, "Äöü (1)"])
def test_harmless_names_are_allowed(ships, name):
    assert save_ship(ship(), ships, name) == name


def test_missing_folder_is_not_created(tmp_path):
    folder = tmp_path / "Avorion" / "ships"
    with pytest.raises(ExportError, match="Schiffsordner") as error:
        save_ship(ship(), folder, "Alpha")
    assert error.value.status == 409
    assert not (tmp_path / "Avorion").exists()


def test_an_invalid_ship_is_not_exported(ships):
    with pytest.raises(ExportError, match="look und up"):
        save_ship(ship(look=1, up=0), ships, "Alpha")
    assert names(ships) == []


def test_a_file_that_reads_back_differently_is_removed_and_others_stay(ships, monkeypatch):
    (ships / "Alpha.xml").write_text("alt", encoding="utf-8")
    monkeypatch.setattr(export, "read_ship", lambda path: ship(color="ff000000"))
    with pytest.raises(ExportError):
        save_ship(ship(), ships, "Alpha")
    assert names(ships) == ["Alpha.xml"]


def test_the_unfinished_file_is_not_an_xml_file(ships, monkeypatch):
    seen = []
    publish = export._publish
    monkeypatch.setattr(
        export, "_publish", lambda a, b: (seen.extend(os.listdir(ships)), publish(a, b)))
    save_ship(ship(), ships, "Alpha")
    assert len(seen) == 1 and not seen[0].lower().endswith(".xml")
