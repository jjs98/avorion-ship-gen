"""The web page with the ship in 3D."""

import base64
import gzip
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from avogen import cli
from avogen.model import viewer
from avogen.shipfile import Block, Ship, write_ship

REPO = Path(__file__).resolve().parents[1]
SHIP = Ship([
    Block(0, -1, (0, 0, 0), (10, 2, 4), 1, 1, 1, 3, "ff102030"),
    Block(1, 0, (0, 2, 0), (10, 4, 4), 100, 1, 1, 3, "ff405060", "80ff0000"),
    Block(2, 0, (0, 0, -3), (10, 2, 0), 3, 1, 1, 3, "ffffffff")])


def data_of(page):
    text = page.read_text(encoding="utf-8")
    return json.loads(re.search(r'type="application/json">(.+?)</script>', text, re.S)[1])


@pytest.fixture
def no_game(monkeypatch, tmp_path):
    monkeypatch.setenv("AVORION_DIR", str(tmp_path / "nothing"))


def test_the_page_has_every_triangle(tmp_path, no_game):
    page = tmp_path / "a.html"
    assert viewer.write(SHIP, page, "</script>x") is False
    data = data_of(page)
    assert data["name"] == "</script>x" and data["pictures"] == {}
    assert (data["low"], data["high"]) == ([0, 0, -3], [10, 4, 4])
    vertices = np.frombuffer(gzip.decompress(base64.b64decode(data["vertices"])), viewer._VERTEX)
    # two boxes of twelve triangles, a wedge of eight
    assert len(vertices) == sum(d["count"] for d in data["draws"]) == 3 * (12 + 8 + 12)
    assert {(d["look"], d["part"]) for d in data["draws"]} == {("hull", "Hull"), ("engine", "Engine")}
    # each face goes from corner to corner, and looks outwards
    assert set(np.unique(vertices["face"])) == {0, 65535}
    normal = vertices["normal"][:, :3] / 32767
    assert np.linalg.norm(normal, axis=1) == pytest.approx(1, abs=1e-3)
    first = vertices[:36]
    assert (np.einsum("ij,ij->i", first["at"] - np.array((5, 1, 2)), normal[:36]) > 0).all()


def test_the_textures_come_from_the_game(tmp_path, monkeypatch):
    game = tmp_path / "game"
    blocks = game / "data" / "textures" / "blocks"
    blocks.mkdir(parents=True)
    (game / "bin").mkdir()
    (game / "bin" / "AvorionServer").write_text("")
    Image.new("RGB", (2048, 2048), "red").save(blocks / "plates1.png")
    (blocks / "plates1_n.png").write_bytes(b"broken")
    monkeypatch.setenv("AVORION_DIR", str(game))
    page = tmp_path / "a.html"
    assert viewer.write(SHIP, page, "x") is True
    data = data_of(page)
    assert list(data["pictures"]) == ["plates1"]
    assert all(d["maps"] == {"plate": "plates1"} for d in data["draws"])


def test_the_command_writes_beside_the_ship(tmp_path, no_game, monkeypatch, capsys):
    opened = []
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened.append(url) or True)
    folder = tmp_path / "falcon"
    folder.mkdir()
    write_ship(SHIP, folder / "ship.xml")
    assert cli.main(["show", str(folder / "ship.xml"), "--no-browser"]) == 0 and not opened
    assert cli.main(["show", str(folder / "ship.xml")]) == 0
    assert opened[0].startswith("file:") and opened[0].endswith("falcon/view.html")
    assert data_of(folder / "view.html")["name"] == "falcon"
    assert "Without textures" in capsys.readouterr().out


def test_no_files_of_the_game_are_in_the_repo():
    tracked = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=REPO,
                             capture_output=True, text=True, check=True).stdout.splitlines()
    assert tracked
    pictures = (".png", ".bmp", ".dds", ".jpg", ".jpeg", ".webp", ".tga", ".gif")
    own = [".claude-plugin/icon.png"]  # our own drawing
    assert [f for f in tracked if f.lower().endswith((*pictures, "ansicht.html", "/view.html"))] == own
    page = (REPO / "skills/avorion-ship-builder/src/avogen/model/viewer.html").read_text(encoding="utf-8")
    assert "data:image" not in page
