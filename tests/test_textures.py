"""Textures of the game served to the view; small generated images stand in for the game."""

import io
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from avogen.app import server, textures


@pytest.fixture
def game(tmp_path):
    blocks = tmp_path / "game" / "data" / "textures" / "blocks"
    blocks.mkdir(parents=True)
    Image.new("RGB", (1024, 1024), (230, 228, 228)).save(blocks / "plates0.bmp")
    Image.new("RGB", (64, 64), (10, 0, 0)).save(blocks / "plates1_armor.bmp")
    Image.new("RGB", (64, 64), (0, 10, 0)).save(blocks / "plates1_armor.png")
    Image.new("RGBA", (2048, 2048), (1, 2, 3, 4)).save(blocks / "plates0_windows.png")
    Image.new("RGBA", (32, 32), (1, 2, 3, 4)).save(blocks / "generator.png")
    Image.new("RGB", (32, 32)).save(blocks / "secret.png")
    return tmp_path / "game"


def client(tmp_path, game) -> TestClient:
    store = textures.Textures(game, tmp_path / "cache")
    app = server.create_app(tmp_path / "ships", textures=store)
    return TestClient(app, base_url="http://127.0.0.1")


def image(response) -> Image.Image:
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    return Image.open(io.BytesIO(response.content))


def test_listing_names_only_known_textures_that_exist(tmp_path, game):
    listing = client(tmp_path, game).get("/api/textures").json()

    assert listing["available"] is True
    assert sorted(listing["names"]) == ["generator", "plates0", "plates0_windows", "plates1_armor"]


def test_listing_gives_every_block_type_a_look(tmp_path, game):
    types = client(tmp_path, game).get("/api/textures").json()["types"]
    catalog = server.build_catalog()

    assert set(types) == set(catalog["types"])
    looks = {catalog["types"][i]["name"]: look for i, look in types.items()}
    assert looks["Hülle"] == looks["Hülle, Schräge"] == "hull"
    assert looks["Panzerung, Schräge"] == "armor"
    assert looks["Frachtraum"] == "cargo"
    assert looks["Quartier"] == "windows"
    assert looks["Triebwerk"] == "engine"
    assert looks["Steuerdüse"] == "thruster"
    assert looks["Generator"] == "generator"
    assert looks["Energiespeicher"] == "battery"
    assert looks["Leuchtblock"] == looks["Farbiges Licht"] == "light"


def test_textures_are_shrunk_and_cached_outside_the_game(tmp_path, game):
    api = client(tmp_path, game)

    assert image(api.get("/api/textures/plates0")).size == (512, 512)
    assert image(api.get("/api/textures/plates0_windows")).size == (1024, 1024)
    assert image(api.get("/api/textures/generator")).getpixel((0, 0)) == (1, 2, 3, 4)
    assert (tmp_path / "cache" / "plates0.png").is_file()
    assert sorted(p.name for p in (game / "data" / "textures" / "blocks").iterdir())[0] == "generator.png"


def test_png_wins_over_bmp(tmp_path, game):
    found = image(client(tmp_path, game).get("/api/textures/plates1_armor"))

    assert found.convert("RGB").getpixel((0, 0)) == (0, 10, 0)


def test_a_newer_game_file_replaces_the_cached_one(tmp_path, game):
    api = client(tmp_path, game)
    api.get("/api/textures/generator")
    source = game / "data" / "textures" / "blocks" / "generator.png"
    Image.new("RGBA", (32, 32), (9, 9, 9, 255)).save(source)
    later = (tmp_path / "cache" / "generator.png").stat().st_mtime + 10
    os.utime(source, (later, later))

    assert image(api.get("/api/textures/generator")).getpixel((0, 0)) == (9, 9, 9, 255)


@pytest.mark.parametrize("name", ["secret", "plates6", "..%2Fsecret", "plates0.bmp", "plates0%5C..%5Csecret"])
def test_only_names_of_the_list_are_served(tmp_path, game, name):
    assert client(tmp_path, game).get(f"/api/textures/{name}").status_code == 404


def test_a_broken_file_is_not_found(tmp_path, game):
    (game / "data" / "textures" / "blocks" / "plates2.bmp").write_bytes(b"kaputt")

    assert client(tmp_path, game).get("/api/textures/plates2").status_code == 404


def test_without_the_game(tmp_path):
    api = client(tmp_path, tmp_path / "fehlt")

    listing = api.get("/api/textures").json()

    assert listing["available"] is False
    assert listing["names"] == []
    assert api.get("/api/textures/plates0").status_code == 404


def test_the_environment_variable_names_the_game(monkeypatch, game, tmp_path):
    monkeypatch.setenv("AVORION_DIR", str(game))
    assert textures.find_game() == game

    monkeypatch.setenv("AVORION_DIR", str(tmp_path / "fehlt"))
    assert textures.find_game() is None


def test_the_game_is_found_in_a_steam_library(monkeypatch, tmp_path):
    monkeypatch.delenv("AVORION_DIR", raising=False)
    library = tmp_path / "Spiele"
    found = library / "steamapps" / "common" / "Avorion"
    (found / "data" / "textures" / "blocks").mkdir(parents=True)
    steam = tmp_path / "Steam"
    (steam / "steamapps").mkdir(parents=True)
    escaped = str(library).replace("\\", "\\\\")
    (steam / "steamapps" / "libraryfolders.vdf").write_text(
        f'"libraryfolders"\n{{\n  "1"\n  {{\n    "path"    "{escaped}"\n  }}\n}}\n', encoding="utf-8")
    monkeypatch.setattr(textures, "_steam_roots", lambda: [steam])

    assert textures.find_game() == found


def test_another_install_with_older_files_replaces_the_cache(tmp_path, game):
    image(client(tmp_path, game).get("/api/textures/generator"))
    other = tmp_path / "other"
    blocks = other / "data" / "textures" / "blocks"
    blocks.mkdir(parents=True)
    Image.new("RGBA", (32, 32), (7, 7, 7, 255)).save(blocks / "generator.png")
    os.utime(blocks / "generator.png", (1_000_000, 1_000_000))

    assert image(client(tmp_path, other).get("/api/textures/generator")).getpixel((0, 0)) == (7, 7, 7, 255)


def test_concurrent_first_requests_shrink_once(tmp_path, game, monkeypatch):
    store = textures.Textures(game, tmp_path / "cache")
    shrunk = []
    shrink = store._shrink

    def slow(source, target, size):
        shrunk.append(source.name)
        time.sleep(0.05)
        shrink(source, target, size)

    monkeypatch.setattr(store, "_shrink", slow)
    with ThreadPoolExecutor(8) as pool:
        paths = list(pool.map(store.file, ["plates0"] * 8))

    assert shrunk == ["plates0.bmp"]
    assert all(path == tmp_path / "cache" / "plates0.png" for path in paths)
    assert Image.open(paths[0]).size == (512, 512)


def test_the_game_folder_stays_as_it_was(tmp_path, game):
    def listing():
        return sorted(
            (str(p.relative_to(game)), p.stat().st_size, p.stat().st_mtime_ns) for p in game.rglob("*"))

    before = listing()
    api = client(tmp_path, game)
    for name in api.get("/api/textures").json()["names"]:
        image(api.get(f"/api/textures/{name}"))

    assert listing() == before
