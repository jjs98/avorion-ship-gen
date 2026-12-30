import json
import socket
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from avogen.app import server
from avogen.app.catalog import build_catalog
from avogen.shipfile import Block, Ship, ship_to_xml

DATA = Path(__file__).resolve().parents[1] / "data"
GROUPS = {
    "huelle", "panzerung", "antrieb", "energie", "schild", "fracht",
    "crew", "hangar", "torpedo", "rechner", "licht", "sonstiges",
}


def ship_xml(*blocks) -> str:
    return ship_to_xml(Ship(list(blocks) or [block()]))


def block(id=0, parent=-1, lower=(-1, -2, -3), upper=(1, 2, 3), **values) -> Block:
    values = {"type": 1, "material": 0, "look": 1, "up": 3, "color": "ff112233"} | values
    return Block(id=id, parent=parent, lower=lower, upper=upper, **values)


@pytest.fixture
def ships(tmp_path):
    folder = tmp_path / "ships"
    folder.mkdir()
    return folder


def client(folder, static_dir=None) -> TestClient:
    return TestClient(server.create_app(folder, static_dir), base_url="http://127.0.0.1")


def test_list_shows_only_xml_files_in_the_folder_sorted(ships):
    for name in ("zeta.xml", "Alpha.xml", "Alpha.xml.meta", "Alpha.xml.png"):
        (ships / name).write_text(ship_xml(), encoding="utf-8")
    (ships / "auto-ships").mkdir()
    (ships / "auto-ships" / "unten.xml").write_text(ship_xml(), encoding="utf-8")
    (ships / "ordner.xml").mkdir()

    assert client(ships).get("/api/ships").json() == {
        "folder": str(ships), "folder_exists": True, "ships": [{"name": "Alpha"}, {"name": "zeta"}]}


def test_missing_folder(tmp_path):
    api = client(tmp_path / "fehlt")
    assert api.get("/api/ships").json() == {
        "folder": str(tmp_path / "fehlt"), "folder_exists": False, "ships": []}
    assert api.get("/api/ships/irgendwas").status_code == 404


def test_empty_folder(ships):
    assert client(ships).get("/api/ships").json() == {
        "folder": str(ships), "folder_exists": True, "ships": []}


def test_ship_with_umlaut_and_space(ships):
    second = block(
        id=1, parent=0, lower=(1, -1, -1), upper=(4, 5, 1),
        type=100, material=3, look=0, up=2, secondary_color="ff445566")
    (ships / "Schöner Frachter.xml").write_text(ship_xml(block(), second), encoding="utf-8")

    response = client(ships).get("/api/ships/Schöner Frachter")

    assert response.status_code == 200
    values = response.json().pop("values")
    assert values["by_material"][0] > 0 < values["by_material"][3]
    assert sum(values["by_material"]) == values["resources"] and values["money"] > 0
    assert {k: v for k, v in response.json().items() if k != "values"} == {
        "name": "Schöner Frachter",
        "size": [5, 7, 6],
        "turrets": [], "blocks": [
            {"id": 0, "parent": -1, "lower": [-1, -2, -3], "upper": [1, 2, 3], "type": 1,
             "material": 0, "look": 1, "up": 3, "color": "ff112233", "secondaryColor": None},
            {"id": 1, "parent": 0, "lower": [1, -1, -1], "upper": [4, 5, 1], "type": 100,
             "material": 3, "look": 0, "up": 2, "color": "ff112233", "secondaryColor": "ff445566"},
        ],
    }


def test_ship_without_blocks(ships):
    (ships / "leer.xml").write_text("<ship_design><plan/></ship_design>", encoding="utf-8")
    assert client(ships).get("/api/ships/leer").json() == {
        "name": "leer", "size": [0, 0, 0], "blocks": [], "turrets": [], "values": None}


@pytest.mark.parametrize("path", [
    "..%2F..%2Fgeheim", "..%2Fgeheim", "..%5Cgeheim", "..\\geheim", "..%5C..%5Cgeheim", "unbekannt",
])
def test_names_outside_the_folder_are_not_found_and_not_read(ships, monkeypatch, path):
    (ships.parent / "geheim.xml").write_text(ship_xml(), encoding="utf-8")

    def forbidden(path):
        raise AssertionError(f"gelesen: {path}")

    monkeypatch.setattr(server, "read_ship", forbidden)
    assert client(ships).get(f"/api/ships/{path}").status_code == 404


@pytest.mark.parametrize("content", [
    "<ship_design><plan>",
    "<html></html>",
    '<?xml version="1.0" encoding="gibtsnicht"?><plan/>',
    ship_xml(block(lower=(float("nan"), 0, 0))),
    ship_xml(block(upper=(1, float("inf"), 1))),
    ship_xml(block(lower=(0, 0, float("-inf")))),
], ids=["abgeschnitten", "fremd", "kodierung", "nan", "inf", "-inf"])
def test_broken_file_is_an_error_and_the_list_stays_usable(ships, content):
    (ships / "kaputt.xml").write_text(content, encoding="utf-8")
    api = client(ships)

    response = api.get("/api/ships/kaputt")

    assert response.status_code == 422
    assert "kaputt" in response.json()["detail"] and "fehlerhaft" in response.json()["detail"]
    assert api.get("/api/ships").json()["ships"] == [{"name": "kaputt"}]


def test_catalog_knows_every_block_type():
    types = json.loads((DATA / "block_types.json").read_text(encoding="utf-8"))
    shapes = json.loads((DATA / "block_shapes.json").read_text(encoding="utf-8"))
    catalog = client(Path("fehlt")).get("/api/catalog").json()

    assert catalog == build_catalog()
    assert catalog["axes"] == shapes["axes"] and catalog["corners"] == shapes["corners"]
    assert set(catalog["types"]) == {"0"} | {str(t) for t in types.values()}
    assert catalog["types"]["0"] == {"name": "Hülle (Typ 0)", "shape": "Box", "group": "huelle"}
    for type_id, entry in catalog["types"].items():
        assert entry["shape"] == shapes["types"][type_id]
        assert entry["group"] in GROUPS and entry["name"]
    names = [entry["name"] for entry in catalog["types"].values()]
    assert len(set(names)) == len(names)
    assert [m["name"] for m in catalog["materials"]] == [
        "Eisen", "Titan", "Naonit", "Trinium", "Xanion", "Ogonit", "Avorion"]
    assert all(len(m["color"]) == 7 and m["color"].startswith("#") for m in catalog["materials"])


@pytest.mark.parametrize("type_id,name,group", [
    (1, "Smart-Hülle", "huelle"),
    (100, "Smart-Hülle, Schräge", "huelle"),
    (108, "Smart-Hülle, verdrehte Ecke 1", "huelle"),
    (105, "Panzerung, Ecke", "panzerung"),
    (116, "Quartier, Innenecke", "crew"),
    (122, "Fensterlose Hülle", "huelle"),
    (126, "Hülle, Außenecke", "huelle"),
    (564, "Leuchtgestein, Außenecke", "sonstiges"),
    (25, "Gepanzerte Turmbasis, Schräge", "sonstiges"),
    (3, "Triebwerk", "antrieb"),
])
def test_catalog_names(type_id, name, group):
    entry = build_catalog()["types"][str(type_id)]
    assert (entry["name"], entry["group"]) == (name, group)


@pytest.mark.parametrize("host,status", [
    ("127.0.0.1:8770", 200), ("localhost:8770", 200), ("evil.example", 400), ("testserver", 400),
])
def test_foreign_host_header_is_rejected(ships, host, status):
    assert client(ships).get("/api/ships", headers={"host": host}).status_code == status


def test_without_a_built_frontend_the_start_page_is_a_hint(ships, tmp_path):
    for static_dir in (None, tmp_path / "dist"):
        response = client(ships, static_dir).get("/")
        assert response.status_code == 200
        assert "noch nicht gebaut" in response.text


def test_built_frontend_is_served(ships, tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<title>Visualizer</title>", encoding="utf-8")
    (dist / "assets" / "main.js").write_text("1", encoding="utf-8")
    api = client(ships, dist)

    assert "Visualizer" in api.get("/").text
    assert api.get("/assets/main.js").headers["content-type"].startswith("text/javascript")
    assert api.get("/api/ships").json()["folder_exists"] is True


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_no_api_docs_that_load_from_the_internet(ships, path):
    assert client(ships).get(path).status_code == 404


def test_taken_port_is_a_german_message(ships, monkeypatch):
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        monkeypatch.setattr(server, "PORT", other.getsockname()[1])
        with pytest.raises(SystemExit, match="ist nicht frei"):
            server.main([str(ships)])


@pytest.mark.parametrize("content", [
    ship_xml(block(lower=(-1e308, 0, 0), upper=(1e308, 1, 1))),
    ship_xml(block(upper=(1e30, 1, 1))),
], ids=["ueberlauf", "riesig"])
def test_absurdly_large_coordinates_are_a_broken_file(ships, content):
    (ships / "riesig.xml").write_text(content, encoding="utf-8")
    response = client(ships).get("/api/ships/riesig")
    assert response.status_code == 422
    assert "fehlerhaft" in response.json()["detail"]


@pytest.mark.parametrize("path", ["/api/ships", "/api/ships/irgendwas"])
def test_unreadable_folder_is_a_german_message(ships, monkeypatch, path):
    def denied(self):
        raise PermissionError("Zugriff verweigert")

    monkeypatch.setattr(Path, "iterdir", denied)
    response = client(ships).get(path)
    assert response.status_code == 503
    assert "kann nicht gelesen werden" in response.json()["detail"]


def test_server_socket_listens_only_locally(monkeypatch):
    monkeypatch.setattr(server, "PORT", 0)
    with server._bind() as sock:
        assert sock.getsockname()[0] == "127.0.0.1"
