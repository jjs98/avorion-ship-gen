"""The interior in the job system, the API and the command line."""

import threading
import time
from dataclasses import replace

import pytest

from avogen.app import jobs
from avogen.build.hull import check_ship
from avogen.interior.options import ALWAYS, CLASSES, EXTRAS, MATERIALS, OPTIONAL
from avogen.shipfile import read_ship
from test_jobs import done_job, fake, finish, make, picture, upload  # noqa: F401 (fixtures)

ENGINE = 3
FUNCTIONAL = {3, 5, 6, 7, 10, 14, 15, 17, 18, 19, 20, 50, 51, 52, 53, 54, 55, 56, 57, 58}


def build(api, job, **body):
    response = api.post(f"/api/jobs/{job}/build", json=body)
    assert response.status_code == 200, response.json()
    return response.json()


def types(ship):
    return {block["type"] for block in ship["blocks"]}


@pytest.fixture
def calls(monkeypatch):
    """The block limit of every hull build, and "interior" for every interior."""
    seen = []
    hull, interior = jobs.build_ship, jobs.build_interior

    def build_hull(mesh, image, options, analysis=None):
        seen.append(options.max_blocks)
        return hull(mesh, image, options, analysis)

    monkeypatch.setattr(jobs, "build_ship", build_hull)
    monkeypatch.setattr(
        jobs, "build_interior", lambda *a: (seen.append("interior"), interior(*a))[1])
    return seen


def test_without_the_field_the_ship_is_as_before(make, calls):
    api = make()
    job = done_job(api)
    ship = api.get(f"/api/jobs/{job}/ship").json()
    assert not types(ship) & FUNCTIONAL
    assert ship["values"] is None and ship["placed"] is None and ship["interior_notes"] == []
    off = build(api, job, interior={"enabled": False})
    assert off["blocks"] == ship["blocks"] and off["values"] is None
    assert calls == [None]


def test_an_interior_gives_blocks_values_and_notes(make):
    api = make()
    job = done_job(api)
    ship = build(api, job, interior={})
    assert ENGINE in types(ship) and ship["placed"]["Engine"] > 0
    values = ship["values"]
    for name in (
            "max_velocity", "acceleration", "yaw", "pitch", "roll", "sockets", "energy_yield",
            "energy_use", "crew_needed", "crew_places", "shield", "cargo", "torpedoes", "hangar",
            "academy_places", "cloning_places", "mass", "money", "resources"):
        assert isinstance(values[name], (int, float)), name
    assert values["estimated"] == []
    assert ship["interior_notes"] and set(ship["interior_notes"]) <= set(ship["notes"])
    assert check_ship(api.store.result(job).ship) == []

    name = api.post(f"/api/jobs/{job}/export", json={"name": "Alpha"}).json()["name"]
    written = read_ship(api.ships / f"{name}.xml")
    assert len(written.blocks) == len(ship["blocks"]) and ENGINE in {b.type for b in written.blocks}


def test_interior_changes_do_not_build_the_hull_again(make, calls):
    api = make()
    job = done_job(api)
    calls.clear()
    first = build(api, job, interior={})
    assert calls == [jobs.HULL_WITH_INTERIOR, "interior"]

    calls.clear()
    assert build(api, job, interior={}) == first and calls == []
    for body in (
            {"ship_class": "freighter"}, {"material": 6}, {"armor": "none"},
            {"amounts": {"Engine": "more"}}, {"select": {"CargoBay": True}},
            {"extras": ["Academy"]}):
        calls.clear()
        build(api, job, interior=body)
        assert calls == ["interior"], body

    calls.clear()
    build(api, job, length=60, interior={})
    build(api, job, flip_front=True, interior={})
    assert calls == ["interior", "interior"]

    # both hulls are kept: the one without and the one with room
    calls.clear()
    build(api, job, interior={"enabled": False})
    build(api, job, interior={"ship_class": "miner"})
    assert calls == ["interior"]


def test_cached_interior_equals_a_fresh_one(make):
    api = make()
    job = done_job(api)
    body = {"length": 44, "flip_up": True, "interior": {"ship_class": "fighter"}}
    build(api, job, interior={})
    cached = build(api, job, **body)
    api.store._cache = None
    assert build(api, job, **body) == cached


def test_the_engines_stay_at_the_stern_when_bow_and_stern_are_swapped(make):
    api = make()
    job = done_job(api)
    for flipped in (False, True):
        ship = build(api, job, flip_front=flipped, interior={})
        stern = min(b["lower"][2] for b in ship["blocks"])
        engines = [b for b in ship["blocks"] if b["type"] == ENGINE]
        behind = lambda e: [b for b in ship["blocks"] if b["upper"][2] <= e["lower"][2] + 1e-6 and all(
            b["lower"][a] < e["upper"][a] - 1e-6 and b["upper"][a] > e["lower"][a] + 1e-6
            for a in (0, 1))]
        # the others are hidden inside; those at the stern may have their light behind them
        seen = [e for e in engines if not behind(e) or any(
            b["type"] in (150, 151) and b["upper"][2] > e["lower"][2] - 1e-6 for b in behind(e))]
        assert seen and all(e["lower"][2] - stern < 3.5 for e in seen)  # of 30


def limit_notes(ship):
    return [note for note in ship["interior_notes"] if "Farbfelder" in note]


@pytest.mark.parametrize("dropped", [True, False, None])
def test_the_hint_about_the_block_limit_only_when_something_was_dropped(make, monkeypatch, dropped):
    api = make()
    job = done_job(api)
    hull = jobs.build_ship

    def build_hull(mesh, image, options, analysis=None):
        result = hull(mesh, image, options, analysis)
        if dropped is None:
            # a BuildResult from before it told
            result.__dict__.pop("limited", None)
        else:
            result.limited = dropped
        return result

    monkeypatch.setattr(jobs, "build_ship", build_hull)
    # a high detail alone says nothing
    ship = build(api, job, detail=2000, interior={})
    assert bool(limit_notes(ship)) == bool(dropped)
    if dropped:
        assert "2600" in limit_notes(ship)[0]
    # from the cache the same, and never without an interior
    assert build(api, job, detail=2000, interior={}) == ship
    assert not limit_notes(build(api, job, detail=2000))


def test_a_hull_that_does_not_keep_the_limit_is_built_without_it(make, monkeypatch, calls):
    api = make()
    job = done_job(api)
    spied = jobs.build_ship

    def build_hull(mesh, image, options, analysis=None):
        if options.max_blocks is not None:
            raise jobs.BuildError("zu viele")
        return spied(mesh, image, options, analysis)

    monkeypatch.setattr(jobs, "build_ship", build_hull)
    ship = build(api, job, detail=500, interior={})
    assert ship["values"]
    note = ship["interior_notes"][0]
    assert "Hülle" in note and "2600" not in note
    assert build(api, job, detail=500, interior={}) == ship
    assert build(api, job, detail=500, interior={"ship_class": "miner"})["interior_notes"][0] == note


def test_a_superseded_request_builds_no_interior(make, calls, monkeypatch):
    api = make()
    job = done_job(api)
    entered, go = threading.Event(), threading.Event()
    spied = jobs.build_ship

    def build_hull(*args):
        entered.set()
        assert go.wait(20)
        return spied(*args)

    monkeypatch.setattr(jobs, "build_ship", build_hull)
    calls.clear()
    answers = {}

    def post(name, body):
        answers[name] = api.post(f"/api/jobs/{job}/build", json=body)

    first = threading.Thread(target=post, args=("first", {"interior": {}}))
    first.start()
    assert entered.wait(20)
    second = threading.Thread(
        target=post, args=("second", {"interior": {"ship_class": "miner"}}))
    second.start()
    end = time.monotonic() + 20
    while api.store.get(job).requests < 2:
        assert time.monotonic() < end
        time.sleep(0.01)
    go.set()
    first.join(60)
    second.join(60)
    assert answers["first"].status_code == 409 and answers["second"].status_code == 200
    assert calls.count("interior") == 1


def test_the_answer_says_with_which_interior_it_was_built(make):
    api = make()
    job = done_job(api)
    assert api.get(f"/api/jobs/{job}/ship").json()["interior"] is None
    assert build(api, job, interior={"ship_class": "miner"})["interior"]["ship_class"] == "miner"
    assert build(api, job, interior={"enabled": False})["interior"]["enabled"] is False


@pytest.mark.parametrize("interior, word", [
    ({"material": 7}, "Material"), ({"material": "Titan"}, "Material"),
    ({"ship_class": "carrier"}, "Klasse"), ({"armor": "thick"}, "Panzerung"),
    ({"amounts": {"Engine": "lots"}}, "Mengen"), ({"amounts": {"Foo": "more"}}, "Mengen"),
    ({"select": {"Engine": False}}, "Wählbare Teile"), ({"extras": ["Foo"]}, "Extras"),
    ({"enabled": "vielleicht"}, "An/Aus"), ({"unknown": 1}, "unbekannte Angabe"),
    ("yes", "Innenleben"),
])
def test_wrong_interior_values_are_refused_in_german(make, interior, word):
    api = make()
    job = done_job(api)
    response = api.post(f"/api/jobs/{job}/build", json={"interior": interior})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "Innenleben" in detail and word in detail
    assert not any(name in detail for name in ("ship_class", "armor", "amounts", "select"))


def test_a_new_page_asks_for_the_interior_with_the_upload(make):
    api = make()
    job = api.post(
        "/api/jobs?innen=an", content=picture(), headers={"content-type": "image/png"}).json()["id"]
    assert finish(api, job)["state"] == "done"
    assert api.get(f"/api/jobs/{job}/ship").json()["values"]
    other = upload(api).json()["id"]
    assert finish(api, other)["state"] == "done"
    assert api.get(f"/api/jobs/{other}/ship").json()["values"] is None


def test_estimates_are_in_plain_words(make):
    api = make()
    job = done_job(api)
    build(api, job, interior={})
    result = api.store.result(job)
    result.values = replace(result.values, estimated=(
        "Blocktypen 150, 151 wie Hülle gerechnet", "Blocktypen 9 wie Hülle gerechnet",
        "InertiaDampener: nicht baubar, Ersatzwerte"))
    assert api.get(f"/api/jobs/{job}/ship").json()["values"]["estimated"] == [
        "Leuchtblöcke sind wie Hülle gerechnet.", "Einige Blöcke sind wie Hülle gerechnet.",
        "Trägheitsdämpfer: nicht baubar, Ersatzwerte"]


def test_the_choices_come_from_the_options_and_the_measurements(make):
    choices = make().get("/api/interior/options").json()
    assert choices["materials"] == list(MATERIALS)
    assembly = next(c for c in choices["components"] if c["id"] == "Assembly")
    assert assembly["help"] == "Baut Kopien deiner Jäger an Bord."
    assert [c["id"] for c in choices["classes"]] == list(CLASSES)
    components = {c["id"]: c for c in choices["components"]}
    assert list(components) == [*ALWAYS, *OPTIONAL, *EXTRAS]
    assert {c["group"] for c in components.values()} == {"always", "optional", "extra"}
    assert all(c["name"] and c["help"].endswith(".") for c in components.values())
    # the material that is used, per wanted material: Titan has no shield
    assert components["ShieldGenerator"]["built"][1] == 2
    assert components["InertiaDampener"]["built"][1] == 0
    assert components["Torpedoes"]["built"] == list(range(7))
    assert choices["armor_built"][2] == 1
    warship = choices["classes"][2]
    assert warship["armor"] == "medium"
    assert "ShieldGenerator" not in warship["preset"][1]
    assert "ShieldGenerator" in warship["preset"][2]
    assert choices["defaults"] == {
        "enabled": True, "ship_class": "warship", "material": 1, "armor": None,
        "amounts": {}, "select": {}, "extras": [], "turret": None,
        "mounts": True, "giant": None}


def run_cli(tmp_path, monkeypatch, *words):
    (tmp_path / "a.png").write_bytes(b"x")
    seen = []
    monkeypatch.setattr(jobs, "JobStore", lambda: type("Store", (), {"close": lambda s: None})())
    monkeypatch.setattr(
        jobs, "run_ship", lambda *a, **k: seen.append(k.get("interior", jobs.InteriorSettings())))
    jobs.main([*words, str(tmp_path / "a.png")])
    return seen[0]


def test_the_command_line_has_an_interior_by_default(tmp_path, monkeypatch):
    assert run_cli(tmp_path, monkeypatch) == jobs.InteriorSettings()
    assert run_cli(tmp_path, monkeypatch, "--innen", "aus") is None


def test_the_command_line_takes_a_giant_ship(tmp_path, monkeypatch):
    for word, giant in (("an", True), ("aus", False)):
        assert run_cli(tmp_path, monkeypatch, "--riesenschiff", word).giant is giant


def test_a_tiny_cockpit_keeps_the_turrets_small_unless_told_otherwise(make, monkeypatch):
    api = make()
    job = done_job(api)
    seen = []
    fit = jobs.mounts.fit
    monkeypatch.setattr(jobs.mounts, "fit", lambda ship, extra, giant: (
        seen.append(giant), fit(ship, extra, giant))[1])
    monkeypatch.setattr(jobs, "_looks_giant", lambda folder: True)
    first = build(api, job, interior={})
    assert any("Riesenschiff" in note for note in first["notes"])
    other = build(api, job, interior={"giant": False})
    assert not any("Riesenschiff" in note for note in other["notes"])
    assert seen == [True, False]


def test_the_command_line_takes_the_interior(tmp_path, monkeypatch):
    found = run_cli(
        tmp_path, monkeypatch, "--klasse", "frachter", "--material", "xanion",
        "--panzerung", "wenig", "--mit", "akademie,hangar", "--ohne", "frachtraum",
        "--mit", "turmbasen")
    assert (found.ship_class, found.material, found.armor) == ("freighter", 4, "low")
    assert found.select == {"Hangar": True, "CargoBay": False}
    assert sorted(found.extras) == ["Academy", "TurretBase"]


@pytest.mark.parametrize("words", [
    ("--mit", "akademie", "--ohne", "akademie"), ("--ohne", "akademie", "--mit", "akademie"),
])
def test_leaving_out_wins_on_the_command_line(tmp_path, monkeypatch, words):
    assert run_cli(tmp_path, monkeypatch, *words).extras == []


@pytest.mark.parametrize("words", [
    ("--klasse", "traeger"), ("--material", "holz"), ("--panzerung", "dick"), ("--innen", "ja"),
    ("--mit", "triebwerk"), ("--ohne", "kueche"), ("--mit",),
])
def test_the_command_line_refuses_unknown_words(tmp_path, words):
    with pytest.raises(SystemExit, match="Aufruf"):
        jobs.main([*words, str(tmp_path / "a.png")])


@pytest.mark.parametrize("word", ["--help", "-h"])
def test_the_command_line_shows_its_help(word, capsys, monkeypatch):
    monkeypatch.setattr(jobs, "JobStore", lambda: pytest.fail("no job for the help"))
    jobs.main([word])
    out = capsys.readouterr().out
    assert "Aufruf" in out and "--klasse" in out and "turmbasen" in out


def test_the_command_line_marks_estimates(make):
    api = make()
    job = done_job(api)
    build(api, job, interior={})
    values = api.store.result(job).values
    assert "geschätzt" not in jobs._summary(values)
    rough = replace(values, estimated=(
        "Tempo und Drehen: nur bis 155 Blocklängen gemessen",
        "Blocktypen 150 wie Hülle gerechnet"))
    text = jobs._summary(rough)
    assert "m/s (geschätzt)" in text and "rad/s (geschätzt)" in text
    assert "Leuchtblöcke sind wie Hülle gerechnet." in text


def test_the_ship_task_prints_the_values(make, tmp_path, capsys):
    api = make()
    (tmp_path / "a.png").write_bytes(picture())
    jobs.run_ship(api.store, tmp_path / "a.png", tmp_path / "out", interior=jobs.InteriorSettings())
    out = capsys.readouterr().out
    assert "m/s" in out and "Slots" in out
    assert ENGINE in {b.type for b in read_ship(tmp_path / "out" / "a.xml").blocks}
