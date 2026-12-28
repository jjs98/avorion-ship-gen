"""Target values in the job system, the API and the command line."""

import math
import threading

import pytest

from avogen.app import jobs
from avogen.app.interior import InteriorSettings
from avogen.interior import targets as layout
from avogen.shipfile import read_ship
from test_jobs import done_job, fake, finish, make, picture  # noqa: F401 (fixtures)

ENGINE = 3


def build(api, job, **body):
    response = api.post(f"/api/jobs/{job}/build", json=body)
    assert response.status_code == 200, response.json()
    return response.json()


def length(ship):
    return max(b["upper"][2] for b in ship["blocks"]) - min(b["lower"][2] for b in ship["blocks"])


@pytest.fixture
def calls(monkeypatch):
    """"hull", "interior" or "targets" for every build of that kind."""
    seen = []
    for name, word in (
            ("build_ship", "hull"), ("build_interior", "interior"), ("build_with_targets", "targets")):
        def spy(*args, _real=getattr(jobs, name), _word=word, **kwargs):
            seen.append(_word)
            return _real(*args, **kwargs)

        monkeypatch.setattr(jobs, name, spy)
    return seen


def test_without_targets_nothing_changes(make, calls):
    api = make()
    job = done_job(api)
    plain = build(api, job, interior={})
    assert plain["checks"] == [] and plain["length"] is None
    calls.clear()
    assert build(api, job, interior={}, targets={}) == plain
    assert build(api, job, interior={}, targets={"min_speed": None}) == plain
    assert calls == []


def test_targets_give_checks_and_the_final_size(make, calls):
    api = make()
    job = done_job(api)
    plain = build(api, job, interior={})
    calls.clear()
    speed = plain["values"]["max_velocity"] * 1.2
    ship = build(api, job, interior={}, targets={"min_speed": speed, "min_slots": 40})
    assert calls == ["targets"]  # the hull is not built again
    checks = {c["name"]: c for c in ship["checks"]}
    assert set(checks) == {"speed", "slots"}
    assert checks["speed"]["met"] and checks["speed"]["reached"] >= speed
    assert checks["speed"]["wanted"] == speed and checks["speed"]["reason"] is None
    assert not checks["slots"]["met"] and checks["slots"]["reason"]
    # the built size, not stretched back to the chosen length
    assert length(ship) > 31
    assert ship["size"][2] == pytest.approx(length(ship))
    assert ship["length"] == {"chosen": 30, "built": pytest.approx(length(ship))}
    assert any("Länge" in note for note in ship["interior_notes"])

    name = api.post(f"/api/jobs/{job}/export", json={"name": "Ziel"}).json()["name"]
    written = read_ship(api.ships / f"{name}.xml")
    assert max(b.upper[2] for b in written.blocks) - min(b.lower[2] for b in written.blocks) == (
        pytest.approx(length(ship), rel=1e-5))

    flipped = build(api, job, flip_front=True, interior={},
                    targets={"min_speed": speed, "min_slots": 40})
    # turned round, the stern has other room for engines: a little more or less thrust
    assert length(flipped) == pytest.approx(length(ship), rel=0.02)
    size = lambda b: math.prod(u - l for l, u in zip(b["lower"], b["upper"]))
    # by volume: crumbs that fill gaps say nothing about where the engines are
    centre = lambda blocks: (sum((b["lower"][2] + b["upper"][2]) * size(b) for b in blocks)
                             / sum(map(size, blocks)))
    engines = [b for b in flipped["blocks"] if b["type"] == ENGINE]
    assert centre(engines) < centre(flipped["blocks"])

    calls.clear()
    assert build(api, job, flip_front=True, interior={},
                 targets={"min_speed": speed, "min_slots": 40}) == flipped
    assert calls == []


def test_targets_have_no_effect_without_an_interior(make, calls):
    api = make()
    job = done_job(api)
    off = build(api, job, interior={"enabled": False})
    calls.clear()
    assert build(api, job, interior={"enabled": False}, targets={"min_speed": 900}) == off
    assert off["checks"] == [] and "targets" not in calls
    assert build(api, job, targets={"min_speed": 900})["checks"] == []


def test_targets_are_built_under_the_build_lock(make, monkeypatch):
    api = make()
    lock = api.store._build_lock = threading.RLock()
    job = done_job(api)
    held = []
    real = jobs.build_with_targets
    monkeypatch.setattr(
        jobs, "build_with_targets",
        lambda *a, **k: (held.append(lock._is_owned()), real(*a, **k))[1])
    build(api, job, interior={}, targets={"min_speed": 1})
    assert held == [True]


def interrupted(monkeypatch, at_first_build):
    """The builds of the calculation; `at_first_build` runs during the first one."""
    builds, real = [], layout.build_interior

    def build_one(*args):
        builds.append(1)
        if len(builds) == 1:
            at_first_build()
        return real(*args)

    monkeypatch.setattr(layout, "build_interior", build_one)
    return builds


def test_a_superseded_request_stops_between_the_builds(make, monkeypatch):
    api = make()
    job = done_job(api)
    speed = build(api, job, interior={})["values"]["max_velocity"] * 1.2

    def newer_request():
        api.store.get(job).requests += 1

    builds = interrupted(monkeypatch, newer_request)
    response = api.post(
        f"/api/jobs/{job}/build", json={"interior": {}, "targets": {"min_speed": speed}})
    assert response.status_code == 409 and "neuere Anfrage" in response.json()["detail"]
    assert len(builds) == 1


def test_a_cancelled_job_stops_between_the_builds(make, monkeypatch):
    api = make()
    builds = interrupted(monkeypatch, lambda: api.store.cancel(api.store._newest))
    job = api.store.create(
        picture(), interior=InteriorSettings(), targets=jobs.TargetSettings(min_speed=900))
    assert finish(api, job)["state"] == "cancelled"
    with api.store._build_lock:  # the first build has ended
        pass
    assert len(builds) == 1
    assert api.get(f"/api/jobs/{job}").json()["state"] == "cancelled"


@pytest.mark.parametrize("name, wanted, reached, met, shown", [
    ("speed", 600, 599.67, False, "gewünscht 600, erreicht 599"),
    ("credits", 40000, 40000.2, False, "gewünscht 40000, erreicht 40001"),
    ("speed", 599.9, 599.67, False, "gewünscht 599,9, erreicht 599"),
    ("torpedoes", 50.5, 50.4999, False, "gewünscht 50,5, erreicht 50,49"),
    ("material", 25000.4, 25000.2, True, "gewünscht 25000,4, erreicht 25000,2"),
    ("speed", 450, 453.6, True, "gewünscht 450, erreicht 453"),
])
def test_a_printed_miss_never_looks_met(name, wanted, reached, met, shown):
    line = jobs._check_line(
        {"name": name, "wanted": wanted, "reached": reached, "met": met, "reason": "Grund."})
    assert shown in line


@pytest.mark.parametrize("targets, word", [
    ({"min_slots": -1}, "Slots mindestens"), ({"min_slots": 2.5}, "Slots mindestens"),
    ({"max_credits": "viel"}, "Höchstkosten"), ({"max_material": -5}, "Höchstmenge Material"),
    ({"min_fighters": 1e9}, "Kleine Jäger"), ({"min_torpedoes": -1}, "Torpedo-Lagerplatz"),
    ({"min_speed": 1e9}, "Tempo mindestens"), ({"min_agility": "flink"}, "Wendigkeit"),
    ({"unknown": 1}, "unbekannte Angabe"), ("viel", "Zielvorgaben"),
])
def test_wrong_targets_are_refused_in_german(make, targets, word):
    api = make()
    job = done_job(api)
    response = api.post(f"/api/jobs/{job}/build", json={"interior": {}, "targets": targets})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "Zielvorgaben" in detail and word in detail


def test_not_a_number_is_refused(make):
    api = make()
    job = done_job(api)
    response = api.post(
        f"/api/jobs/{job}/build", content='{"interior": {}, "targets": {"min_speed": NaN}}',
        headers={"content-type": "application/json"})
    assert response.status_code == 422 and "Tempo" in response.json()["detail"]


def test_impossible_wishes_are_known_without_building(make, calls):
    api = make()

    def ask(**body):
        response = api.post("/api/interior/impossible", json=body)
        assert response.status_code == 200, response.json()
        return response.json()

    found = ask(targets={"min_slots": 10, "min_fighters": 3, "min_speed": 300})
    assert set(found) == {"min_slots", "min_fighters"}
    assert "Titan" in found["min_slots"] and "Trinium" in found["min_fighters"]
    assert ask(interior={"material": 6}, targets={"min_slots": 10, "min_fighters": 3}) == {}
    assert ask(interior={"enabled": False}, targets={"min_slots": 10}) == {}
    assert calls == []
    assert api.post("/api/interior/impossible", json={"targets": {"min_slots": -1}}).status_code == 422


def test_the_choices_name_the_steps_of_agility(make):
    choices = make().get("/api/interior/options").json()
    assert choices["agility"] == [
        {"id": "low", "label": "träge"}, {"id": "medium", "label": "mittel"},
        {"id": "high", "label": "wendig"}]


def run_cli(tmp_path, monkeypatch, *words):
    (tmp_path / "a.png").write_bytes(b"x")
    seen = []
    monkeypatch.setattr(jobs, "JobStore", lambda: type("Store", (), {"close": lambda s: None})())
    monkeypatch.setattr(jobs, "run_ship", lambda *a, **k: seen.append(k.get("targets")))
    jobs.main([*words, str(tmp_path / "a.png")])
    return seen[0]


def test_the_command_line_takes_every_target(tmp_path, monkeypatch):
    assert run_cli(tmp_path, monkeypatch) is None
    assert run_cli(
        tmp_path, monkeypatch, "--kosten", "40.000", "--materialmenge", "25000", "--slots", "6",
        "--jaeger", "12", "--torpedos", "50,5", "--tempo", "450", "--wendigkeit", "träge",
    ) == jobs.TargetSettings(
        max_credits=40000, max_material=25000, min_slots=6, min_fighters=12, min_torpedoes=50.5,
        min_speed=450, min_agility="low")


@pytest.mark.parametrize("words", [
    ("--slots", "-1"), ("--slots", "2,5"), ("--kosten", "viel"), ("--tempo", "nan"),
    ("--wendigkeit", "flink"), ("--jaeger",),
])
def test_the_command_line_refuses_wrong_targets(tmp_path, words):
    with pytest.raises(SystemExit, match="Aufruf"):
        jobs.main([*words, str(tmp_path / "a.png")])


def test_the_help_lists_the_targets(capsys):
    jobs.main(["--help"])
    out = capsys.readouterr().out
    for word in ("--kosten", "--materialmenge", "--slots", "--jaeger", "--torpedos", "--tempo",
                 "--wendigkeit"):
        assert word in out


def test_the_ship_task_prints_the_checks(make, tmp_path, capsys):
    api = make()
    (tmp_path / "a.png").write_bytes(picture())
    targets = jobs.TargetSettings(min_speed=1, min_slots=40)
    jobs.run_ship(api.store, tmp_path / "a.png", tmp_path / "out", targets=targets)
    out = capsys.readouterr().out
    assert "erfüllt: Tempo mindestens" in out and "verfehlt: Slots mindestens" in out
    jobs.run_ship(api.store, tmp_path / "a.png", tmp_path / "off", interior=None, targets=targets)
    out = capsys.readouterr().out
    assert "Ohne Innenleben wirken die Zielvorgaben nicht." in out and "erfüllt" not in out
