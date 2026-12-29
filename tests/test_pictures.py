import importlib.util
import json
import sys
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from avogen.app import jobs, pictures, server
from avogen.interior.options import CLASSES
from avogen.shape import setup
from test_jobs import FAKE_WORKER as SHIP_WORKER
from test_jobs import ORIGIN, gone, picture

FAKE_WORKER = """
import json, os, subprocess, sys, time
from pathlib import Path
from PIL import Image

mode, folder, model = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
order = json.loads((folder / "prompt.json").read_text(encoding="utf-8"))

def report(**event):
    print(json.dumps(event), flush=True)

def draw(n):
    part = folder / f"image{n}.part"
    Image.new("RGB", (8, 8), (40 * n, 0, 0)).save(part, format="PNG")
    part.replace(folder / f"image{n}.png")
    report(image=n)

def hang():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    (folder / "pids.tmp").write_text(json.dumps([os.getpid(), child.pid]))
    os.replace(folder / "pids.tmp", folder / "pids.json")
    time.sleep(60)

print("noise of a library")
report(step="Beschreibung lesen")
if mode == "fail":
    report(error="Der Grafikspeicher reicht nicht.")
    sys.exit(1)
if mode == "crash":
    sys.exit(3)
if mode == "sleep":
    hang()
for n, _ in enumerate(order["seeds"], 1):
    report(step=f"Bild {n} von 4 erzeugen")
    if mode == "slow":
        time.sleep(1)
    draw(n)
    if mode == "partial":
        hang()
report(done=True)
"""


@pytest.fixture(scope="module")
def scripts(tmp_path_factory):
    folder = tmp_path_factory.mktemp("fake")
    (folder / "pictures.py").write_text(FAKE_WORKER, encoding="utf-8")
    (folder / "ship.py").write_text(SHIP_WORKER, encoding="utf-8")
    return folder


@pytest.fixture
def make(scripts, tmp_path):
    stores = []

    def make(mode="done", ship="sleep", ready=True, **limits):
        model = tmp_path / "model"
        model.mkdir(exist_ok=True)
        if ready:
            (model / setup.MARKER).write_text(setup.PICTURE_REVISION, encoding="utf-8")
        store = pictures.PictureStore(
            tmp_path / "pictures", [sys.executable, str(scripts / "pictures.py"), mode], model,
            **limits)
        ships = jobs.JobStore(
            tmp_path / "jobs", [sys.executable, str(scripts / "ship.py"), ship, "no mesh"])
        stores.extend([store, ships])
        api = TestClient(
            server.create_app(tmp_path / "ships", jobs=ships, pictures=store),
            base_url="http://127.0.0.1", headers=ORIGIN)
        api.store, api.ships, api.model = store, ships, model
        return api

    yield make
    for store in stores:
        store.close()


def start(api, prompt="Ein Frachter"):
    return api.post("/api/pictures", json={"prompt": prompt})


def status(api, run):
    return api.get(f"/api/pictures/{run}").json()


def until(api, run, test=lambda s: s["state"] != "running", timeout=20):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        found = status(api, run)
        if test(found):
            return found
        time.sleep(0.02)
    raise AssertionError(found)


def pids(api, run):
    path = api.store.folder / run / "pids.json"
    end = time.monotonic() + 10
    while not path.is_file():
        assert time.monotonic() < end
        time.sleep(0.02)
    return json.loads(path.read_text())


def order(api, run):
    return json.loads((api.store.folder / run / "prompt.json").read_text(encoding="utf-8"))


def test_four_pictures(make):
    api = make()
    run = start(api).json()["id"]
    assert until(api, run) == {
        "state": "done", "step": "Fertig", "message": None, "prompt": "Ein Frachter",
        "images": [1, 2, 3, 4]}
    reply = api.get(f"/api/pictures/{run}/2")
    assert reply.headers["content-type"] == "image/png" and reply.content.startswith(b"\x89PNG")
    found = order(api, run)
    assert "size" not in found and len(set(found["seeds"])) == 4
    other = start(api).json()["id"]
    until(api, other)
    assert order(api, other)["seeds"] != found["seeds"]


def test_the_class_reaches_the_worker(make):
    api = make()
    assert api.post("/api/pictures", json={"prompt": "x", "ship_class": "tank"}).status_code == 422
    run = api.post("/api/pictures", json={"prompt": "x", "ship_class": "fighter"}).json()["id"]
    until(api, run)
    assert order(api, run)["class"] == "fighter"


def test_only_a_fighter_looks_like_one():
    spec = importlib.util.spec_from_file_location("imagegen_worker", pictures.COMMAND[1])
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    assert set(worker.KINDS) == set(worker.VARIANTS) == set(CLASSES)
    for kind in CLASSES:
        prompts = [worker.full_prompt("Rot.", n, kind) for n in range(pictures.COUNT)]
        assert len(set(prompts)) == pictures.COUNT
        assert all(("cockpit" in p) == (kind == "fighter") for p in prompts)
        assert all(("crew of three hundred" in p) == (kind != "fighter") for p in prompts)


def test_pictures_appear_one_by_one(make):
    api = make("partial")
    run = start(api).json()["id"]
    found = until(api, run, lambda s: s["images"])
    assert (found["state"], found["images"], found["step"]) == ("running", [1], "Bild 1 von 4 erzeugen")
    assert api.get(f"/api/pictures/{run}/2").status_code == 404


@pytest.mark.parametrize("number", ["0", "5", "99"])
def test_only_the_pictures_of_the_run(make, number):
    api = make()
    run = start(api).json()["id"]
    until(api, run)
    assert api.get(f"/api/pictures/{run}/{number}").status_code == 404


def test_the_description_keeps_its_characters(make):
    api = make()
    run = start(api, '  Ein "Jäger"\r\nmit Flügeln – größer\n\'als\' $(x) &  ').json()["id"]
    expected = 'Ein "Jäger" mit Flügeln – größer \'als\' $(x) &'
    assert until(api, run)["prompt"] == expected
    assert order(api, run)["prompt"] == expected


@pytest.mark.parametrize("prompt", ["", "   \n\r\n  ", "x" * 501])
def test_empty_or_long_descriptions_are_refused(make, prompt):
    api = make()
    reply = start(api, prompt)
    assert reply.status_code == 422 and "eschreib" in reply.json()["detail"]
    assert not api.store.folder.exists()


def test_the_longest_description(make):
    api = make()
    assert start(api, f"  {'x' * 500}\n").status_code == 200


def test_a_broken_character_is_no_crash(make):
    api = make()
    reply = api.post(
        "/api/pictures", content=b'{"prompt": "a \\ud800 b"}',
        headers={"content-type": "application/json"})
    assert reply.status_code in (200, 422)


@pytest.mark.parametrize("body", [b"{}", b'{"prompt": 3}', b"no json"])
def test_other_bodies_are_refused(make, body):
    reply = make().post("/api/pictures", content=body, headers={"content-type": "application/json"})
    assert reply.status_code == 422


@pytest.mark.parametrize("headers", [{"origin": "http://evil.example"}, {"host": "evil.example"}])
def test_foreign_pages_are_refused(make, headers):
    api = make()
    reply = api.post("/api/pictures", json={"prompt": "x"}, headers=headers)
    assert reply.status_code in (400, 403)
    assert api.delete(f"/api/pictures/{'0' * 16}", headers=headers).status_code in (400, 403)


@pytest.mark.parametrize("mode, message", [
    ("fail", "Der Grafikspeicher reicht nicht."), ("crash", "unerwartet abgebrochen")])
def test_a_failed_run_says_why(make, mode, message):
    api = make(mode)
    run = start(api).json()["id"]
    found = until(api, run)
    assert found["state"] == "failed" and message in found["message"]
    assert str(api.store.folder) not in found["message"]
    again = start(api).json()["id"]  # the lock was released
    until(api, again)


def test_a_stuck_step_ends_the_run(make):
    api = make("sleep", step_timeout=2)
    run = start(api).json()["id"]
    processes = pids(api, run)
    found = until(api, run)
    assert found["state"] == "failed" and "zu lange" in found["message"]
    gone(processes)


def test_the_time_limit_is_per_step(make):
    api = make("slow", step_timeout=2.5)
    run = start(api).json()["id"]
    assert until(api, run)["state"] == "done"


def test_cancel_ends_the_process_tree_and_frees_the_ai(make):
    api = make("sleep")
    run = start(api).json()["id"]
    processes = pids(api, run)
    reply = api.delete(f"/api/pictures/{run}")
    assert reply.json()["state"] == "cancelled"
    gone(processes)
    assert start(api).status_code == 200


def test_the_end_of_the_server_ends_the_run(make):
    api = make("sleep")
    with api:
        run = start(api).json()["id"]
        processes = pids(api, run)
    gone(processes)
    assert start(api).status_code == 503


def test_unknown_run(make):
    api = make()
    for reply in (api.get(f"/api/pictures/{'0' * 16}"), api.delete("/api/pictures/nope")):
        assert reply.status_code == 404 and "erneut" in reply.json()["detail"]


def test_one_picture_run_at_a_time(make):
    api = make("sleep")
    start(api)
    reply = start(api)
    assert reply.status_code == 409 and "Bilder" in reply.json()["detail"]


def test_no_ship_while_pictures_are_made(make):
    api = make("sleep")
    start(api)
    reply = api.post("/api/jobs", content=picture(), headers={"content-type": "image/png"})
    assert reply.status_code == 409 and "Bilder" in reply.json()["detail"]
    # "mise run ship" is another process: it only sees the lock
    with pytest.raises(jobs.JobError, match="Bilder"):
        api.ships.create(picture())


def test_no_pictures_while_a_ship_is_made(make):
    api = make()
    api.ships.create(picture())
    reply = start(api)
    assert reply.status_code == 409 and "Schiff" in reply.json()["detail"]


def test_no_pictures_while_another_process_uses_the_ai(make):
    api = make()
    lock = jobs._AiLock(api.store.lock_file)
    assert lock.acquire()
    try:
        reply = start(api)
        assert reply.status_code == 409 and "mise run ship" in reply.json()["detail"]
    finally:
        lock.release()
    assert start(api).status_code == 200


def test_both_stores_share_the_lock():
    assert pictures.PictureStore().lock_file == jobs.JobStore().lock_file


def test_available(make):
    assert make().get("/api/pictures/available").json() == {"available": True, "reason": None}


@pytest.mark.parametrize("missing", ["python", "model", "old model"])
def test_not_set_up(make, missing, tmp_path):
    api = make(ready=missing != "model")
    if missing == "python":
        api.store.command[0] = str(tmp_path / "no" / "python.exe")
    if missing == "old model":
        (api.model / setup.MARKER).write_text("earlier", encoding="utf-8")
    found = api.get("/api/pictures/available").json()
    assert not found["available"] and "mise run setup-bilder" in found["reason"]
    reply = start(api)
    assert reply.status_code == 503 and reply.json()["detail"] == found["reason"]


def test_the_worker_of_the_app():
    assert pictures.COMMAND[0].endswith(("python.exe", "python"))
    assert "imagegen" in pictures.COMMAND[0] and pictures.COMMAND[1].endswith("worker.py")


def test_only_ten_old_runs_are_kept(make):
    api = make()
    api.store.folder.mkdir()
    (api.store.folder / "notes").mkdir()
    for n in range(14):
        (api.store.folder / f"{n:016x}").mkdir()
    run = start(api).json()["id"]
    until(api, run)
    kept = sorted(p.name for p in api.store.folder.iterdir())
    assert len(kept) == 12 and run in kept and "notes" in kept


def test_the_app_knows_the_view_of_its_own_pictures(tmp_path):
    """What the worker notes in a picture is read when that picture becomes a ship."""
    from avogen.app import jobs
    from avogen.build import colors

    spec = importlib.util.spec_from_file_location("imagegen_worker", pictures.COMMAND[1])
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    for number, info in ((1, worker.seen_from()), (2, None)):
        file = tmp_path / jobs.numbered("input.png", number)
        Image.new("RGB", (8, 8)).save(file, pnginfo=info)
        assert (jobs.read_image(file.read_bytes()).info.get(colors.STERN) == "stern") == (
            number == 1)
        cutout = Image.new("RGBA", (8, 8))
        jobs._note_finds(cutout, tmp_path, number)
        assert (colors.STERN in cutout.info) == (number == 1)
