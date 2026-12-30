import io
import json
import math
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from avogen.app import jobs, server
from avogen.build import colors as coloring
from avogen.blockshapes import block_vertices
from avogen.build.hull import check_ship
from avogen.shipfile import Block, Ship, read_ship
from test_colors import GREY, RED, box, painted, render

ORIGIN = {"origin": "http://127.0.0.1"}

FAKE_WORKER = """
import json, os, shutil, subprocess, sys, time
from pathlib import Path
from PIL import Image

mode, mesh, folder = sys.argv[1], sys.argv[2], Path(sys.argv[3])

def report(**event):
    print(json.dumps(event), flush=True)

print("noise of a library")
report(step="Bild freistellen")
if mode == "fail":
    report(error="Der Grafikspeicher reicht nicht.")
    sys.exit(1)
if mode == "crash":
    sys.exit(3)
if mode == "sleep":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    (folder / "pids.tmp").write_text(json.dumps([os.getpid(), child.pid]))
    os.replace(folder / "pids.tmp", folder / "pids.json")
    time.sleep(60)
if mode == "slow":
    for number in range(4):
        report(step=f"3D-Form {number + 1} von 4 erzeugen")
        time.sleep(1)
for path in sorted(folder.glob("input*.png")):
    number = path.stem[5:]
    if mode == "first_fails" and not number:
        continue
    with Image.open(path) as image:
        image.save(folder / f"cutout{number}.png")
    if mode == "partial" and number == "2":
        continue
    other = Path(mesh).with_name(f"mesh{number}.glb")
    shutil.copy(other if other.is_file() else mesh, folder / f"mesh{number}.glb")
report(done=True)
"""


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    folder = tmp_path_factory.mktemp("fake")
    script = folder / "worker.py"
    script.write_text(FAKE_WORKER, encoding="utf-8")
    # asymmetric in every direction, so that a turned ship differs from the original
    points = [(x, y, z) for x in (-2, 2) for y, z in ((0, 0), (2, 0), (0, 5))]
    points += [(3, 0, 0), (0, 3, 1)]
    mesh = folder / "mesh.glb"
    trimesh.convex.convex_hull(points).export(mesh)
    return script, mesh


@pytest.fixture
def make(fake, tmp_path):
    ships = tmp_path / "ships"
    ships.mkdir()
    stores = []

    def make(mode="done", ships_dir=ships, jobs_dir=None, mesh=None, **limits):
        script, default = fake
        mesh = mesh or default
        store = jobs.JobStore(
            jobs_dir or tmp_path / "jobs", [sys.executable, str(script), mode, str(mesh)],
            **{"resolution": 48} | limits)
        stores.append(store)
        api = TestClient(
            server.create_app(ships_dir, jobs=store), base_url="http://127.0.0.1",
            headers=ORIGIN)
        api.store, api.ships, api.folder = store, ships, store.folder
        return api

    yield make
    for store in stores:
        store.close()


def picture(format="PNG", size=(8, 6), **options) -> bytes:
    data = io.BytesIO()
    Image.new("RGB", size, "red").save(data, format, **options)
    return data.getvalue()


def upload(api, data=None, kind="image/png", **headers):
    return api.post(
        "/api/jobs", content=picture() if data is None else data,
        headers={"content-type": kind} | headers)


def finish(api, job, timeout=20):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        status = api.get(f"/api/jobs/{job}").json()
        if status["state"] != "running":
            return status
        time.sleep(0.02)
    raise AssertionError("still running")


def done_job(api):
    job = upload(api).json()["id"]
    assert finish(api, job)["state"] == "done"
    return job


def pids(api, job):
    path = api.folder / job / "pids.json"
    end = time.monotonic() + 10
    while not path.is_file():
        assert time.monotonic() < end
        time.sleep(0.02)
    return json.loads(path.read_text())


def alive(pid) -> bool:
    out = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out.split()


def gone(processes):
    end = time.monotonic() + 5
    while any(map(alive, processes)):
        assert time.monotonic() < end, "process left"
        time.sleep(0.1)


def test_from_upload_to_ship_and_export(make):
    api = make()
    response = upload(api)
    assert response.status_code == 200
    job = response.json()["id"]

    assert finish(api, job) == {"state": "done", "step": "Fertig", "message": None}
    ship = api.get(f"/api/jobs/{job}/ship").json()
    assert set(ship) == {
        "name", "size", "blocks", "iou", "notes", "symmetric", "shape", "best", "shapes", "images",
        "one_sided", "values", "placed", "interior_notes", "interior", "checks", "length",
        "turrets"}
    assert ship["blocks"] and ship["size"][2] == pytest.approx(30, rel=1e-6)
    assert 0 < ship["iou"] <= 1 and isinstance(ship["notes"], list)

    name = api.post(f"/api/jobs/{job}/export", json={"name": "Alpha"})
    assert name.json() == {"name": "Alpha"}
    assert api.post(f"/api/jobs/{job}/export", json={"name": "Alpha"}).json() == {
        "name": "Alpha (2)"}
    assert len(read_ship(api.ships / "Alpha.xml").blocks) == len(ship["blocks"])


def test_only_the_export_writes_to_the_ships_folder(make):
    api = make()
    job = done_job(api)
    api.post(f"/api/jobs/{job}/build", json={"length": 50})
    api.get(f"/api/jobs/{job}/ship")
    assert list(api.ships.iterdir()) == []


def test_export_without_ships_folder(make, tmp_path):
    api = make(ships_dir=tmp_path / "Avorion" / "ships")
    job = done_job(api)
    response = api.post(f"/api/jobs/{job}/export", json={"name": "Alpha"})
    assert response.status_code == 409 and "Schiffsordner" in response.json()["detail"]
    assert not (tmp_path / "Avorion").exists()


@pytest.mark.parametrize("body", [{"name": "CON"}, {"name": "..\\x"}, {}, {"name": 5}])
def test_export_rejects_bad_names(make, body):
    api = make()
    job = done_job(api)
    response = api.post(f"/api/jobs/{job}/export", json=body)
    assert response.status_code == 422 and isinstance(response.json()["detail"], str)
    assert list(api.ships.iterdir()) == []


def test_build_with_new_options(make):
    api = make()
    job = done_job(api)
    response = api.post(f"/api/jobs/{job}/build", json={"length": 60, "detail": 300})
    assert response.status_code == 200
    assert response.json()["size"][2] == pytest.approx(60, rel=1e-6)
    assert api.get(f"/api/jobs/{job}/ship").json() == response.json()


@pytest.mark.parametrize("body", [
    '{"length": NaN}', '{"length": Infinity}', '{"length": 0}', '{"length": 1e9}',
    '{"detail": 299}', '{"detail": 2001}', '{"symmetry": "maybe"}', '{"unbekannt": 1}', "[", "[]",
])
def test_build_rejects_bad_options(make, body):
    api = make()
    job = done_job(api)
    response = api.post(
        f"/api/jobs/{job}/build", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422 and isinstance(response.json()["detail"], str)


@pytest.mark.parametrize("front,up", [(True, False), (False, True), (True, True)])
def test_flips_are_rotations_of_the_finished_ship(make, front, up):
    api = make()
    job = done_job(api)
    plain = api.post(f"/api/jobs/{job}/build", json={}).json()
    turned = api.post(
        f"/api/jobs/{job}/build", json={"flip_front": front, "flip_up": up}).json()

    def solids(ship, sign):
        result = []
        for b in ship["blocks"]:
            block = Block(
                b["id"], b["parent"], tuple(b["lower"]), tuple(b["upper"]), b["type"],
                b["material"], b["look"], b["up"], b["color"])
            result.append((b["color"], sorted(
                tuple(round(s * v, 6) + 0.0 for s, v in zip(sign, p))
                for p in block_vertices(block))))
        return sorted(result)

    sign = [1, 1, 1]
    if front:
        sign = [-sign[0], sign[1], -sign[2]]
    if up:
        sign = [-sign[0], -sign[1], sign[2]]
    assert solids(turned, (1, 1, 1)) == solids(plain, sign)
    assert solids(turned, (1, 1, 1)) != solids(plain, (1, 1, 1))
    assert check_ship(api.store.result(job).ship) == []


def test_a_newer_build_supersedes_an_older_one(make, monkeypatch):
    api = make()
    job = done_job(api)
    build = jobs.build_ship
    started, release = threading.Event(), threading.Event()

    def slow(mesh, image, options, analysis=None):
        if options.detail == 400:
            started.set()
            assert release.wait(10)
        return build(mesh, image, options, analysis)

    monkeypatch.setattr(jobs, "build_ship", slow)
    answers = {}

    def request(length):
        answers[length] = api.post(
            f"/api/jobs/{job}/build", json={"length": length, "detail": length * 10})

    with api:
        older = threading.Thread(target=request, args=(40,))
        older.start()
        assert started.wait(10)
        newer = threading.Thread(target=request, args=(50,))
        newer.start()
        end = time.monotonic() + 10
        while api.store.get(job).requests < 2:
            assert time.monotonic() < end
            time.sleep(0.01)
        # the event loop answers while a ship is being built
        assert api.get(f"/api/jobs/{job}").status_code == 200
        release.set()
        older.join(20)
        newer.join(20)
        assert answers[40].status_code == 409
        assert answers[50].status_code == 200
        assert api.get(f"/api/jobs/{job}/ship").json()["size"][2] == pytest.approx(50, rel=1e-6)


def test_second_job_and_early_build_are_refused_and_cancel_kills_the_tree(make):
    api = make("sleep")
    job = upload(api).json()["id"]
    processes = pids(api, job)
    assert all(map(alive, processes))
    assert api.get(f"/api/jobs/{job}").json()["step"] == "Bild freistellen"

    assert upload(api).status_code == 409
    assert api.post(f"/api/jobs/{job}/build", json={}).status_code == 409
    assert api.get(f"/api/jobs/{job}/ship").status_code == 409
    assert api.post(f"/api/jobs/{job}/export", json={"name": "a"}).status_code == 409

    response = api.delete(f"/api/jobs/{job}")

    assert response.json()["state"] == "cancelled"
    gone(processes)
    assert api.get(f"/api/jobs/{job}").json()["state"] == "cancelled"
    assert api.post(f"/api/jobs/{job}/build", json={}).status_code == 409
    second = upload(api)
    assert second.status_code == 200
    api.delete(f"/api/jobs/{second.json()['id']}")


def test_server_shutdown_kills_the_tree(make):
    api = make("sleep")
    with api:
        processes = pids(api, upload(api).json()["id"])
    gone(processes)


@pytest.mark.parametrize("mode,text", [("fail", "Grafikspeicher"), ("crash", "abgebrochen")])
def test_failure_of_the_worker_is_a_german_message(make, mode, text):
    api = make(mode)
    job = upload(api).json()["id"]
    status = finish(api, job)
    assert status["state"] == "failed" and text in status["message"]
    assert api.post(f"/api/jobs/{job}/build", json={}).status_code == 409
    assert upload(api).status_code == 200


@pytest.mark.parametrize("data,kind", [
    (b"kein Bild", "image/png"), (b"", "image/png"), (picture("GIF"), "image/png"),
    (picture("PNG")[:40], "image/png"), (picture(), "text/plain"),
    (picture(size=(8000, 6000)), "image/png"),
], ids=["text", "leer", "gif", "abgeschnitten", "typ", "zu viele Pixel"])
def test_not_an_image(make, data, kind):
    api = make()
    response = upload(api, data, kind)
    assert response.status_code == 422 and isinstance(response.json()["detail"], str)
    assert not api.folder.exists() or list(api.folder.iterdir()) == []
    assert upload(api).status_code == 200


def test_too_large_upload(make):
    api = make()
    assert upload(api, b"x" * (20 * 1024 * 1024 + 1)).status_code == 413

    def chunks():  # without a content length
        for _ in range(21):
            yield b"x" * (1024 * 1024)

    assert api.post(
        "/api/jobs", content=chunks(), headers={"content-type": "image/png"}).status_code == 413


@pytest.mark.parametrize("format", ["PNG", "JPEG", "WEBP", "BMP"])
def test_formats_and_exif_orientation(make, format):
    api = make()
    options = {}
    if format == "JPEG":
        exif = Image.Exif()
        exif[0x0112] = 6  # turned by 90 degrees
        options["exif"] = exif.tobytes()
    job = upload(api, picture(format, **options), f"image/{format.lower()}").json()["id"]
    with Image.open(api.folder / job / "input.png") as image:
        assert image.size == ((6, 8) if format == "JPEG" else (8, 6))
    finish(api, job)


@pytest.mark.parametrize("origin", [
    None, "null", "http://evil.example", "http://127.0.0.1:9999", "https://127.0.0.1"])
def test_writing_requests_need_the_own_origin(make, origin):
    api = make()
    job = done_job(api)
    del api.headers["origin"]
    headers = {} if origin is None else {"origin": origin}
    calls = [
        upload(api, **headers),
        api.delete(f"/api/jobs/{job}", headers=headers),
        api.post(f"/api/jobs/{job}/build", json={}, headers=headers),
        api.post(f"/api/jobs/{job}/export", json={"name": "a"}, headers=headers),
    ]
    assert [c.status_code for c in calls] == [403] * 4
    assert list(api.ships.iterdir()) == []
    assert api.get(f"/api/jobs/{job}").status_code == 200


@pytest.mark.parametrize("job", ["0" * 16, "..", "x", "..%5C..", "A" * 16])
def test_unknown_job(make, job):
    api = make()
    assert api.get(f"/api/jobs/{job}").status_code == 404
    assert api.delete(f"/api/jobs/{job}").status_code in (404, 405)


def test_only_the_last_jobs_are_kept_and_other_folders_stay(make):
    api = make()
    api.folder.mkdir()
    old = [api.folder / f"{n:016x}" for n in range(25)]
    for n, folder in enumerate(old):
        folder.mkdir()
        os.utime(folder, (1000 + n, 1000 + n))
    (api.folder / "meine-notizen").mkdir()
    (api.folder / ("f" * 16)).write_text("Datei")

    job = done_job(api)

    left = {p.name for p in api.folder.iterdir()}
    assert left == {p.name for p in old[6:]} | {job, "meine-notizen", "f" * 16}


def test_ship_task_writes_the_xml(make, tmp_path, capsys):
    api = make()
    image = tmp_path / "Mein Schiff.png"
    image.write_bytes(picture())
    jobs.run_ship(api.store, image, tmp_path / "out")
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["Mein Schiff.xml"]
    assert "Mein Schiff.xml" in capsys.readouterr().out


def link_to(link, target):
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def test_a_link_named_like_a_job_survives_pruning(make, tmp_path):
    api = make()
    api.folder.mkdir()
    target = tmp_path / "wichtig"
    target.mkdir()
    (target / "datei.txt").write_text("bleibt")
    link_to(api.folder / ("e" * 16), target)
    for n in range(25):
        (api.folder / f"{n:016x}").mkdir()
        os.utime(api.folder / f"{n:016x}", (1000 + n, 1000 + n))
    os.utime(target, (1, 1))  # the oldest of all

    done_job(api)

    assert (api.folder / ("e" * 16) / "datei.txt").read_text() == "bleibt"
    assert (target / "datei.txt").read_text() == "bleibt"


def until_building(api, job):
    end = time.monotonic() + 10
    while api.get(f"/api/jobs/{job}").json()["step"] != "Blöcke und Farben bauen":
        assert time.monotonic() < end
        time.sleep(0.01)


def assert_stays_cancelled(api, job):
    assert api.get(f"/api/jobs/{job}").json()["state"] == "cancelled"
    assert api.get(f"/api/jobs/{job}/ship").status_code == 409
    assert api.post(f"/api/jobs/{job}/export", json={"name": "a"}).status_code == 409


def test_cancel_during_the_block_build(make, monkeypatch):
    api = make()
    build = jobs.build_ship
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        started.set()
        assert release.wait(10)
        try:
            return build(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(jobs, "build_ship", slow)
    job = upload(api).json()["id"]
    assert started.wait(10)

    assert api.delete(f"/api/jobs/{job}").json()["state"] == "cancelled"
    release.set()
    assert finished.wait(10)
    time.sleep(0.2)

    assert_stays_cancelled(api, job)


def test_a_cancelled_job_does_not_start_to_build(make, monkeypatch):
    api = make()
    built = []
    monkeypatch.setattr(jobs, "build_ship", lambda *args: built.append(args))
    with api.store._build_lock:
        job = upload(api).json()["id"]
        until_building(api, job)
        api.delete(f"/api/jobs/{job}")
    time.sleep(0.3)

    assert built == []
    assert_stays_cancelled(api, job)


def test_the_ai_has_a_time_limit(make):
    api = make("sleep", ai_timeout=1.5)
    job = upload(api).json()["id"]
    processes = pids(api, job)

    status = finish(api, job)

    assert status["state"] == "failed" and "zu lange" in status["message"]
    assert "die die Grafikkarte nutzen" in status["message"]
    gone(processes)
    assert upload(api).status_code == 200


def test_the_time_limit_holds_for_each_step_of_the_ai(make):
    api = make("slow", ai_timeout=2.5)  # four steps of a second

    assert finish(api, upload(api).json()["id"])["state"] == "done"


def test_only_one_ai_run_across_processes(make, tmp_path):
    first = make("sleep", jobs_dir=tmp_path / "jobs")
    second = make("done", jobs_dir=tmp_path / "other")  # as "mise run ship" next to the app
    job = upload(first).json()["id"]
    processes = pids(first, job)

    response = upload(second)
    assert response.status_code == 409 and "mise run ship" in response.json()["detail"]
    with pytest.raises(jobs.JobError, match="mise run ship"):
        second.store.create(picture())

    first.delete(f"/api/jobs/{job}")
    gone(processes)
    done_job(second)


def test_a_dead_process_releases_the_lock(tmp_path):
    path = tmp_path / "ai.lock"
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import sys, time; from pathlib import Path; from avogen.app.jobs import _AiLock\n"
         "lock = _AiLock(Path(sys.argv[1])); print(lock.acquire(), flush=True); time.sleep(60)",
         str(path)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "True"
        assert not jobs._AiLock(path).acquire()
    finally:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(holder.pid)], capture_output=True) \
            if os.name == "nt" else holder.kill()
        holder.wait()
        holder.stdout.close()
    lock = jobs._AiLock(path)
    end = time.monotonic() + 5
    while not lock.acquire():
        assert time.monotonic() < end
        time.sleep(0.05)
    lock.release()


def test_messages_name_no_local_paths(make, tmp_path, monkeypatch):
    def broken(*args):
        raise OSError(f"kaputt: {tmp_path}")

    api = make("crash")
    job = upload(api).json()["id"]
    messages = [finish(api, job)["message"]]

    api = make()
    job = done_job(api)
    with monkeypatch.context() as patch:
        patch.setattr(jobs, "build_ship", broken)
        messages.append(api.post(f"/api/jobs/{job}/build", json={"detail": 900}).json()["detail"])
        messages.append(finish(api, upload(api).json()["id"])["message"])
    with monkeypatch.context() as patch:
        patch.setattr(jobs, "_Process", broken)
        messages.append(upload(api).json()["detail"])

    assert all(m and str(tmp_path) not in m and "kaputt" not in m for m in messages), messages
    assert upload(api).status_code == 200  # the lock was released


def test_unknown_job_says_what_to_do(make):
    detail = make().get(f"/api/jobs/{'0' * 16}").json()["detail"]
    assert detail.endswith("Bitte das Bild erneut erzeugen.")


@pytest.fixture(scope="module")
def lying(tmp_path_factory):
    """A ship lying along x: a bridge at the -x end, a red mark on top at +x on the +z side."""
    mesh, colors = painted(
        (box((5, 1, 2)), GREY), (box((1, 0.8, 1), (-1.6, 0.9, 0)), GREY),
        (box((1.2, 0.06, 0.7), (1.5, 0.52, 0.55)), RED))
    path = tmp_path_factory.mktemp("lying") / "mesh.glb"
    mesh.export(path)
    data = io.BytesIO()
    render(mesh, colors).save(data, "PNG")
    return path, data.getvalue()


def test_turn_swaps_length_and_width_without_mirroring(make, lying):
    path, image = lying
    api = make(mesh=path, resolution=96)
    job = upload(api, image).json()["id"]
    assert finish(api, job)["state"] == "done"

    def build(**body):
        # the shape as the AI made it: the automatic alignment would turn it already
        response = api.post(f"/api/jobs/{job}/build", json={"align": "off", **body})
        assert response.status_code == 200, response.json()
        return response.json()

    lengthwise = build()
    assert lengthwise["size"][0] > 2 * lengthwise["size"][2]

    ship = build(turn=True, length=40)
    assert ship["size"][2] == pytest.approx(40, rel=1e-6)
    assert ship["size"][2] > 2 * ship["size"][0]
    assert ship["symmetric"]

    ship = build(turn=True, symmetry="off")
    red = []
    for block in ship["blocks"]:
        r, g = int(block["color"][2:4], 16), int(block["color"][4:6], 16)
        if r > 2 * g:
            red.append([(l + u) / 2 for l, u in zip(block["lower"], block["upper"])])
    assert red, {b["color"] for b in ship["blocks"]}
    x, _, z = (sum(axis) / len(red) for axis in zip(*red))
    # (x, z) -> (z, -x): the mark was on the +z side at the +x end
    assert x > 0 and z < 0


def test_length_and_flips_answer_from_the_cache_like_a_full_build(make, monkeypatch):
    api = make()
    job = done_job(api)
    calls = []
    build, analyse = jobs.build_ship, coloring.analyse_image
    monkeypatch.setattr(jobs, "build_ship", lambda *a, **k: (calls.append("build"), build(*a, **k))[1])
    monkeypatch.setattr(
        coloring, "analyse_image", lambda *a: (calls.append("analyse"), analyse(*a))[1])

    def post(body):
        return api.post(f"/api/jobs/{job}/build", json=body).json()

    def fresh(body):
        api.store._cache = None
        return post(body)

    for body in ({"length": 57.3}, {"flip_front": True, "length": 11}, {"flip_up": True}):
        calls.clear()
        cached = post(body)
        assert calls == []
        assert cached == fresh(body)

    calls.clear()
    other = post({"detail": 500, "symmetry": "off", "glow": False})
    assert calls == ["build"]  # the image analysis is kept
    assert other == fresh({"detail": 500, "symmetry": "off", "glow": False})

    calls.clear()
    turned = post({"turn": True})
    assert calls == ["build", "analyse"]
    assert turned != post({}) and turned == fresh({"turn": True})


def test_style_and_plate_axis_build_again(make):
    api = make()
    job = done_job(api)

    def post(body):
        response = api.post(f"/api/jobs/{job}/build", json=body)
        assert response.status_code == 200
        return response.json()

    plates = post({})
    for body in ({"style": "cells"}, {"layers": "lengthwise"}):
        assert post(body) != plates
        assert api.store._cache.options[3:5] == (body.get("style", "plates"),
                                                body.get("layers", "auto"))
    assert api.post(f"/api/jobs/{job}/build", json={"style": "smooth"}).status_code == 422


def test_only_the_newest_job_is_cached(make):
    api = make()
    first = done_job(api)
    second = done_job(api)
    assert api.store._cache.job == second

    assert api.post(f"/api/jobs/{first}/build", json={}).status_code == 200
    assert api.store._cache.job == second

    api.delete(f"/api/jobs/{second}")
    assert api.store._cache is None
    assert api.post(f"/api/jobs/{second}/build", json={}).status_code == 200
    assert api.store._cache is None


def test_ship_task_with_a_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "JobStore", lambda: pytest.fail("no job for a missing file"))
    with pytest.raises(SystemExit, match="nicht gefunden"):
        jobs.main([str(tmp_path / "fehlt.png")])


def test_a_lying_ship_is_aligned_unless_switched_off(make, lying):
    path, image = lying
    api = make(mesh=path, resolution=96)
    job = upload(api, image).json()["id"]
    assert finish(api, job)["state"] == "done"

    def build(body):
        response = api.post(f"/api/jobs/{job}/build", json=body)
        assert response.status_code == 200, response.json()
        return response.json()

    aligned = api.get(f"/api/jobs/{job}/ship").json()
    assert aligned["size"][2] > 2 * aligned["size"][0]
    as_made = build({"align": "off"})
    assert as_made["size"][0] > 2 * as_made["size"][2]
    # the other mesh is not taken from the cache, and the notes come with it
    again = build({})
    assert again["blocks"] == aligned["blocks"] and again["notes"] == aligned["notes"]
    assert api.post(f"/api/jobs/{job}/build", json={"align": "on"}).status_code == 422


@pytest.fixture(scope="module")
def two_shapes(tmp_path_factory):
    """Two images of a ship; the shape of the first is wrong, that of the second right."""
    folder = tmp_path_factory.mktemp("two")
    right, colors = painted(
        (box((2.4, 0.5, 4)), GREY), (box((0.6, 0.6, 1), (0.9, 0.4, -1)), GREY),
        (box((0.5, 0.4, 2), (0, 0, 2.5)), GREY))
    box((4, 1.5, 4)).export(folder / "mesh.glb")
    right.export(folder / "mesh2.glb")
    images = []
    for view in ({"yaw": 35, "pitch": 35}, {"yaw": 10, "pitch": 80}):
        data = io.BytesIO()
        render(right, colors, **view).save(data, "PNG")
        images.append(data.getvalue())
    return folder / "mesh.glb", images


@pytest.fixture
def known_cameras(monkeypatch):
    """No camera search, for tests of the way through the app: shape 2 fits best."""
    camera = jobs.views.Camera(35, 35, 0.2, 0.9)

    def choose(meshes, masks, stop=None):
        found = {(n, False): {i: camera for i in masks} for n in meshes}
        return jobs.views.Choice(max(meshes), {n: False for n in meshes}, found, {})

    @contextmanager
    def searching(tasks):
        yield lambda: [camera] * len(tasks)

    monkeypatch.setattr(jobs.views, "choose", choose)
    monkeypatch.setattr(jobs.views, "searching", searching)


def several(api, images):
    job = api.store.create(images)
    assert finish(api, job, 60)["state"] == "done"
    return job


def test_the_best_of_the_shapes_is_built_and_each_can_be_picked(make, two_shapes, monkeypatch):
    mesh, images = two_shapes
    api = make(mesh=mesh)
    job = several(api, images)
    result = api.store.result(job)
    assert (result.shape, result.shapes) == (2, (1, 2))

    choose = jobs.views.choose
    calls = []
    monkeypatch.setattr(jobs.views, "choose", lambda *a, **k: calls.append(1) or choose(*a, **k))
    picked = api.post(f"/api/jobs/{job}/build", json={"shape": 1})
    assert picked.status_code == 200 and api.store.result(job).shape == 1
    again = api.post(f"/api/jobs/{job}/build", json={}).json()
    assert api.store.result(job).shape == 2 and not calls
    assert again != picked.json()
    missing = api.post(f"/api/jobs/{job}/build", json={"shape": 3})
    assert missing.status_code == 422 and "Bild 3" in missing.json()["detail"]


def test_an_image_without_a_shape_is_a_note(make, two_shapes, known_cameras):
    mesh, images = two_shapes
    api = make("partial", mesh=mesh)
    result = api.store.result(several(api, images))
    assert (result.shape, result.shapes) == (1, (1,))
    assert "Aus Bild 2 ließ sich keine 3D-Form erzeugen." in result.notes


def test_the_shape_of_all_images_is_offered_with_the_others(
        make, two_shapes, known_cameras, monkeypatch):
    mesh, images = two_shapes
    monkeypatch.setattr(jobs.visual_hull, "shape", lambda *args: box((2, 1, 5)))
    api = make(mesh=mesh)
    result = api.store.result(several(api, images))
    assert (result.shape, result.shapes) == (jobs.COMBINED, (1, 2, jobs.COMBINED))


@pytest.mark.parametrize("error", [ValueError, MemoryError])
def test_a_job_goes_on_without_the_shape_of_all_images(
        make, two_shapes, known_cameras, monkeypatch, caplog, error):
    mesh, images = two_shapes

    def broken(*args):
        raise error("broken")

    monkeypatch.setattr(jobs.visual_hull, "shape", broken)
    api = make(mesh=mesh)
    job = several(api, images)
    assert (api.store.result(job).shape, api.store.result(job).shapes) == (2, (1, 2))
    assert "Form aus allen Ansichten" in caplog.text
    missing = api.post(f"/api/jobs/{job}/build", json={"shape": jobs.COMBINED})
    assert missing.status_code == 422
    detail = missing.json()["detail"]
    assert "Alle Ansichten" in detail and "Bild 7" not in detail
    assert "konnte nicht berechnet werden" in detail and "erneut versuchen" in detail
    # what went wrong may have passed by then: asking again computes it again
    monkeypatch.setattr(jobs.visual_hull, "shape", lambda *args: box((2, 1, 5)))
    again = api.post(f"/api/jobs/{job}/build", json={"shape": jobs.COMBINED})
    assert again.status_code == 200 and api.store.result(job).shape == jobs.COMBINED


def test_images_that_allow_no_combined_shape_are_said_so(
        make, two_shapes, known_cameras, monkeypatch):
    mesh, images = two_shapes
    monkeypatch.setattr(jobs.visual_hull, "shape", lambda *args: None)
    api = make(mesh=mesh)
    job = several(api, images)
    missing = api.post(f"/api/jobs/{job}/build", json={"shape": jobs.COMBINED})
    assert missing.status_code == 422 and "gibt es für diese Bilder nicht" in missing.json()["detail"]


def test_cancel_while_the_images_are_combined(make, two_shapes, known_cameras, monkeypatch):
    mesh, images = two_shapes
    started = threading.Event()

    def slow(masks, meshes, stop, told):
        started.set()
        while not stop():
            time.sleep(0.01)
        raise jobs.views.Stopped()

    monkeypatch.setattr(jobs.visual_hull, "shape", slow)
    api = make(mesh=mesh)
    job = api.store.create(images)
    assert started.wait(30)
    api.store.cancel(job)
    assert finish(api, job)["state"] == "cancelled"


def test_a_bad_image_among_several_is_named(make):
    api = make()
    with pytest.raises(jobs.JobError, match="^Bild 2: "):
        api.store.create([picture(), b"nothing"])
    with pytest.raises(jobs.JobError, match="1 bis 6"):
        api.store.create([picture()] * 7)
    assert not api.store.busy()


def test_several_images_are_uploaded_as_form_data(make, two_shapes, known_cameras):
    mesh, images = two_shapes
    api = make(mesh=mesh)
    response = api.post("/api/jobs", files=[
        ("images", (f"{n}.png", data, "image/png")) for n, data in enumerate(images, 1)])
    assert response.status_code == 200, response.json()
    job = response.json()["id"]
    assert finish(api, job, 60)["state"] == "done"
    for n, data in enumerate(images, 1):
        with Image.open(api.folder / job / jobs.numbered("input.png", n)) as saved:
            assert saved.tobytes() == Image.open(io.BytesIO(data)).tobytes()
    ship = api.get(f"/api/jobs/{job}/ship").json()
    assert (ship["shape"], ship["best"], ship["shapes"], ship["images"]) == (2, 2, [1, 2], 2)


@pytest.mark.parametrize("contents,status,text", [
    ([picture(), b"nothing"], 422, "Bild 2: "),
    ([picture()] * 7, 422, "1 bis 6"),
    ([picture(), b"x" * (jobs.MAX_UPLOAD + 1)], 413, "Bild 2: "),
    ([b"x" * (jobs.MAX_UPLOAD - 1)] * 4, 413, "zusammen größer als 60 MB"),
])
def test_bad_uploads_of_several_images_are_refused(make, contents, status, text):
    api = make()
    response = api.post("/api/jobs", files=[
        ("images", (f"{n}.png", data, "image/png")) for n, data in enumerate(contents)])
    assert response.status_code == status and text in response.json()["detail"]
    assert not api.store.busy()


def test_form_data_without_images_is_refused(make):
    api = make()
    for headers, body in (
        ({"content-type": "multipart/form-data"}, b""),
        ({"content-type": "multipart/form-data; boundary=x"}, b"rubbish"),
        ({"content-type": "multipart/form-data; boundary=x"}, b"--x--\r\n"),
    ):
        response = api.post("/api/jobs", content=body, headers=headers)
        assert response.status_code == 422 and isinstance(response.json()["detail"], str)


def test_ship_task_takes_several_images(make, two_shapes, known_cameras, tmp_path, capsys):
    mesh, images = two_shapes
    api = make(mesh=mesh)
    paths = []
    for n, data in enumerate(images, 1):
        paths.append(tmp_path / f"Falke {n}.png")
        paths[-1].write_bytes(data)
    jobs.run_ship(api.store, paths, tmp_path / "out")
    assert (tmp_path / "out" / "Falke 1.xml").is_file()
    assert "Form aus Bild 2" in capsys.readouterr().out


def test_cancel_while_the_shapes_are_compared(make, two_shapes, known_cameras, monkeypatch):
    mesh, images = two_shapes
    api = make(mesh=mesh)
    started, go = threading.Event(), threading.Event()
    choose, build, builds = jobs.views.choose, jobs.build_ship, []

    def slow(*args, **kwargs):
        started.set()
        assert go.wait(20)
        return choose(*args, **kwargs)

    monkeypatch.setattr(jobs.views, "choose", slow)
    monkeypatch.setattr(jobs, "build_ship", lambda *a: builds.append(1) or build(*a))
    job = api.store.create(images)
    assert started.wait(20)
    assert api.get(f"/api/jobs/{job}").json()["step"] == "Formen vergleichen"
    api.delete(f"/api/jobs/{job}")
    go.set()
    with api.store._build_lock:  # the build is over
        pass
    assert_stays_cancelled(api, job)
    assert not builds


def test_cancel_while_the_sides_are_searched(make, two_shapes, known_cameras, monkeypatch):
    mesh, images = two_shapes
    api = make(mesh=mesh)
    started, seen, builds = threading.Event(), [], []

    def search(*args, stop=None, told=None):
        started.set()
        end = time.time() + 20
        while time.time() < end:
            if stop and stop():
                seen.append(True)
                raise jobs.views.Stopped()
            time.sleep(0.01)
        raise AssertionError("never stopped")

    monkeypatch.setattr(jobs.views, "analyse", search)
    monkeypatch.setattr(jobs, "build_ship", lambda *a: builds.append(1))
    job = api.store.create(images)
    assert started.wait(20)
    api.delete(f"/api/jobs/{job}")
    with api.store._build_lock:  # the build is over
        pass
    assert seen
    assert_stays_cancelled(api, job)
    assert not builds


def test_a_failing_comparison_still_offers_a_new_build(make, two_shapes, monkeypatch):
    mesh, images = two_shapes
    api = make(mesh=mesh)

    def broken(*args, **kwargs):
        raise RuntimeError("broken")

    monkeypatch.setattr(jobs.views, "choose", broken)
    job = api.store.create(images)
    status = finish(api, job)
    assert status["state"] == "failed" and status["step"] == "Blöcke und Farben bauen"


def test_other_settings_search_no_camera_twice(make, two_shapes, monkeypatch):
    mesh, images = two_shapes
    api = make(mesh=mesh)
    job = several(api, images)
    searched = []
    searching = jobs.views.searching
    monkeypatch.setattr(
        jobs.views, "searching", lambda tasks: searched.extend(tasks) or searching(tasks))
    analyse = coloring.analyse_images
    monkeypatch.setattr(
        coloring, "analyse_images", lambda *a: searched.append("analyse") or analyse(*a))
    for body in ({"align": "off"}, {"turn": True}, {"lay": "upright"}, {}):
        assert api.post(f"/api/jobs/{job}/build", json=body).status_code == 200
        assert api.store.result(job).shape == 2
    assert not searched


@pytest.fixture(scope="module")
def standing_shape(tmp_path_factory):
    """As high as a lying ship is long, and as deep as wide: one image cannot tell."""
    path = tmp_path_factory.mktemp("standing") / "mesh.glb"
    box((2, 5, 2)).export(path)
    return path


def test_the_pose_of_a_shape_can_be_chosen(make, standing_shape):
    api = make(mesh=standing_shape)
    job = done_job(api)

    def build(body):
        response = api.post(f"/api/jobs/{job}/build", json=body)
        assert response.status_code == 200, response.json()
        return response.json()

    auto = build({})
    assert auto["size"][1] > auto["size"][2]
    assert any("Lage" in note for note in auto["notes"])
    flat = build({"lay": "flat"})
    assert flat["size"][2] > 2 * flat["size"][1]
    assert not any("Lage" in note for note in flat["notes"])
    assert build({"lay": "flat", "align": "off"})["size"][2] > 2 * flat["size"][1]
    assert build({"lay": "upright"})["size"] == pytest.approx(auto["size"])
    assert api.post(f"/api/jobs/{job}/build", json={"lay": "lying"}).status_code == 422


def test_a_failed_first_image_leaves_the_others(make, two_shapes):
    mesh, images = two_shapes
    api = make("first_fails", mesh=mesh)
    opaque = picture(size=(40, 30))
    job = api.store.create([images[0], opaque])
    assert finish(api, job)["state"] == "done", api.store.status(job)
    assert api.store.result(job).shape == 2


def spy_on_computations(monkeypatch, record):
    """record(name) at every heavy computation in this process; other processes, which
    do not see the patches, may compute at any time."""
    # everything runs in this process, the worst case (one image, few CPUs)
    monkeypatch.setattr(jobs.views, "_PROCESSES", 1)
    for module, name in (
            (jobs.views, "find_camera"), (jobs.views, "quick_cameras"),
            (jobs.views, "refine_camera"), (jobs.views, "stand_up"),
            (jobs.views.coloring, "analyse_images"), (jobs.orient, "align"),
            (jobs, "build_ship"), (jobs, "build_interior")):
        def spy(*args, _real=getattr(module, name), _name=name, **kwargs):
            record(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(module, name, spy)


def test_the_server_computes_only_with_the_build_lock(make, two_shapes, monkeypatch):
    mesh, images = two_shapes
    api = make(mesh=mesh)
    lock = api.store._build_lock = threading.RLock()  # knows who holds it
    calls = []
    spy_on_computations(monkeypatch, lambda name: calls.append((name, lock._is_owned())))
    job = several(api, images)
    for options in ({"shape": 1}, {"shape": 1, "lay": "flat"}, {"turn": True, "interior": {}}):
        assert api.post(f"/api/jobs/{job}/build", json=options).status_code == 200
    time.sleep(2)  # anything running beside the requests shows itself
    assert {"find_camera", "quick_cameras", "analyse_images", "align", "build_ship",
            "build_interior"} <= {name for name, _ in calls}
    assert not [name for name, held in calls if not held]


def test_nothing_is_computed_after_a_job_is_done(make, two_shapes, monkeypatch):
    mesh, images = two_shapes
    api = make(mesh=mesh)
    late = []
    spy_on_computations(monkeypatch, lambda name: late.append(name) if any(
        job.result for job in list(api.store._jobs.values())) else None)
    several(api, images)
    time.sleep(2)
    assert not late


def test_a_new_job_drops_what_older_jobs_have_computed(make, two_shapes):
    mesh, images = two_shapes
    api = make(mesh=mesh)
    old = several(api, images)
    first = api.post(f"/api/jobs/{old}/build", json={"shape": 1}).json()
    assert api.store.get(old).cameras and api.store.get(old).analyses
    several(api, images)
    job = api.store.get(old)
    assert not (job.choice or job.cameras or job.analyses)
    # and computes them again when asked
    assert api.post(f"/api/jobs/{old}/build", json={"shape": 1}).json() == first


@pytest.mark.parametrize("word, lay", [("auto", "auto"), ("liegend", "flat"), ("ki", "upright")])
def test_the_command_line_takes_the_lay(tmp_path, monkeypatch, word, lay):
    (tmp_path / "a.png").write_bytes(b"x")
    seen = []
    monkeypatch.setattr(jobs, "run_ship", lambda store, images, ships, lay="auto", *rest:
                        seen.append((images, lay)))
    jobs.main(["--lage", word, str(tmp_path / "a.png")])
    assert seen == [([tmp_path / "a.png"], lay)]


def test_the_command_line_refuses_an_unknown_lay(tmp_path):
    with pytest.raises(SystemExit, match="--lage auto\\|liegend\\|ki"):
        jobs.main(["--lage", "quer", str(tmp_path / "a.png")])


def test_the_lay_of_the_command_line_is_used_for_its_ship(make, tmp_path, monkeypatch):
    api = make()
    lays = []
    build = api.store._build
    monkeypatch.setattr(
        api.store, "_build", lambda job, options, *a: lays.append(options.lay) or build(job, options, *a))
    (tmp_path / "a.png").write_bytes(picture())
    jobs.run_ship(api.store, tmp_path / "a.png", tmp_path / "out", lay="upright")
    assert lays == ["upright"]


def test_told_sides_are_used_and_can_be_changed(make, two_shapes, monkeypatch):
    mesh, images = two_shapes
    api = make(mesh=mesh)
    calls = []
    choose = jobs.views.choose_told
    monkeypatch.setattr(
        jobs.views, "choose_told", lambda *a: calls.append(dict(a[2])) or choose(*a))
    files = [("images", (f"{n}.png", data, "image/png")) for n, data in enumerate(images, 1)]
    for wrong in ('{"sides": ["unten"]}', '{"length": 1}', "nothing"):
        refused = api.post("/api/jobs", params={"einstellungen": wrong}, files=files)
        assert refused.status_code == 422 and "Einstellungen" in refused.json()["detail"]
    job = api.post("/api/jobs", params={"einstellungen": json.dumps(
        {"sides": ["front", "auto"], "length": 80})}, files=files).json()["id"]
    assert finish(api, job, 60)["state"] == "done"
    assert calls == [{1: "front"}] and api.store.result(job).shape == 1
    assert api.get(f"/api/jobs/{job}/ship").json()["size"][2] == pytest.approx(80)
    build = f"/api/jobs/{job}/build"
    assert api.post(build, json={"sides": ["front"], "detail": 900}).status_code == 200
    assert len(calls) == 1  # nothing new to compare
    assert api.post(build, json={"sides": ["auto", "back"]}).status_code == 200
    assert calls[1:] == [{2: "back"}] and api.store.result(job).shape == 2
    # a shape of which nothing was told can still be picked
    assert api.post(build, json={"sides": ["auto", "back"], "shape": 1}).status_code == 200
    assert api.post(build, json={}).status_code == 200
    assert calls[2:] == [{}] and api.store.result(job).shape == 2
    assert api.post(build, json={"sides": ["unten"]}).status_code == 422


def test_added_and_missing_sides_are_said():
    def notes(told, known):
        return jobs._side_notes(SimpleNamespace(told=told, known=known))

    whole = {1: "top", 2: "left", 3: "front"}
    assert notes(whole, whole) == []
    added, guessed = notes({1: "top", 2: "left"}, whole)
    assert "Bild 3: Vorn" in added and "geraten" in guessed
    assert len(notes({1: "top", 3: "front"}, whole)) == 1
    (missing,) = notes({3: "front"}, {3: "front"})
    assert "Links oder Rechts" in missing and "Oben oder Unten" in missing
