import io
import json
import math
import os
import subprocess
import sys
import threading
import time

import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from avogen.app import jobs, server
from avogen.blockshapes import block_vertices
from avogen.build.hull import check_ship
from avogen.shipfile import Block, Ship, read_ship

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
with Image.open(folder / "input.png") as image:
    image.convert("RGB").save(folder / "cutout.png")
shutil.copy(mesh, folder / "mesh.glb")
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

    def make(mode="done", ships_dir=ships):
        script, mesh = fake
        store = jobs.JobStore(
            tmp_path / "jobs", [sys.executable, str(script), mode, str(mesh)], resolution=48)
        stores.append(store)
        api = TestClient(
            server.create_app(ships_dir, jobs=store), base_url="http://127.0.0.1",
            headers=ORIGIN)
        api.store, api.ships, api.folder = store, ships, tmp_path / "jobs"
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
    assert set(ship) == {"name", "size", "blocks", "iou", "notes", "symmetric"}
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

    def slow(mesh, image, options):
        if options.length == 40:
            started.set()
            assert release.wait(10)
        return build(mesh, image, options)

    monkeypatch.setattr(jobs, "build_ship", slow)
    answers = {}

    def request(length):
        answers[length] = api.post(f"/api/jobs/{job}/build", json={"length": length})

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
