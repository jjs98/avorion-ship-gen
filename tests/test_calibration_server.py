import json
import os
import random
import subprocess
import sys

import pytest

from avogen.blockshapes import block_vertices
from avogen.calibration import server, shapes
from avogen.calibration.probes import cube_probe
from avogen.calibration.server import (
    GALAXY,
    CalibrationError,
    parse_records,
    run_command,
    run_probe,
)
from avogen.game import DATA_DIR, WORK_DIR
from avogen.shipfile import ship_to_xml


def pid_alive(pid_file) -> bool:
    pid = pid_file.read_text()
    if os.name != "nt":
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            return False
        return True
    listing = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, errors="replace"
    ).stdout
    return pid in listing.split()


class FakeServer(list):
    """Command line of a fake server that knows where it stored its PID."""

    def __init__(self, folder):
        script = folder / "fake_server.py"
        self.pid_file = folder / "pid"
        script.write_text(
            "import os, pathlib, sys, time\n"
            "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\n"
            "print('hello log', flush=True)\n"
            "time.sleep(30)\n"
        )
        # The base interpreter: a venv python.exe would only be a launcher for a child process.
        super().__init__([sys._base_executable, str(script), str(self.pid_file)])


@pytest.fixture
def fake_server(tmp_path):
    return FakeServer(tmp_path)


def test_parse_records_ignores_other_lines():
    log = '2026-12-27| Loading\n2026-12-27| AVOCAL|{"kind":"done","n":2}\nAVOCAL|{"kind":"x"}\n'
    assert parse_records(log) == [{"kind": "done", "n": 2}, {"kind": "x"}]


def test_parse_records_reports_truncated_json():
    with pytest.raises(CalibrationError, match="incomplete"):
        parse_records('AVOCAL|{"kind":')


def test_timeout_kills_process_and_shows_log(fake_server):
    with pytest.raises(CalibrationError, match="hello log"):
        run_command(fake_server, timeout_s=1)
    assert not pid_alive(fake_server.pid_file)


def test_failed_taskkill_still_kills_process(fake_server, monkeypatch):
    real_run = subprocess.run

    def run(cmd, **kwargs):
        if cmd[0] == "taskkill":
            return subprocess.CompletedProcess(cmd, 1)
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(CalibrationError, match="Time limit"):
        run_command(fake_server, timeout_s=1)
    assert not pid_alive(fake_server.pid_file)


def test_only_one_run_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "WORK_DIR", tmp_path)
    with server._alone():
        with pytest.raises(CalibrationError, match="using the server"):
            with server._alone(patience_s=0):
                pass
    with server._alone(patience_s=0):
        pass


@pytest.mark.game
def test_server_reports_plan_and_error_records():
    xml = ship_to_xml(cube_probe(1, 0, 4.0))
    records = run_probe(
        "return {types = {}, plans = {"
        f'{{id = "ok", xml = [==[{xml}]==]}}, {{id = "bad", xml = "garbage"}}'
        "}}"
    )
    assert [(r["kind"], r.get("id")) for r in records] == [
        ("plan", "ok"),
        ("error", "bad"),
        ("done", None),
    ]


@pytest.mark.game
def test_server_reports_block_type():
    records = run_probe('return {types = {"Hull", "Engine"}, plans = {}}')
    types = {r["name"]: r["value"] for r in records if r["kind"] == "type"}
    assert types["Hull"] == 1 and types["Engine"] == 3
    assert records[-1]["kind"] == "done"

    # The galaxy is recreated per run, so these are the logs of every start of this run.
    logs = [p.read_text(errors="replace") for p in (WORK_DIR / GALAXY).glob("serverlog*.txt")]
    assert logs
    for log in logs:
        assert "Backup creation enabled" not in log
        assert "Backup creation disabled" in log


@pytest.mark.game
def test_game_shows_every_hull_shape_as_block_vertices_predicts():
    block_types = json.loads((DATA_DIR / "block_types.json").read_text())
    # another size than the one the shapes were measured with
    half = (3, 7, 5)
    blocks = {}
    for shape, name in shapes.SHAPE_TYPES.items():
        if shape == "Box":
            continue
        look, up = random.choice([o for o in shapes.ORIENTATIONS if o != (1, 3)])
        blocks[f"{shape}/{look}/{up}"] = shapes.single_block(block_types[name], look, up, half)

    hits, errors = shapes.scan(blocks, half)

    assert not errors
    cast = shapes.rays(half)
    for key, block in blocks.items():
        expected = shapes.hit_distances(block_vertices(block), cast)
        assert hits[key] == pytest.approx(expected, abs=shapes.TOLERANCE), key
