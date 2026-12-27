import subprocess
import sys

import pytest

from avogen.calibration.server import (
    GALAXY,
    WORK_DIR,
    CalibrationError,
    parse_records,
    run_command,
    run_probe,
)


def pid_alive(pid_file) -> bool:
    pid = pid_file.read_text()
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
    with pytest.raises(CalibrationError, match="unvollständig"):
        parse_records('AVOCAL|{"kind":')


def test_timeout_kills_process_and_shows_log(fake_server):
    with pytest.raises(CalibrationError, match="hello log"):
        run_command(fake_server, timeout_s=1)
    assert not pid_alive(fake_server.pid_file)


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
