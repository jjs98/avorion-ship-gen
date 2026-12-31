"""Set up, run and read an isolated AvorionServer for calibration."""

import contextlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from avogen.game import WORK_DIR, find_game, server_of

MOD_DIR = Path(__file__).resolve().parent / "mod"
GALAXY = "calibration"
PORT = 27100
MARKER = "AVOCAL|"

# Keep the server from writing backups to %APPDATA% or sending reports.
SERVER_INI = """[System]
backups=false
backupsPath={backups}
sendCrashReports=false
hangDetection=false
statsLogging=false
"""


class CalibrationError(RuntimeError):
    """The calibration server run failed."""


LOOSE = "Error while reassigning parents"


def parse_records(log: str) -> list[dict]:
    """Return the JSON records of all log lines containing the marker."""
    records = []
    for line in log.splitlines():
        _, found, payload = line.partition(MARKER)
        if not found:
            # the game only prints that blocks of a plan hang loose, it raises nothing
            if LOOSE in line:
                records.append({"kind": "log", "message": line})
            continue
        try:
            records.append(json.loads(payload))
        except json.JSONDecodeError as error:
            raise CalibrationError(f"Datensatz im Protokoll ist unvollständig: {line}") from error
    return records


def run_command(cmd, timeout_s: float, cwd: Path | None = None) -> str:
    """Run cmd until it exits or reports "done" and return its output."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        log_path = Path(folder) / "output.log"
        with open(log_path, "wb") as output:
            process = subprocess.Popen(
                cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT
            )
            try:
                deadline = time.monotonic() + timeout_s
                while process.poll() is None:
                    if _is_done(_read(log_path)):
                        _wait(process, 10)  # let the server shut down by itself
                        break
                    if time.monotonic() > deadline:
                        _kill(process)
                        raise CalibrationError(
                            f"Zeitlimit von {timeout_s:g} s überschritten.\n{_tail(_read(log_path))}"
                        )
                    time.sleep(0.2)
            finally:
                _kill(process)
        return _read(log_path)


def game_dir() -> Path:
    game = find_game()
    if game is None:
        raise CalibrationError(
            "Avorion mit AvorionServer nicht gefunden. Den Spielordner in der Umgebungsvariable "
            "AVORION_DIR angeben.")
    return game


@contextlib.contextmanager
def _alone(patience_s: float = 300):
    """Wait until no other run uses the server: it has one galaxy and one port."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with open(WORK_DIR / "lock", "a+b") as file:
        deadline = time.monotonic() + patience_s
        while True:
            try:
                file.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise CalibrationError("Ein anderer Test belegt den Server.") from None
                time.sleep(0.5)
        yield  # closing the file unlocks it


def run_probe(input_lua: str, timeout_s: float = 60) -> list[dict]:
    """Start a fresh calibration galaxy with the avocal mod and return its records."""
    with _alone():
        return _run_probe(input_lua, timeout_s)


def _run_probe(input_lua: str, timeout_s: float) -> list[dict]:
    game = game_dir()
    executable = server_of(game)

    mod_dir = WORK_DIR / "avocal-mod"
    galaxy_dir = WORK_DIR / GALAXY
    for folder in (mod_dir, galaxy_dir):
        if folder.exists():
            try:
                shutil.rmtree(folder)
            except OSError as error:
                raise CalibrationError(
                    f"{folder} ist belegt. Läuft noch ein AvorionServer von einem abgebrochenen "
                    "Test? Dann diesen beenden, keinen anderen.") from error
    shutil.copytree(MOD_DIR, mod_dir)
    library = mod_dir / "data" / "scripts" / "lib"
    library.mkdir(parents=True)
    (library / "avocal_input.lua").write_text(input_lua, encoding="utf-8")

    # Written before the start: by default the server saves backups to %APPDATA%.
    galaxy_dir.mkdir(parents=True)
    (galaxy_dir / "modconfig.lua").write_text(
        "forceEnabling = true\n"
        f'mods = {{{{path = "{mod_dir.as_posix()}"}}}}\n',
        encoding="utf-8",
    )
    (galaxy_dir / "server.ini").write_text(
        SERVER_INI.format(backups=WORK_DIR / "backups"), encoding="utf-8"
    )

    command = [
        str(executable),
        "--galaxy-name", GALAXY,
        "--datapath", str(WORK_DIR),
        "--port", str(PORT),
        # ports of its own: a running game takes the usual ones
        "--query-port", str(PORT + 1),
        "--steam-query-port", str(PORT + 2),
        "--steam-master-port", str(PORT + 3),
        "--multiplayer", "0",
        "--public", "0",
        "--use-steam-networking", "0",
        "--send-crash-reports", "0",
    ]
    log = run_command(command, timeout_s, cwd=game)
    records = parse_records(log)
    if not records or records[-1].get("kind") != "done":
        raise CalibrationError(f"Server endete ohne Ergebnis.\n{_tail(log)}")
    return records


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _is_done(log: str) -> bool:
    complete_lines = log[: log.rfind("\n") + 1].splitlines()
    return any(MARKER + '{"kind":"done"' in line for line in complete_lines)


def _tail(log: str) -> str:
    return "Letzte Protokollzeilen:\n" + "\n".join(log.splitlines()[-30:])


def _wait(process: subprocess.Popen, timeout_s: float) -> None:
    try:
        process.wait(timeout_s)
    except subprocess.TimeoutExpired:
        pass


def _kill(process: subprocess.Popen) -> None:
    """Kill the process we started and its children, if it still runs."""
    if process.poll() is None:
        command = ["taskkill", "/T", "/F", "/PID", str(process.pid)]
        if os.name != "nt" or subprocess.run(command, capture_output=True).returncode != 0:
            process.kill()
        process.wait(10)
