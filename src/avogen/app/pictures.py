"""Runs that turn a description into four pictures, made by imagegen/worker.py.

The worker has its own Python environment and ends after a run, which frees the GPU memory. The
description goes into prompt.json only, never into a command line or a log of the server.
"""

import json
import logging
import os
import random
import re
import secrets
import shutil
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from avogen.app.jobs import _AI_BUSY, AI_TIMEOUT, JobError
from avogen.app.process import AiLock, Process, old_folders
from avogen.interior.options import CLASSES
from avogen.shape import setup

PICTURES_DIR = setup.REPO_DIR / ".work" / "pictures"
_IMAGEGEN = setup.REPO_DIR / "imagegen"
_PYTHON = _IMAGEGEN / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
COMMAND = (str(_PYTHON), str(_IMAGEGEN / "worker.py"))
COUNT = 4
MAX_PROMPT = 500
KEEP_RUNS = 10  # besides the newest
_RUN_ID = re.compile(r"[0-9a-f]{16}")
_SETUP = "„mise run setup-bilder“ ausführen."
_log = logging.getLogger(__name__)


@dataclass
class Run:
    id: str
    folder: Path
    prompt: str
    state: str = "running"  # running, done, failed or cancelled
    step: str = "Bildmodell starten"
    message: str | None = None
    worker: Process | None = None
    cancel: bool = False


class PictureStore:
    """The picture runs of one server. Only one of them runs at a time."""

    def __init__(
        self, folder: Path = PICTURES_DIR, command: Sequence[str] = COMMAND,
        model: Path | None = None, step_timeout: float = AI_TIMEOUT,
        lock_file: Path | None = None,
    ):
        self.folder = folder
        self.command = list(command)  # python and worker
        self.model = model or setup.MODELS_DIR / setup.PICTURE_NAME
        self.step_timeout = step_timeout
        # the same file as that of the ship jobs: one AI run at a time
        self.lock_file = lock_file or folder.parent / "ai.lock"
        self._runs: dict[str, Run] = {}
        self._lock = threading.RLock()
        self._closed = False

    def available(self) -> dict:
        reason = None
        marker = self.model / setup.MARKER
        if not Path(self.command[0]).is_file():
            reason = f"Die Umgebung für Bilder fehlt: {_SETUP}"
        else:
            try:
                complete = marker.read_text(encoding="utf-8") == setup.PICTURE_REVISION
            except (OSError, UnicodeError):
                complete = False
            if not complete:
                reason = f"Das Bildmodell (33 GB) fehlt oder ist unvollständig: {_SETUP}"
        return {"available": reason is None, "reason": reason}

    def busy(self) -> bool:
        with self._lock:
            return any(run.state == "running" for run in self._runs.values())

    def get(self, run_id: str) -> Run:
        with self._lock:
            run = self._runs.get(run_id) if _RUN_ID.fullmatch(run_id) else None
        if run is None:
            raise JobError(
                404, "Diese Bilder gibt es nicht (mehr). Bitte die Bilder erneut erzeugen.")
        return run

    def status(self, run_id: str) -> dict:
        run = self.get(run_id)
        with self._lock:
            # the worker makes a picture visible only when it is complete
            images = [n for n in range(1, COUNT + 1) if (run.folder / f"image{n}.png").is_file()]
            return {
                "state": run.state, "step": run.step, "message": run.message,
                "prompt": run.prompt, "images": images}

    def image(self, run_id: str, number: int) -> Path:
        run = self.get(run_id)
        path = run.folder / f"image{number}.png"
        if not 1 <= number <= COUNT or not path.is_file():
            raise JobError(404, "Dieses Bild gibt es nicht.")
        return path

    def create(self, prompt: str, ship_busy: Callable[[], bool] = lambda: False,
               ship_class: str = "warship") -> str:
        """Check the description and start a run."""
        if ship_class not in CLASSES:
            raise JobError(422, "Diese Schiffsklasse gibt es nicht.")
        # line breaks become blanks; a lone surrogate cannot be written
        prompt = " ".join(prompt.splitlines()).encode("utf-8", "replace").decode().strip()
        if not prompt:
            raise JobError(422, "Bitte das Schiff beschreiben.")
        if len(prompt) > MAX_PROMPT:
            raise JobError(422, f"Die Beschreibung ist länger als {MAX_PROMPT} Zeichen.")
        with self._lock:
            if self._closed:
                raise JobError(503, "Der Server wird beendet.")
            found = self.available()
            if not found["available"]:
                raise JobError(503, found["reason"])
            if self.busy():
                raise JobError(409, "Es entstehen schon Bilder. Bitte warten oder abbrechen.")
            if ship_busy():
                raise JobError(409, "Es wird gerade ein Schiff erzeugt. Bitte warten oder abbrechen.")
            run = self._start(prompt, ship_class)
        threading.Thread(target=self._watch, args=(run,), daemon=True).start()
        return run.id

    def _start(self, prompt: str, ship_class: str) -> Run:
        failed = JobError(500, "Die Bilder konnten nicht gestartet werden.")
        ai_lock = AiLock(self.lock_file)
        try:
            if not ai_lock.acquire():
                raise JobError(409, _AI_BUSY)
        except OSError as error:
            _log.exception("Sperrdatei %s", self.lock_file)
            raise failed from error
        run_id = secrets.token_hex(8)
        run = Run(run_id, self.folder / run_id, prompt)
        try:
            run.folder.mkdir(parents=True)
            # the worker knows the size that fits the GPU memory
            order = {
                "prompt": prompt, "class": ship_class,
                "seeds": random.SystemRandom().sample(range(2**31), COUNT)}
            (run.folder / "prompt.json").write_text(
                json.dumps(order, ensure_ascii=False), encoding="utf-8")
            self._prune(run_id)
            run.worker = Process(
                [*self.command, str(run.folder), str(self.model)], run.folder / "worker.log",
                ai_lock)
        except Exception as error:
            ai_lock.release()
            shutil.rmtree(run.folder, ignore_errors=True)
            if isinstance(error, OSError):
                _log.exception("Bilderlauf %s konnte nicht starten", run_id)
                raise failed from error
            raise
        self._runs[run_id] = run
        return run

    def cancel(self, run_id: str) -> None:
        """Stop a running run; returns when its processes are gone."""
        run = self.get(run_id)
        with self._lock:
            if run.state != "running":
                return
            run.cancel = True
        # the run stays "running" until then, so that no second AI run can start
        run.worker.kill()
        run.worker.wait()
        with self._lock:
            run.state, run.step = "cancelled", "Abgebrochen"

    def close(self) -> None:
        with self._lock:
            self._closed = True
            running = [run.id for run in self._runs.values() if run.state == "running"]
        for run_id in running:
            self.cancel(run_id)

    def _watch(self, run: Run) -> None:
        """Follow the worker of a run."""
        try:
            error, done = None, False
            timed_out = threading.Event()

            def limit() -> threading.Timer:
                timer = threading.Timer(
                    self.step_timeout, lambda: (timed_out.set(), run.worker.kill()))
                timer.daemon = True
                timer.start()
                return timer

            timer = limit()
            for line in run.worker.lines():
                try:
                    event = json.loads(line)
                    step, error = event.get("step"), event.get("error", error)
                    done = done or event.get("done") is True
                except (ValueError, AttributeError):
                    continue
                if step:
                    timer.cancel()
                    timer = limit()
                    with self._lock:
                        run.step = step
            code = run.worker.wait()
            timer.cancel()
            if timed_out.is_set() and (code or not done):
                self._finish(run, "failed", (
                    "Das Erzeugen der Bilder hat zu lange gedauert (mehr als "
                    f"{self.step_timeout / 60:.0f} Minuten für einen Schritt) und wurde "
                    "abgebrochen. Andere Programme schließen, die die Grafikkarte nutzen."))
            elif error or code or not done:
                if not run.cancel:
                    _log.error("Bilderlauf fehlgeschlagen, siehe %s", run.folder / "worker.log")
                self._finish(run, "failed", error or (
                    "Das Erzeugen der Bilder ist unerwartet abgebrochen. Einzelheiten stehen "
                    "im Protokoll des Auftrags (worker.log)."))
            else:
                self._finish(run, "done")
        except Exception:  # the run must never stay "running"
            _log.exception("Bilderlauf %s", run.id)
            run.worker.kill()
            run.worker.wait()
            self._finish(run, "failed", "Unerwarteter Fehler beim Erzeugen der Bilder.")

    def _finish(self, run: Run, state: str, message: str | None = None) -> None:
        with self._lock:
            if not run.cancel:
                run.state, run.message = state, message
                if state == "done":
                    run.step = "Fertig"

    def _prune(self, current: str) -> None:
        for folder in old_folders(self.folder, current, KEEP_RUNS):
            shutil.rmtree(folder, ignore_errors=True)
            self._runs.pop(folder.name, None)
