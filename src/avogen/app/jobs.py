"""Jobs that turn images of a ship into a ship file, and the CLI "mise run ship": <images>."""

import contextlib
import io
import json
import logging
import os
import re
import secrets
import shutil
import sys
import threading
import time
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Decimal
from pathlib import Path
from typing import Literal

import numpy as np
import trimesh
from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from avogen.app.export import ExportError, save_ship
from avogen.app.interior import (
    TARGET_LABELS, WORDS, InteriorSettings, TargetSettings, german,
)
from avogen.app.process import AiLock as _AiLock
from avogen.app.process import Process as _Process
from avogen.app.process import old_folders
from avogen.app.progress import Timing
from avogen.blockshapes import SHAPES_FILE
from avogen.build import heights, mounts, orient, turrets, views, visual_hull
from avogen.build import colors as coloring
from avogen.build.hull import BuildError, BuildResult, HullOptions, build_ship
from avogen.interior.layout import build_interior
from avogen.interior.options import CLASSES, EXTRAS, MATERIALS, OPTIONAL
from avogen.interior.targets import AGILITY_WORDS, RESOURCES, build_with_targets
from avogen.interior.values import Values
from avogen.shape import guns
from avogen.shape.cutout import COMBINED, MAX_IMAGES, numbered
from avogen.shape.setup import REPO_DIR
from avogen.shipfile import Block, Ship

JOBS_DIR = REPO_DIR / ".work" / "jobs"
SHIPS_DIR = REPO_DIR / ".work" / "ships"
KEEP_JOBS = 20
MAX_UPLOAD = 20 * 1024 * 1024
MAX_TOTAL = 60 * 1024 * 1024  # of all images of a job
# blocks of hull and colour fields if an interior has to fit in as well
HULL_WITH_INTERIOR = 2600
MAX_PIXELS = 40_000_000
AI_TIMEOUT = 600  # seconds for one step; it normally takes less than one minute
IMAGE_FORMATS = ("PNG", "JPEG", "WEBP", "BMP")
_JOB_ID = re.compile(r"[0-9a-f]{16}")
_WORKER = (sys.executable, "-m", "avogen.build.worker")
_BUILDING = "Blöcke und Farben bauen"
_COMPARING = "Formen vergleichen"
_LEVEL_FILE = "level.glb"
_AI_BUSY = (
    "Die KI ist gerade belegt: Die App oder „mise run ship“ erzeugt schon ein Schiff oder "
    "Bilder. Bitte warten."
)
TOO_LARGE_TOGETHER = f"Die Bilder sind zusammen größer als {MAX_TOTAL // 1024 // 1024} MB."
_BENT_NOTE = "Die 3D-Form war zur Seite verbogen und wurde gerade gerichtet."
_STANDING_NOTE = "Falls das Schiff steht statt zu liegen: Lage auf „Hingelegt“ stellen."
_NO_COMBINED = (
    "Die Form „Alle Ansichten“ gibt es für diese Bilder nicht. Dafür müssen sie dasselbe Schiff "
    "gerade von der Seite, von oben oder unten und von vorn oder hinten zeigen und erkennbar "
    "zusammenpassen. Bitte die Form eines einzelnen Bildes wählen.")
_COMBINE_FAILED = (
    "Die Form „Alle Ansichten“ konnte nicht berechnet werden, bitte erneut versuchen.")
_GIANT = (
    "Das Cockpit auf den Bildern ist sehr klein, das Schiff also als Riesenschiff gedacht: Die "
    "Geschütze bleiben im Verhältnis klein.")
_HULL_LIMITED = (
    f"Damit das Innenleben hineinpasst, hat die Hülle höchstens {HULL_WITH_INTERIOR} Blöcke. "
    "Farbfelder oder Details sind deshalb weggefallen.")
_HULL_NOT_LIMITED = (
    "Die Hülle ließ sich nicht klein genug bauen. Dem Innenleben kann deshalb Platz fehlen.")
_log = logging.getLogger(__name__)


class JobError(RuntimeError):
    """A request that cannot be served; status is the HTTP status that fits."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


_SIDES = {"front": "Vorn", "back": "Hinten", "left": "Links", "right": "Rechts",
          "top": "Oben", "bottom": "Unten"}
Side = Literal["auto", "front", "back", "left", "right", "top", "bottom"]


class BuildOptions(BaseModel):
    """What can be changed without running the AI again."""

    model_config = ConfigDict(extra="forbid")

    detail: int = Field(1200, ge=300, le=2000)
    symmetry: Literal["auto", "on", "off"] = "auto"
    # length along the long axis in the units of the game
    length: float = Field(30.0, ge=5, le=2000, allow_inf_nan=False)
    flip_front: bool = False
    flip_up: bool = False
    glow: bool = True
    turn: bool = False  # swap length and width of the 3D shape
    # "auto": straightened along the mirror plane, bow to the front; "off": as the AI made it
    align: Literal["auto", "off"] = "auto"
    style: Literal["plates", "cells"] = "plates"
    layers: Literal["auto", "vertical", "sideways", "lengthwise"] = "auto"
    # number of the image whose 3D shape is built, COMBINED: the one made from all images,
    # 0: the one that fits all images best
    shape: int = Field(0, ge=0, le=COMBINED)
    # "auto": a standing shape of a lying ship is laid down (not with align "off"); "flat":
    # laid down in any case; "upright": as the AI made it
    lay: Literal["auto", "flat", "upright"] = "auto"
    # colour fields on the plates: none, some or many
    paint: Literal["off", "normal", "fine"] = "normal"
    # None, as older pages send it: only the hull
    interior: InteriorSettings | None = None
    # only with an interior; they may change the length
    targets: TargetSettings | None = None
    # which side each image shows, in their order; "auto" and missing ones: found out
    sides: list[Side] = Field(default_factory=list, max_length=MAX_IMAGES)


@dataclass
class ShipResult(BuildResult):
    """BuildResult with what the interior adds."""

    values: Values | None = None  # None without an interior
    placed: dict | None = None  # volume per component
    interior_notes: list = field(default_factory=list)  # also part of notes
    interior: dict | None = None  # the settings of the request, also if switched off
    checks: list = field(default_factory=list)  # one per target
    length: dict | None = None  # with targets: {"chosen", "built"}


@dataclass
class Job:
    id: str
    folder: Path
    state: str = "running"  # running, done, failed or cancelled
    step: str = "Bild prüfen"
    message: str | None = None
    worker: "_Process | None" = None
    timing: Timing = field(default_factory=Timing)
    cancel: bool = False
    ai_done: bool = False
    requests: int = 0  # number of the newest build request
    result: BuildResult | None = None
    dropped: bool = False  # deleted by the user: nothing is cached for it any more
    lay: str = "auto"  # of the first build
    paint: str = "normal"
    interior: InteriorSettings | None = None
    targets: TargetSettings | None = None
    options: "BuildOptions | None" = None  # of the first build, instead of the four above
    told: dict[int, str] = field(default_factory=dict)  # the sides the user named
    known: dict[int, str] = field(default_factory=dict)  # and those found out from them
    # of several images: compared once, and every camera of a pose searched once, by
    # (shape, laid flat, turned over)
    choice: "views.Choice | None" = None
    combine_failed: bool = False  # with an error: the next request for that shape tries again
    cameras: dict[tuple, dict] = field(default_factory=dict)
    leveled: set[int] = field(default_factory=set)  # shapes with corrected heights
    # and the colours of all images on such a pose, which any further turn keeps
    analyses: dict[tuple, object] = field(default_factory=dict)


@dataclass(frozen=True)
class _Cache:
    """What a further build of the newest job does not have to do again."""

    job: str
    shape: tuple  # (turn, align, lay, number, told sides) of the mesh
    mesh: trimesh.Trimesh  # turned and aligned
    mirror: float | None  # x of its mirror plane
    notes: list[str]  # of the shapes and the alignment
    image: Image.Image  # the first one
    analysis: "coloring.ImageColors | None"  # of several images, else that of the result
    options: tuple  # (detail, symmetry, glow, style, layers, paint) of the hulls
    # (hull, note about its limit or None) by block limit (None or HULL_WITH_INTERIOR),
    # unflipped, at the default length
    hulls: dict
    interior: tuple | None = None  # (everything it depends on, ShipResult) of the last one


def read_image(data: bytes) -> Image.Image:
    """Decode an upload, turned as its EXIF data says, as RGB or RGBA."""
    if len(data) > MAX_UPLOAD:
        raise JobError(413, f"Das Bild ist größer als {MAX_UPLOAD // 1024 // 1024} MB.")
    try:
        with warnings.catch_warnings():
            # the pixel count is checked here, before anything is decoded
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=IMAGE_FORMATS) as source:
                if source.width * source.height > MAX_PIXELS:
                    raise JobError(
                        422, f"Das Bild hat mehr als {MAX_PIXELS // 1_000_000} Megapixel.")
                picture = ImageOps.exif_transpose(source)
                alpha = "A" in picture.getbands() or "transparency" in picture.info
                return picture.convert("RGBA" if alpha else "RGB")
    except JobError:
        raise
    except Image.DecompressionBombError as error:
        raise JobError(422, "Das Bild hat zu viele Pixel.") from error
    except Exception as error:  # Pillow raises many kinds of errors for broken files
        raise JobError(
            422, "Die Datei ist kein lesbares Bild (PNG, JPG, WEBP oder BMP).") from error


def check_count(count: int) -> None:
    if not 1 <= count <= MAX_IMAGES:
        raise JobError(422, f"Bitte 1 bis {MAX_IMAGES} Bilder hochladen.")


def _note_finds(rgba: Image.Image, folder: Path, number: int) -> None:
    """The guns and cockpits found in this image, for colors.py."""
    with contextlib.suppress(OSError), Image.open(folder / numbered("input.png", number)) as given:
        if given.info.get(coloring.STERN):
            rgba.info[coloring.STERN] = given.info[coloring.STERN]
    for name, file in (("guns", guns.FILE), ("cockpits", guns.COCKPITS)):
        rgba.info[name] = guns.load(folder, file).get(number, [])


def _images(folder: Path) -> dict[int, tuple]:
    """(cutout as RGBA, mask of the ship) by image number, for those that show a ship."""
    found = {}
    for n in range(1, MAX_IMAGES + 1):
        path = folder / numbered("cutout.png", n)
        if path.is_file():
            with Image.open(path) as picture:
                rgba = picture.convert("RGBA")
            _note_finds(rgba, folder, n)
            mask = coloring.ship_mask(rgba)
            if mask is not None:
                found[n] = rgba, mask
    return found


def _looks_giant(folder: Path) -> bool:
    """Whether the cockpit in the pictures of a job is tiny for the ship."""
    cockpits, lengths = guns.load(folder, guns.COCKPITS), {}
    for n in cockpits:
        with contextlib.suppress(OSError), Image.open(
                folder / numbered("cutout.png", n)) as picture:
            box = picture.convert("RGBA").getchannel("A").point(lambda v: 255 * (v > 127)).getbbox()
            if box:
                lengths[n] = max(box[2] - box[0], box[3] - box[1])
    return guns.is_giant(cockpits, lengths)


def _pose(job: "Job", number: int, laid: bool | str, turned_over: bool) -> np.ndarray:
    if laid == views.TOLD:
        return job.choice.poses[number]
    matrix = views.LAY_FLAT if laid else np.eye(4)
    return views.TURNED_OVER @ matrix if turned_over else matrix


def _side_notes(job: "Job") -> list[str]:
    """What was found out about the sides of the images, or what the user still has to name."""
    added = [f"Bild {n}: {_SIDES[side]}" for n, side in job.known.items() if n not in job.told]
    if added:
        notes = [f"Aus den Maßen ergänzt: {', '.join(added)}. Falls das nicht stimmt, die Seite "
                 "unter dem Bild wählen."]
        if not {"front", "back"} & set(job.told.values()):
            notes.append("Vorn und Hinten sind dabei geraten: Sitzt das Triebwerk am falschen "
                         "Ende, die Seite „Vorn“ unter dem richtigen Bild wählen.")
        return notes
    missing = [" oder ".join(_SIDES[side] for side in pair)
               for pair in (("front", "back"), ("left", "right"), ("top", "bottom"))
               if not set(pair) & set(job.known.values())]
    if not missing:
        return []
    return [f"Für die Form „Alle Ansichten“ fehlt noch die Angabe, welches Bild "
            f"{' und welches '.join(missing)} zeigt."]


def _mesh_file(job: "Job", number: int) -> Path:
    """The shape of an image, with its heights put right if they were wrong."""
    return job.folder / numbered(_LEVEL_FILE if number in job.leveled else "mesh.glb", number)


def _analysis_task(job: Job, key: tuple, pictures: list) -> tuple:
    """The arguments of views.analyse for a (shape, laid flat, turned over)."""
    number, laid, turned_over = key
    return (
        _mesh_file(job, number), _pose(job, number, laid, turned_over), pictures,
        [job.cameras[key][n] for n, _ in pictures],
        None if turned_over else job.choice.sides.get((number, laid)))


def _search_tasks(job: Job, key: tuple, masks: dict) -> list[tuple]:
    """The camera searches for a (shape, laid flat, turned over) with all images."""
    number, laid, turned_over = key
    path = _mesh_file(job, number)
    matrix = _pose(job, number, laid, turned_over)
    if turned_over:
        return [(path, matrix, mask) for mask in masks.values()]
    starts = job.choice.starts.get((number, laid), {})
    return [
        (path, matrix, mask, *((starts[n],) if n in starts else ()))
        for n, mask in masks.items()]


def stretch(ship: Ship, length: float) -> Ship:
    """Scale the ship evenly to this length along the long axis.

    The mesh has that length already, but thin parts such as antennas get no blocks.
    """
    factor = length / (
        max(b.upper[2] for b in ship.blocks) - min(b.lower[2] for b in ship.blocks))
    return replace(ship, blocks=[
        replace(b, lower=tuple(v * factor for v in b.lower),
                upper=tuple(v * factor for v in b.upper))
        for b in ship.blocks])


def flip(ship: Ship, front: bool, up: bool) -> Ship:
    """Turn the ship by 180 degrees about the up axis (front) and the long axis (up)."""
    sign = [1, 1, 1]
    if front:
        sign = [-sign[0], sign[1], -sign[2]]
    if up:
        sign = [-sign[0], -sign[1], sign[2]]
    if sign == [1, 1, 1]:
        return ship
    # look and up are codes of directions: find the code of every turned direction
    axes = [tuple(axis) for axis in json.loads(SHAPES_FILE.read_text(encoding="utf-8"))["axes"]]
    turned = [axes.index(tuple(s * v for s, v in zip(sign, axis))) for axis in axes]

    def turn(block: Block) -> Block:
        ends = [(l, u) if s > 0 else (-u, -l)
                for s, l, u in zip(sign, block.lower, block.upper)]
        return replace(
            block, lower=tuple(e[0] for e in ends), upper=tuple(e[1] for e in ends),
            look=turned[block.look], up=turned[block.up])

    return replace(ship, blocks=[turn(block) for block in ship.blocks])


def _equip(ship: Ship, kind: str) -> Ship:
    return ship if kind == "none" else turrets.equip(ship, kind)


def _length(ship: Ship) -> float:
    return max(b.upper[2] for b in ship.blocks) - min(b.lower[2] for b in ship.blocks)


class JobStore:
    """The jobs of one server. Only one of them runs at a time."""

    def __init__(
        self, folder: Path = JOBS_DIR, command: Sequence[str] = _WORKER, resolution: int = 512,
        ai_timeout: float = AI_TIMEOUT, lock_file: Path | None = None,
    ):
        self.folder = folder
        self.ai_timeout = ai_timeout
        # shared by all processes that use the GPU: the server and "mise run ship"
        self.lock_file = lock_file or folder.parent / "ai.lock"
        self.command = list(command)
        self.resolution = resolution
        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()
        self._build_lock = threading.Lock()  # one ship is built at a time
        self._newest: str | None = None  # id of the job that started last
        self._cache: _Cache | None = None
        self._closed = False

    def busy(self) -> bool:
        with self._lock:
            return any(job.state == "running" for job in self._jobs.values())

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id) if _JOB_ID.fullmatch(job_id) else None
        if job is None:
            raise JobError(
                404, "Diesen Auftrag gibt es nicht (mehr). Bitte das Bild erneut erzeugen.")
        return job

    def status(self, job_id: str) -> dict:
        job = self.get(job_id)
        with self._lock:
            status = {"state": job.state, "step": job.step, "message": job.message}
            left = job.timing.remaining() if job.state == "running" else None
            return status if left is None else {**status, "remaining": left}

    def result(self, job_id: str) -> BuildResult:
        job = self.get(job_id)
        with self._lock:
            if job.result is None:
                raise JobError(409, "Für diesen Auftrag gibt es noch kein Schiff.")
            return job.result

    def create(
        self, data: bytes | Sequence[bytes], lay: str = "auto", paint: str = "normal",
        interior: InteriorSettings | None = None, targets: TargetSettings | None = None,
        options: BuildOptions | None = None,
    ) -> str:
        """Check the image, or the images of one ship, and start a job. options: everything for
        the first ship, instead of the values before it."""
        uploads = [data] if isinstance(data, (bytes, bytearray)) else list(data)
        check_count(len(uploads))
        if len(uploads) > 1 and sum(map(len, uploads)) > MAX_TOTAL:
            # an image that is too large by itself is named
            for n, upload in enumerate(uploads, 1):
                if len(upload) > MAX_UPLOAD:
                    raise JobError(
                        413, f"Bild {n}: Das Bild ist größer als {MAX_UPLOAD // 1024 // 1024} MB.")
            raise JobError(413, TOO_LARGE_TOGETHER)
        with self._lock:
            if self._closed:
                raise JobError(503, "Der Server wird beendet.")
            if self.busy():
                raise JobError(409, "Es läuft schon ein Auftrag. Bitte warten oder abbrechen.")
            ai_lock = _AiLock(self.lock_file)
            try:
                if not ai_lock.acquire():
                    raise JobError(409, _AI_BUSY)
            except OSError as error:
                _log.exception("Sperrdatei %s", self.lock_file)
                raise JobError(500, "Der Auftrag konnte nicht starten.") from error
            job_id = secrets.token_hex(8)
            job = self._jobs[job_id] = Job(
                job_id, self.folder / job_id, lay=lay, paint=paint, interior=interior,
                targets=targets, options=options)
        try:
            pictures = []
            for n, upload in enumerate(uploads, 1):
                try:
                    pictures.append(read_image(upload))
                except JobError as error:
                    if len(uploads) == 1:
                        raise
                    raise JobError(error.status, f"Bild {n}: {error}") from error
            job.folder.mkdir(parents=True)
            for n, picture in enumerate(pictures, 1):
                info = PngInfo()
                if picture.info.get(coloring.STERN) == "stern":  # from our own picture model
                    info.add_text(coloring.STERN, "stern")
                picture.save(job.folder / numbered("input.png", n), pnginfo=info)
            self._prune(job_id)
            with self._lock:
                if self._closed:
                    raise JobError(503, "Der Server wird beendet.")
                job.step = "KI starten"
                job.worker = _Process(
                    [*self.command, str(job.folder)], job.folder / "worker.log", ai_lock)
        except Exception as error:
            ai_lock.release()
            with self._lock:
                del self._jobs[job_id]
            shutil.rmtree(job.folder, ignore_errors=True)
            if isinstance(error, OSError):
                _log.exception("Auftrag %s konnte nicht starten", job_id)
                raise JobError(500, "Der Auftrag konnte nicht starten.") from error
            raise
        with self._lock:
            self._newest, self._cache = job_id, None
        threading.Thread(target=self._watch, args=(job,), daemon=True).start()
        return job_id

    def cancel(self, job_id: str) -> None:
        """Stop a running job; returns when its processes are gone."""
        job = self.get(job_id)
        with self._lock:
            job.dropped = True
            if self._cache and self._cache.job == job_id:
                self._cache = None
            if job.state != "running":
                return
            job.cancel = True
            worker = job.worker
        # the job stays "running" until then, so that no second AI run can start
        if worker is not None:
            worker.kill()
            worker.wait()
        with self._lock:
            job.state, job.step = "cancelled", "Abgebrochen"

    def close(self) -> None:
        with self._lock:
            self._closed, self._cache = True, None
            running = [job.id for job in self._jobs.values() if job.state == "running"]
        for job_id in running:
            self.cancel(job_id)

    def build(self, job_id: str, options: BuildOptions) -> BuildResult:
        """Build blocks and colours again; a newer request supersedes this one."""
        job = self.get(job_id)
        with self._lock:
            if not job.ai_done or job.state not in ("done", "failed"):
                raise JobError(409, "Die 3D-Form dieses Auftrags ist nicht (oder noch nicht) fertig.")
            job.requests += 1
            ticket = job.requests

        def check_newest():
            if ticket != job.requests:
                raise JobError(409, "Eine neuere Anfrage hat diese ersetzt.")

        with self._build_lock:
            check_newest()
            try:
                result = self._build(job, options, check_newest)
            except BuildError as error:
                check_newest()
                raise JobError(422, str(error)) from error
            except JobError:
                raise  # superseded between hull and interior
            except Exception as error:
                _log.exception("Blockbau von Auftrag %s", job.id)
                raise JobError(500, "Das Schiff konnte nicht gebaut werden.") from error
            with self._lock:
                check_newest()
                job.result = result
                job.state, job.step, job.message = "done", "Fertig", None
        return result

    def export(self, job_id: str, folder: Path, name: str) -> str:
        return save_ship(self.result(job_id).ship, folder, name)

    def _build(self, job: Job, options: BuildOptions, check=lambda: None) -> ShipResult:
        """One ship of a job; only called with the build lock held.

        The hull is always built at the default length and then scaled and flipped, so that
        the cached one gives the same answer as a full build. The interior goes into the
        finished hull; check raises if the result is not wanted any more.
        """
        with self._lock:
            cache = self._cache
        if options.shape == COMBINED and job.combine_failed:
            job.choice = None
        told = {n: side for n, side in enumerate(options.sides, 1) if side != "auto"}
        if told != job.told:
            job.told, job.choice, job.cameras, job.analyses = told, None, {}, {}
            job.leveled = set()
            cache = None
        choice = self._choose(job)  # it may add the shape made from all images
        shapes = tuple(
            n for n in range(1, COMBINED + 1)
            if (job.folder / numbered("mesh.glb", n)).is_file()) or (1,)
        best = choice.shape if choice else shapes[0]
        chosen = options.shape or best
        images = sum(
            (job.folder / numbered("input.png", n)).is_file() for n in range(1, MAX_IMAGES + 1))
        if chosen == COMBINED and chosen not in shapes:
            raise BuildError(_COMBINE_FAILED if job.combine_failed else _NO_COMBINED)
        if chosen not in shapes:
            raise BuildError(f"Für Bild {chosen} gibt es keine 3D-Form.")
        shape = (options.turn, options.align, options.lay, chosen, tuple(sorted(told.items())))
        if cache is None or (cache.job, cache.shape) != (job.id, shape):
            cache = None
            mesh, mirror, notes, image, analysis = self._shape(job, options, chosen, choice)
        else:
            mesh, mirror, notes, image = cache.mesh, cache.mirror, cache.notes, cache.image
            analysis = cache.analysis
        # the plate axis means nothing to the cells
        layers = options.layers if options.style == "plates" else "auto"
        paint = options.paint if options.style == "plates" else "normal"
        key = (options.detail, options.symmetry, options.glow, options.style, layers, paint)
        hulls = dict(cache.hulls) if cache and cache.options == key else {}
        interior = options.interior if options.interior and options.interior.enabled else None
        targets = options.targets.targets() if interior and options.targets else None
        if targets and not targets.set():
            targets = None
        limit = HULL_WITH_INTERIOR if interior else None
        result, limit_note = hulls.get(limit, (None, None))
        if result is None:
            earlier = analysis or (next(iter(cache.hulls.values()))[0].analysis if cache else None)
            hull = HullOptions(
                detail=options.detail, symmetry=options.symmetry, glow=options.glow,
                style=options.style, layers=layers, mirror=mirror,
                resolution=self.resolution, paint=paint, max_blocks=limit)
            try:
                result = build_ship(mesh, image, hull, earlier)
            except BuildError:
                if limit is None:
                    raise
                # a shape that needs more: the interior then says what does not fit
                result = build_ship(mesh, image, replace(hull, max_blocks=None), earlier)
                limit_note = _HULL_NOT_LIMITED
            else:
                if limit and getattr(result, "limited", False):
                    limit_note = _HULL_LIMITED
            result = replace(result, notes=result.notes + notes, shape=chosen, shapes=shapes,
                best=best, images=max(images, 1))
            hulls[limit] = result, limit_note
        finished = None
        inner_key = (
            key, options.length, options.flip_front, options.flip_up,
            interior and interior.model_dump_json(), targets)
        if interior and cache and cache.options == key and cache.interior:
            finished = cache.interior if cache.interior[0] == inner_key else None
        with self._lock:
            if job.id == self._newest and not job.dropped:
                self._cache = _Cache(
                    job.id, shape, mesh, mirror, notes, image, analysis, key, hulls,
                    finished or (cache.interior if cache and cache.options == key else None))
        if finished:
            return finished[1]
        ship = flip(stretch(result.ship, options.length), options.flip_front, options.flip_up)
        hull_values = {f.name: getattr(result, f.name) for f in fields(BuildResult)}
        settings = options.interior and options.interior.model_dump()
        kind = (options.interior or InteriorSettings()).turret_kind()

        giant = options.interior.giant if options.interior else None
        if giant is None and (giant := _looks_giant(job.folder)):
            result = replace(result, notes=[*result.notes, _GIANT])

        def fitted(ship: Ship) -> Ship:
            return mounts.fit(ship, extra=bool(interior and interior.mounts), giant=giant)

        if not interior:
            return ShipResult(**hull_values | {"ship": _equip(fitted(ship), kind)}, interior=settings)
        check()
        checks, length = [], None
        if targets:
            # the ship comes back in the size that meets them: not to be stretched again
            found = build_with_targets(ship, interior.options(), targets, check=check, fitted=fitted)
            inside = found.result
            checks = [asdict(c) for c in found.checks]
            length = {"chosen": options.length, "built": _length(inside.ship)}
            added = ([limit_note] if limit_note else []) + inside.notes + found.notes
        else:
            inside = build_interior(fitted(ship), interior.options())
            added = ([limit_note] if limit_note else []) + inside.notes
        answer = ShipResult(
            **hull_values | {"ship": _equip(inside.ship, kind), "notes": result.notes + added},
            values=inside.values if inside.placed else None,
            placed=inside.placed or None, interior_notes=added, interior=settings,
            checks=checks, length=length)
        with self._lock:
            if self._cache and self._cache.job == job.id:
                self._cache = replace(self._cache, interior=(inner_key, answer))
        return answer

    def _choose(self, job: Job) -> "views.Choice | None":
        """The comparison of the shapes of a job with several images, made once; else None.

        It does not depend on the settings, which only change the pose of a shape.
        """
        if job.choice is None:
            count = sum(
                (job.folder / numbered("input.png", n)).is_file()
                for n in range(1, MAX_IMAGES + 1))
            masks = {n: image[1] for n, image in _images(job.folder).items()} if count > 1 else {}
            meshes = {
                n: job.folder / numbered("mesh.glb", n) for n in range(1, MAX_IMAGES + 1)
                if (job.folder / numbered("mesh.glb", n)).is_file()}
            if not masks or not meshes:
                return None
            with self._lock:
                step, job.step = job.step, _COMPARING
            try:
                job.known = visual_hull.completed(masks, job.told)
                combined = self._combine(job, meshes, masks)
                if not combined and job.known != job.told:
                    job.known = job.told
                    combined = self._combine(job, meshes, masks)
                meshes |= combined
                job.choice = views.choose_told(
                    meshes, masks, job.known, lambda: job.cancel,
                    COMBINED in meshes and visual_hull.all_told(job.known.values()),
                ) or views.choose(meshes, masks, lambda: job.cancel)
                job.cameras = {(*key, False): found for key, found in job.choice.cameras.items()}
                self._level(job, masks)
            except views.Stopped as error:
                raise BuildError("Abgebrochen.") from error
            finally:
                with self._lock:
                    if job.step == _COMPARING:  # not cancelled meanwhile
                        job.step = step
            if job.cancel:
                raise BuildError("Abgebrochen.")
        return job.choice

    def _level(self, job: Job, masks: dict) -> None:
        """Put the heights of the best shape right by one that was made from an oblique image,
        if its own image looked straight down."""
        choice, job.leveled = job.choice, set()
        best = choice.shape
        key = best, choice.laid[best], False
        if choice.poses or best not in masks or not heights.straight(job.cameras[key][best]):
            return
        numbers = [n for n in masks if (job.folder / numbered("mesh.glb", n)).is_file()]
        keys = [(n, self._lies(job, n), False) for n in numbers]
        self._search(job, keys)
        poses = {key[0]: job.cameras[key] for key in keys}
        other = heights.judge(poses, best)
        if other is None:
            return
        meshes = []
        for n in (best, other):
            mesh = trimesh.load(job.folder / numbered("mesh.glb", n), force="mesh")
            meshes.append(mesh.apply_transform(_pose(job, n, choice.laid[n], False)))
        mesh = heights.level(*meshes, heights.between(poses[best], poses[other]))
        if mesh is None:
            return
        mesh.apply_transform(np.linalg.inv(_pose(job, best, choice.laid[best], False)))
        (job.folder / numbered(_LEVEL_FILE, best)).write_bytes(mesh.export(file_type="glb"))
        job.leveled = {best}
        # the views again on the new shape, from the old ones
        old = job.cameras.pop(key)
        choice.starts[key[:2]] = {n: (camera, *camera.rivals) for n, camera in old.items()}
        choice.sides.pop(key[:2], None)
        for flat in (False, True):
            job.cameras.pop((best, flat, False), None)

    def _combine(self, job: Job, meshes: dict[int, Path], masks: dict) -> dict[int, Path]:
        """The file of the shape made from all images; empty if there is none. The job goes on
        without it whatever goes wrong here."""
        path = job.folder / numbered("mesh.glb", COMBINED)
        job.combine_failed = False
        try:
            path.unlink(missing_ok=True)
            mesh = visual_hull.shape(masks, meshes, lambda: job.cancel, job.known)
            if mesh is None:
                return {}
            data = mesh.export(file_type="glb")
            path.write_bytes(data)
            return {COMBINED: path}
        except views.Stopped:
            raise
        except Exception:
            _log.exception("Form aus allen Ansichten von Auftrag %s", job.id)
            job.combine_failed = True
            with contextlib.suppress(OSError):  # half a file is no shape
                path.unlink(missing_ok=True)
            return {}

    def _shape(
        self, job: Job, options: BuildOptions, number: int, choice: "views.Choice | None"
    ) -> tuple:
        """(mesh, mirror, notes, first image, colours of several images or None)."""
        found = _images(job.folder)
        notes = []
        for n in range(1, MAX_IMAGES + 1):
            if not (job.folder / numbered("input.png", n)).is_file() or not choice:
                continue
            if n not in found:
                notes.append(f"Bild {n} ließ sich nicht freistellen.")
            elif not (job.folder / numbered("mesh.glb", n)).is_file():
                notes.append(f"Aus Bild {n} ließ sich keine 3D-Form erzeugen.")

        if choice and job.told:
            notes += _side_notes(job)
        path = _mesh_file(job, number)
        mesh = trimesh.load(path, force="mesh")
        solid = len(mesh.faces) > 0 and mesh.area > 0
        automatic = options.lay == "auto" and options.align == "auto"
        laid = False
        if solid and options.lay == "flat":
            laid = bool(mesh.extents[1] > mesh.extents[2])
        elif solid and automatic and choice:
            laid = self._lies(job, number)
        elif solid and automatic:
            mask = found[number][1] if number in found else None
            laid = not np.array_equal(views.stand_up(mesh, mask), np.eye(4))
            if not laid and views.can_lie(mesh.extents):
                notes.append(_STANDING_NOTE)
        # the user said what its image shows: the bow, the top and the sides are known
        told = laid == views.TOLD
        stood = _pose(job, number, laid, False)

        key = (number, laid, False)
        masks = {n: mask for n, (_, mask) in found.items()}
        tasks = _search_tasks(job, key, masks) if (
            choice and solid and key not in job.cameras) else []
        mirror, turn = None, np.eye(4)
        # the cameras are searched in other processes while the mesh is aligned here
        with views.searching(tasks) as searched:
            mesh.apply_transform(stood)
            # an empty or broken shape is refused by the build, in plain words
            if told:
                if options.turn:
                    turn = np.array(orient.QUARTER_TURN, float)
                    mesh.apply_transform(turn)
                mirror = orient.unturned_plane(mesh)
            elif options.align == "auto" and solid:
                aligned = orient.align(mesh, options.turn, number == COMBINED)
                mesh, mirror, turn = aligned.mesh, aligned.mirror, aligned.matrix
                notes += aligned.notes
                # the cameras of several images were found on the shape as it is
                straight = None if choice or mirror is None else orient.straighten(mesh, mirror)
                if straight is not None:
                    mesh = straight
                    notes.append(_BENT_NOTE)
            elif options.turn:
                turn = np.array(orient.QUARTER_TURN, float)
                mesh.apply_transform(turn)
            if tasks:
                job.cameras[key] = dict(zip(masks, searched()))

        if not choice or not solid:
            first = next(
                n for n in range(1, MAX_IMAGES + 1)
                if (job.folder / numbered("cutout.png", n)).is_file())
            with Image.open(job.folder / numbered("cutout.png", first)) as cutout:
                rgba = cutout.convert("RGBA")
            _note_finds(rgba, job.folder, first)
            analysis = None
            if solid and options.align == "auto" and coloring.STERN in rgba.info:
                analysis = coloring.analyse_image(mesh, rgba)
                turn = orient.stern_near(analysis.camera)
                if turn is not None:
                    mesh.apply_transform(turn)
                    mirror = None if mirror is None else turn[0, 0] * mirror
                    analysis = orient.moved(analysis, turn)
                    notes = [note for note in notes if note != orient.BOW_NOTE]
            return mesh, mirror, notes, rgba, analysis

        pictures = [(n, picture) for n, (picture, _) in found.items()]
        if options.align == "auto" and not told and views.upside_down(list(job.cameras[key].values())):
            # the cameras of the turned over shape, again before it is aligned
            key = (number, laid, True)
            self._search(job, [key])
            turn = views.TURNED_OVER @ turn @ views.TURNED_OVER
            mesh.apply_transform(views.TURNED_OVER)
            mirror = None if mirror is None else -mirror
        if key not in job.analyses:
            try:
                job.analyses[key] = views.analyse(
                    *_analysis_task(job, key, pictures), stop=lambda: job.cancel,
                    told=dict(job.known) if told else None)
            except views.Stopped as error:
                raise BuildError("Abgebrochen.") from error
        return mesh, mirror, notes, pictures[0][1], orient.moved(job.analyses[key], turn)

    def _search(self, job: Job, keys: list[tuple]) -> None:
        """Search and keep the cameras of those (shape, laid flat, turned over) not known."""
        masks = {n: mask for n, (_, mask) in _images(job.folder).items()}
        groups = {key: _search_tasks(job, key, masks) for key in keys if key not in job.cameras}
        found = iter(views.cameras([task for tasks in groups.values() for task in tasks]))
        for key in groups:
            job.cameras[key] = {n: next(found) for n in masks}

    def _lies(self, job: Job, number: int) -> bool:
        """Whether this shape of several images has to be laid flat."""
        if number not in job.choice.laid:
            keys = [(number, False, False), (number, True, False)]
            self._search(job, keys)
            found = _images(job.folder)
            job.choice.laid[number] = views.lies(
                job.cameras[keys[0]], job.cameras[keys[1]],
                job.folder / numbered("mesh.glb", number),
                found[number][1] if number in found else None)
        return job.choice.laid[number]

    def _forget_older(self, current: Job) -> None:
        """Free what other jobs have computed; a further build of one computes it again.

        Only called with the build lock held, so that no build is using it.
        """
        with self._lock:
            for job in self._jobs.values():
                if job is not current:
                    job.choice, job.cameras, job.analyses = None, {}, {}

    def _watch(self, job: Job) -> None:
        """Follow the worker of a job, then build the first ship."""
        try:
            error, done = None, False
            timed_out = threading.Event()

            def limit() -> threading.Timer:
                timer = threading.Timer(
                    self.ai_timeout, lambda: (timed_out.set(), job.worker.kill()))
                timer.daemon = True
                timer.start()
                return timer

            timer = limit()
            for line in job.worker.lines():
                try:
                    event = json.loads(line)
                    step, error = event.get("step"), event.get("error", error)
                    done = done or event.get("done") is True
                except (ValueError, AttributeError):
                    continue
                if step:
                    # several images, or a busy GPU, may take long: only a stuck step ends it
                    timer.cancel()
                    timer = limit()
                    with self._lock:
                        job.step = step
                        job.timing.note(step)
            code = job.worker.wait()
            timer.cancel()
            with self._lock:
                if job.cancel:
                    return
                if timed_out.is_set() and (code or not done):
                    self._fail(job, (
                        "Die KI-Verarbeitung hat zu lange gedauert (mehr als "
                        f"{self.ai_timeout / 60:.0f} Minuten für einen Schritt) und wurde "
                        "abgebrochen. Andere Programme schließen, die die Grafikkarte nutzen."))
                    return
                if error or code or not done:
                    _log.error("KI-Lauf fehlgeschlagen, siehe %s", job.folder / "worker.log")
                    self._fail(job, error or (
                        "Die KI-Verarbeitung ist unerwartet abgebrochen. Einzelheiten stehen "
                        "im Protokoll des Auftrags (worker.log)."))
                    return
                job.ai_done, job.step = True, _BUILDING
                job.timing.note(_BUILDING)

            def check_cancelled():
                if job.cancel:
                    raise JobError(409, "Abgebrochen.")

            with self._build_lock:
                if job.cancel:
                    return
                self._forget_older(job)
                result = self._build(job, job.options or BuildOptions(
                    lay=job.lay, paint=job.paint, interior=job.interior, targets=job.targets),
                    check_cancelled)
            with self._lock:
                if not job.cancel:
                    job.result, job.state, job.step = result, "done", "Fertig"
        except JobError:
            pass  # cancelled between two builds
        except BuildError as error:
            self._fail(job, str(error))
        except Exception as error:  # the job must never stay "running"
            _log.exception("Auftrag %s", job.id)
            job.worker.kill()
            job.worker.wait()
            self._fail(job, "Unerwarteter Fehler beim Erzeugen des Schiffs.")

    def _fail(self, job: Job, message: str) -> None:
        with self._lock:
            if not job.cancel:
                job.state, job.message = "failed", message

    def _prune(self, current: str) -> None:
        """Delete all but the newest job folders; only folders named like a job id."""
        for folder in old_folders(self.folder, current, KEEP_JOBS - 1):
            shutil.rmtree(folder, ignore_errors=True)
            with self._lock:
                self._jobs.pop(folder.name, None)


def run_ship(
    store: JobStore, images: Path | Sequence[Path], ships_dir: Path, lay: str = "auto",
    paint: str = "normal", interior: InteriorSettings | None = InteriorSettings(),
    targets: TargetSettings | None = None,
) -> None:
    """Turn the images of one ship into <ships_dir>/<name of the first image>.xml."""
    images = [images] if isinstance(images, Path) else list(images)
    check_count(len(images))
    started = time.monotonic()
    job_id = store.create(
        [image.read_bytes() for image in images], lay, paint, interior, targets)
    step = None
    while (status := store.status(job_id))["state"] == "running":
        if status["step"] != step:
            step = status["step"]
            print(f"{time.monotonic() - started:6.1f} s  {step} ...", flush=True)
        time.sleep(0.2)
    if status["state"] != "done":
        raise JobError(500, status["message"] or "Abgebrochen.")
    ships_dir.mkdir(parents=True, exist_ok=True)
    name = store.export(job_id, ships_dir, images[0].stem[:80].strip(" ."))
    result = store.result(job_id)
    if result.images > 1:
        print("Form aus allen Ansichten" if result.shape == COMBINED
              else f"Form aus Bild {result.shape}")
    if result.values:
        print(_summary(result.values))
    if targets and not interior:
        print("Ohne Innenleben wirken die Zielvorgaben nicht.")
    for found in result.checks:
        print(_check_line(found))
    for note in result.notes:
        print(f"Hinweis: {note}")
    print(f"{time.monotonic() - started:6.1f} s  {len(result.ship.blocks)} Blöcke: "
          f"{ships_dir / f'{name}.xml'}")


def _summary(values: Values) -> str:
    """The most important values on two lines, then what of them is only estimated."""
    # the model says so for ships larger than the measured ones
    rough = any(text.startswith("Tempo und Drehen") for text in values.estimated)
    mark = " (geschätzt)" if rough else ""
    lines = [
        f"Tempo {values.max_velocity:.0f} m/s{mark}, "
        f"Beschleunigung {values.acceleration:.0f} m/s²{mark}, "
        f"Gieren {values.yaw:.2f} rad/s{mark}, Slots {values.sockets}",
        f"Strom {values.energy_yield / 1e9:.2f} GW (Verbrauch {values.energy_use / 1e9:.2f} GW), "
        f"Crew {values.crew_needed} von {values.crew_places} Plätzen, "
        f"Kosten {values.money:.0f} Credits und {values.resources:.0f} Material",
    ]
    return "\n".join(lines + [f"geschätzt: {text}" for text in german(values.estimated)])


def _decimal(value, digits: int, rounding=ROUND_HALF_EVEN) -> Decimal:
    # 15 digits: without the noise of the binary fraction
    return Decimal(f"{value:.15g}").quantize(Decimal(1).scaleb(-digits), rounding)


def _number(value: Decimal) -> str:
    text = f"{value:f}"
    return (text.rstrip("0").rstrip(".") if "." in text else text).replace(".", ",")


def _check_line(check: dict) -> str:
    """One target: met or missed, wanted, reached and why."""
    agility = check["name"] == "agility"
    minimum = f"min_{check['name']}" in TARGET_LABELS
    name = ("min_" if minimum else "max_") + check["name"]
    digits = 2 if agility or check["wanted"] < 100 else 0
    # against the user: a minimum is rounded down, a limit up; never may a miss look met
    while True:
        reached = _decimal(check["reached"], digits, ROUND_FLOOR if minimum else ROUND_CEILING)
        if agility:
            wanted = AGILITY_WORDS[check["wanted"]]
            break
        shown = _decimal(check["wanted"], max(digits, 2))
        wanted = _number(shown)
        if (reached >= shown if minimum else reached <= shown) == check["met"] or digits >= 9:
            break
        digits += 1
    text = (f"{'erfüllt' if check['met'] else 'verfehlt'}: {TARGET_LABELS[name]}: gewünscht "
            f"{wanted}, erreicht {_number(reached)}{' rad/s' if agility else ''}")
    return text if check["met"] else f"{text}. {check['reason']}"


# switch -> target
_TARGET_SWITCHES = {
    "--kosten": "max_credits", "--materialmenge": "max_material", "--slots": "min_slots",
    "--jaeger": "min_fighters", "--torpedos": "min_torpedoes", "--tempo": "min_speed",
    "--wendigkeit": "min_agility",
    **{f"--max-{label.lower()}": f"max_{name}" for name, label in zip(RESOURCES, MATERIALS)},
}


def _targets(argv: list[str]) -> TargetSettings | None:
    """Take the targets out of argv; ValueError with the switch for a wrong value."""
    found = {}
    for switch, name in _TARGET_SWITCHES.items():
        while switch in argv:
            at = argv.index(switch)
            word = "".join(argv[at + 1:at + 2]).lower()
            del argv[at:at + 2]
            if name == "min_agility":
                steps = {german_word: key for key, german_word in AGILITY_WORDS.items()}
                word = steps.get(word.replace("ae", "ä"), "")
            else:
                if re.fullmatch(r"\d{1,3}(\.\d{3})+", word):  # 40.000
                    word = word.replace(".", "")
                word = word.replace(",", ".")
            try:
                TargetSettings(**{name: word})
            except ValidationError as error:
                raise ValueError(f"{switch}: Dieser Wert geht nicht.") from error
            found[name] = word
    return TargetSettings(**found) if found else None


_USAGE = f"""Aufruf: mise run ship -- [Schalter] <Bild> [weitere Bilder desselben Schiffs, höchstens {MAX_IMAGES}]
  --lage auto|liegend|ki       wie das Schiff liegt
  --farben aus|normal|fein     Farbdetails
  --innen an|aus               Innenleben (Vorgabe: an)
  --klasse kampfschiff|jaeger|frachter|miner
  --material eisen|titan|naonit|trinium|xanion|ogonit|avorion   (Vorgabe: titan)
  --panzerung keine|wenig|mittel|viel   (ohne: nach Klasse)
  --geschuetz keine|zwilling|vierling|kanone|gatling|raketen|bergbau|laser   (Aussehen auf Turmbasen; ohne: nach Klasse)
  --nebengeschuetze an|aus   (Turmbasen für Point Defense und Laser; ohne: an)
  --riesenschiff an|aus      (nur kleine Geschütze; ohne: nach der Größe des Cockpits auf den Bildern)
  --mit Teil,...               zusätzlich einbauen
  --ohne Teil,...              weglassen
Zielvorgaben (nur mit Innenleben, sie können die Länge ändern):
  --kosten Zahl                höchstens so viele Credits
  --materialmenge Zahl         höchstens so viel Material insgesamt
  --max-eisen Zahl, --max-titan Zahl, --max-naonit ... höchstens so viel von diesem Rohstoff
  --slots Zahl                 mindestens so viele Systemslots
  --jaeger Zahl                Platz für mindestens so viele kleine Jäger (große brauchen bis zu 8-mal so viel)
  --torpedos Zahl              mindestens so viel Torpedo-Lagerplatz (ein Torpedo braucht 1 bis 25)
  --tempo Zahl                 mindestens so viele m/s
  --wendigkeit träge|mittel|wendig
Teile: {", ".join(WORDS)}
Umlaute als ae, oe, ue. --help zeigt diese Hilfe."""


def _interior(argv: list[str]) -> InteriorSettings | None:
    """Take the interior switches out of argv; ValueError for a word that is not known."""
    def values(name: str) -> list[str]:
        found = []
        while name in argv:
            at = argv.index(name)
            if at + 1 == len(argv):
                raise ValueError(name)
            found.append(argv[at + 1].lower())
            del argv[at:at + 2]
        return found

    def one(name: str, words: dict, default):
        found = values(name)
        if not found:
            return default
        if found[-1] not in words:
            raise ValueError(found[-1])
        return words[found[-1]]

    enabled = one("--innen", {"an": True, "aus": False}, True)
    classes = {spec.label.lower(): key for key, spec in CLASSES.items()}
    classes |= {"jaeger": "fighter", "jäger": "fighter"}
    settings = {
        "ship_class": one("--klasse", classes, "warship"),
        "material": one("--material", {name.lower(): n for n, name in enumerate(MATERIALS)}, 1),
        "armor": one(
            "--panzerung", {"keine": "none", "wenig": "low", "mittel": "medium", "viel": "high"},
            None),
        "turret": one(
            "--geschuetz", {
                "keine": "none", "zwilling": "twin", "vierling": "quad", "kanone": "cannon",
                "gatling": "gatling", "raketen": "missile", "bergbau": "mining",
                "laser": "laser"}, None),
        "mounts": one("--nebengeschuetze", {"an": True, "aus": False}, True),
        "giant": one("--riesenschiff", {"an": True, "aus": False}, None),
        "select": {}, "extras": [],
    }
    # "--ohne" comes second: it wins over "--mit"
    for name, on in (("--mit", True), ("--ohne", False)):
        for word in ",".join(values(name)).split(","):
            if not word:
                continue
            part = WORDS.get(word.replace("ä", "ae"))
            if part in OPTIONAL:
                settings["select"][part] = on
            elif part in EXTRAS:
                settings["extras"] = [e for e in settings["extras"] if e != part]
                if on:
                    settings["extras"].append(part)
            else:
                raise ValueError(word)
    try:
        return InteriorSettings(**settings) if enabled else None
    except ValidationError as error:
        raise ValueError(str(error)) from error


def main(argv: list[str]) -> None:
    argv = list(argv)
    if {"--help", "-h"} & set(argv):
        print(_USAGE)
        return

    def option(name: str, words: dict) -> str | None:
        """The value of "name word", the first word without it, None for an unknown one."""
        if name not in argv:
            return next(iter(words.values()))
        at = argv.index(name)
        value = words.get("".join(argv[at + 1:at + 2]))
        del argv[at:at + 2]
        return value

    lay = option("--lage", {"auto": "auto", "liegend": "flat", "ki": "upright"})
    paint = option("--farben", {"normal": "normal", "aus": "off", "fein": "fine"})
    try:
        targets = _targets(argv)
    except ValueError as error:
        sys.exit(f"{error}\n{_USAGE}")
    try:
        interior = _interior(argv)
    except ValueError:
        sys.exit(_USAGE)
    if lay is None or paint is None or not 1 <= len(argv) <= MAX_IMAGES:
        sys.exit(_USAGE)
    for name in argv:
        if not Path(name).is_file():
            sys.exit(f"Die Bilddatei „{name}“ wurde nicht gefunden.")
    store = JobStore()
    try:
        # only what differs from the default of run_ship
        changed = {} if interior == InteriorSettings() else {"interior": interior}
        if targets:
            changed["targets"] = targets
        run_ship(store, [Path(name) for name in argv], SHIPS_DIR, lay, paint, **changed)
    except (JobError, ExportError, OSError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit("Abgebrochen.")
    finally:
        store.close()


if __name__ == "__main__":
    main(sys.argv[1:])
