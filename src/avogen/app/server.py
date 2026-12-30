"""Local server of the app: shows ship files and turns images into ships.

Only the export of a job writes into the ships folder, and it never overwrites.
"""

import base64
import io
import logging
import mimetypes
import os
import socket
import sys
from contextlib import asynccontextmanager
from email.message import Message
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from avogen.app.catalog import build_catalog
from avogen.app.export import ExportError
from avogen.app.interior import (
    FIELD_LABELS, TARGET_LABELS, InteriorSettings, TargetSettings, choices, impossible_targets,
    values_json, file_values,
)
from avogen.app.jobs import (
    MAX_TOTAL, MAX_UPLOAD, TOO_LARGE_TOGETHER, BuildOptions, JobError, JobStore, check_count, read_image,
)
from avogen.app import progress
from avogen.app.pictures import PictureStore
from avogen.app.textures import Textures
from avogen.build import turrets
from avogen.build.hull import BuildResult
from avogen.shape import sheet
from avogen.shipfile import Block, Ship, ShipFormatError, read_ship

_log = logging.getLogger(__name__)

PORT = 8770
STATIC_DIR = Path(__file__).resolve().parents[3] / "web" / "dist"
# the headers and boundaries of an upload with several images
_FORM_OVERHEAD = 64 * 1024
_HINT = """<!doctype html>
<html lang="de"><meta charset="utf-8"><title>Schiffsansicht</title>
<p>Die Oberfläche ist noch nicht gebaut (Ordner web/dist fehlt).</p></html>
"""


def default_ships_dir() -> Path:
    return Path(os.environ.get("APPDATA", "")) / "Avorion" / "ships"


class ExportRequest(BaseModel):
    name: str


class PictureRequest(BaseModel):
    prompt: str
    ship_class: str = "warship"


class ImpossibleRequest(BaseModel):
    interior: InteriorSettings = InteriorSettings()
    targets: TargetSettings


def create_app(
    ships_dir: Path, static_dir: Path | None = None, jobs: JobStore | None = None,
    textures: Textures | None = None, pictures: PictureStore | None = None,
) -> FastAPI:
    jobs = jobs or JobStore()
    pictures = pictures or PictureStore()
    textures = textures or Textures()

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            pictures.close()
            jobs.close()

    # The API docs would load scripts from the internet; FastAPI's telemetry is not wanted.
    app = FastAPI(
        docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan,
        telemetry={
            "tracing": False, "metrics": False, "logs": False,
            "operation_spans": False, "auto_configure": False,
        },
    )

    # Foreign web pages can send requests to 127.0.0.1: writing needs the own origin.
    # The middleware added last runs first, so the Host header is checked before.
    @app.middleware("http")
    async def own_origin(request: Request, call_next):
        own = f"http://{request.headers.get('host')}"
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("origin") != own:
            return JSONResponse({"detail": "Anfrage von einer fremden Seite abgelehnt."}, 403)
        return await call_next(request)

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    catalog = build_catalog()

    @app.exception_handler(JobError)
    @app.exception_handler(ExportError)
    async def refused(request: Request, error: JobError | ExportError):
        return JSONResponse({"detail": str(error)}, error.status)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, error: RequestValidationError):
        fields = sorted({_field(e["loc"]) for e in error.errors()
                         if len(e["loc"]) > 1 and isinstance(e["loc"][1], str)})
        detail = f"Ungültige Werte: {', '.join(fields)}." if fields else "Ungültige Anfrage."
        return JSONResponse({"detail": detail}, 422)

    @app.post("/api/jobs")
    async def create_job(request: Request) -> dict:
        header = request.headers.get("content-type", "")
        kind = header.split(";")[0].strip().lower()
        if kind not in ("image/png", "image/jpeg", "image/webp", "image/bmp", "multipart/form-data"):
            raise HTTPException(422, "Bitte ein Bild (PNG, JPG, WEBP oder BMP) hochladen.")
        if jobs.busy():
            raise HTTPException(409, "Es läuft schon ein Auftrag. Bitte warten oder abbrechen.")
        if pictures.busy():
            raise HTTPException(409, "Es entstehen gerade Bilder. Bitte warten oder abbrechen.")
        if kind == "multipart/form-data":
            body = await _read_body(request, MAX_TOTAL + _FORM_OVERHEAD, TOO_LARGE_TOGETHER)
            data = _form_files(header, body)
            check_count(len(data))
        else:
            data = await _read_body(
                request, MAX_UPLOAD, f"Das Bild ist größer als {MAX_UPLOAD // 1024 // 1024} MB.")
        # everything the first ship is built with, as for a build
        options = None
        if (given := request.query_params.get("einstellungen")) is not None:
            try:
                options = BuildOptions.model_validate_json(given)
            except ValidationError as error:
                raise HTTPException(422, "Die Einstellungen sind ungültig.") from error
        # as older pages ask for it: the first ship gets the default interior
        interior = InteriorSettings() if request.query_params.get("innen") == "an" else None
        return {"id": await run_in_threadpool(
            jobs.create, data, interior=interior, options=options)}

    @app.get("/api/gpu")
    def gpu() -> dict:
        """Free memory in MB (null if unknown), and how much a job needs to be fast."""
        return {"free": progress.free_memory(), "enough": progress.ENOUGH}

    @app.post("/api/split")
    async def split_image(request: Request) -> dict:
        """The views of a picture that shows a ship several times; none for a single picture."""
        data = await _read_body(
            request, MAX_UPLOAD, f"Das Bild ist größer als {MAX_UPLOAD // 1024 // 1024} MB.")

        def work() -> list[str]:
            parts = []
            for view in sheet.split(read_image(data)):
                file = io.BytesIO()
                view.save(file, "PNG")
                parts.append(base64.b64encode(file.getvalue()).decode("ascii"))
            return parts

        return {"images": await run_in_threadpool(work)}

    # plain functions run in a thread pool, so building does not block the server
    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> dict:
        return jobs.status(job_id)

    @app.delete("/api/jobs/{job_id}")
    def cancel_job(job_id: str) -> dict:
        jobs.cancel(job_id)
        return jobs.status(job_id)

    @app.post("/api/jobs/{job_id}/build")
    def build(job_id: str, options: BuildOptions) -> dict:
        return _result_json(jobs.build(job_id, options))

    @app.get("/api/jobs/{job_id}/ship")
    def job_ship(job_id: str) -> dict:
        return _result_json(jobs.result(job_id))

    @app.post("/api/jobs/{job_id}/export")
    def export(job_id: str, body: ExportRequest) -> dict:
        return {"name": jobs.export(job_id, ships_dir, body.name)}

    @app.get("/api/pictures/available")
    def pictures_available() -> dict:
        return pictures.available()

    @app.post("/api/pictures")
    def create_pictures(body: PictureRequest) -> dict:
        return {"id": pictures.create(body.prompt, jobs.busy, body.ship_class)}

    @app.get("/api/pictures/{run_id}")
    def picture_status(run_id: str) -> dict:
        return pictures.status(run_id)

    @app.delete("/api/pictures/{run_id}")
    def cancel_pictures(run_id: str) -> dict:
        pictures.cancel(run_id)
        return pictures.status(run_id)

    @app.get("/api/pictures/{run_id}/{number}")
    def one_picture(run_id: str, number: int) -> FileResponse:
        return FileResponse(pictures.image(run_id, number), media_type="image/png")

    @app.get("/api/ships")
    def ships() -> dict:
        names = sorted(_ship_files(ships_dir), key=str.casefold)
        return {
            "folder": str(ships_dir),
            "folder_exists": ships_dir.is_dir(),
            "ships": [{"name": name} for name in names],
        }

    @app.get("/api/ships/{name}")
    def ship(name: str) -> dict:
        # only names from the listing are opened, so a name cannot leave the folder
        path = _ship_files(ships_dir).get(name)
        if path is None:
            raise HTTPException(404, f"Schiff „{name}“ nicht gefunden.")
        try:
            found = read_ship(path)
        except ShipFormatError as error:
            raise HTTPException(422, f"Die Schiffsdatei „{name}“ ist fehlerhaft.") from error
        except OSError as error:
            raise HTTPException(422, f"Die Schiffsdatei „{name}“ kann nicht gelesen werden.") from error
        return _ship_json(name, found) | {"values": _file_values(name, found)}

    @app.get("/api/interior/options")
    def interior_options() -> dict:
        return choices()

    # asked while the user types, long before a ship is built
    @app.post("/api/interior/impossible")
    def impossible(body: ImpossibleRequest) -> dict:
        return impossible_targets(body.interior, body.targets)

    @app.get("/api/catalog")
    def get_catalog() -> dict:
        return catalog

    @app.get("/api/textures")
    def texture_list() -> dict:
        return textures.listing()

    @app.get("/api/textures/{name}")
    def texture(name: str) -> FileResponse:
        path = textures.file(name)
        if path is None:
            raise HTTPException(404, "Diese Textur gibt es nicht.")
        return FileResponse(path, media_type="image/png")

    if static_dir is not None and (static_dir / "index.html").is_file():
        # Windows may map .js to text/plain, which browsers reject for modules.
        mimetypes.add_type("text/javascript", ".js")
        app.mount("/", StaticFiles(directory=static_dir, html=True))
    else:
        app.add_api_route("/", lambda: HTMLResponse(_HINT))
    return app


def _ship_files(folder: Path) -> dict[str, Path]:
    """The *.xml files directly in the folder by ship name; empty if there is no folder."""
    try:
        if not folder.is_dir():
            return {}
        return {p.stem: p for p in folder.iterdir() if p.suffix.lower() == ".xml" and p.is_file()}
    except OSError as error:
        raise HTTPException(503, f"Der Schiffsordner „{folder}“ kann nicht gelesen werden.") from error


def _form_files(header: str, body: bytes) -> list[bytes]:
    """The files of a multipart/form-data body, in their order."""
    parsed = Message()
    parsed["content-type"] = header
    boundary = parsed.get_boundary()
    broken = HTTPException(422, "Die hochgeladenen Bilder sind unvollständig.")
    if not boundary:
        raise broken
    # every delimiter is a line of its own; the one before the first part has no line before it
    parts = (b"\r\n" + body).split(b"\r\n--" + boundary.encode("utf-8", "replace"))
    if len(parts) < 2 or not parts[-1].startswith(b"--"):
        raise broken
    files = []
    for part in parts[1:-1]:
        headers, found, content = part.partition(b"\r\n\r\n")
        if not found:
            raise broken
        if b"filename=" in headers:
            files.append(content)
    return files


async def _read_body(request: Request, limit: int, message: str) -> bytes:
    """The body, refused as soon as it is larger than the limit."""
    too_large = HTTPException(413, message)
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > limit:
        raise too_large
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > limit:
            raise too_large
    return bytes(data)


def _ship_json(name: str, ship: Ship) -> dict:
    return {
        "name": name, "size": _size(ship.blocks), "blocks": [_block_json(b) for b in ship.blocks],
        "turrets": [_block_json(b) for b in _shown_turrets(name, ship)]}


def _shown_turrets(name: str, ship: Ship) -> list[Block]:
    """The designs where they stand; a file with broken ones is shown without."""
    try:
        return turrets.shown(ship)
    except (ArithmeticError, LookupError, ValueError):
        _log.exception("Geschütze von %s", name)
        return []


def _file_values(name: str, ship: Ship) -> dict | None:
    """The values of a saved ship; one that they cannot be computed for is still shown."""
    try:
        return file_values(ship)
    except (ArithmeticError, LookupError, ValueError):
        _log.exception("Werte von %s", name)
        return None


def _field(location: tuple) -> str:
    """The name of a refused value."""
    if location[1] == "targets":
        if len(location) == 2:
            return "Zielvorgaben"
        return f"Zielvorgaben ({TARGET_LABELS.get(location[2], 'unbekannte Angabe')})"
    if location[1] != "interior":
        return str(location[1])
    if len(location) == 2:
        return "Innenleben"
    return f"Innenleben ({FIELD_LABELS.get(location[2], 'unbekannte Angabe')})"


def _result_json(result: BuildResult) -> dict:
    # a plain BuildResult has no interior
    values = getattr(result, "values", None)
    placed = getattr(result, "placed", None)
    return _ship_json("Neues Schiff", result.ship) | {
        "iou": result.iou, "notes": result.notes, "symmetric": result.symmetric,
        "shape": result.shape, "best": result.best, "shapes": list(result.shapes),
        "images": result.images, "one_sided": result.parts,
        "values": values and values_json(values, placed),
        "placed": placed, "interior_notes": getattr(result, "interior_notes", []),
        "interior": getattr(result, "interior", None),
        "checks": getattr(result, "checks", []), "length": getattr(result, "length", None)}


def _size(blocks: list[Block]) -> list[float]:
    if not blocks:
        return [0, 0, 0]
    return [
        max(b.upper[axis] for b in blocks) - min(b.lower[axis] for b in blocks) for axis in range(3)
    ]


def _block_json(block: Block) -> dict:
    return {
        "id": block.id,
        "parent": block.parent,
        "lower": block.lower,
        "upper": block.upper,
        "type": block.type,
        "material": block.material,
        "look": block.look,
        "up": block.up,
        "color": block.color,
        "secondaryColor": block.secondary_color,
    }


def _bind() -> socket.socket:
    """Take the port ourselves: uvicorn would only report a taken port in English."""
    sock = socket.socket()
    # On Windows, address reuse would let a second server take the same port.
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        sock.bind(("127.0.0.1", PORT))
    except OSError as error:
        sock.close()
        sys.exit(f"Port {PORT} ist nicht frei. Läuft die App schon? ({error})")
    return sock


def main(argv: list[str]) -> None:
    """Serve the ships of a folder: [folder]."""
    ships_dir = Path(argv[0]).resolve() if argv else default_ships_dir()
    with _bind() as sock:
        config = uvicorn.Config(create_app(ships_dir, STATIC_DIR), log_level="warning")
        print(f"Schiffsansicht: http://127.0.0.1:{PORT}/   (Beenden mit Strg+C)", flush=True)
        try:
            uvicorn.Server(config).run(sockets=[sock])
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main(sys.argv[1:])
