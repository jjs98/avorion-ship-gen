"""Local server of the visualizer: reads ship files and never writes them."""

import mimetypes
import os
import socket
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from avogen.app.catalog import build_catalog
from avogen.shipfile import Block, ShipFormatError, read_ship

PORT = 8770
STATIC_DIR = Path(__file__).resolve().parents[3] / "web" / "dist"
_HINT = """<!doctype html>
<html lang="de"><meta charset="utf-8"><title>Schiffsansicht</title>
<p>Die Oberfläche ist noch nicht gebaut (Ordner web/dist fehlt).</p></html>
"""


def default_ships_dir() -> Path:
    return Path(os.environ.get("APPDATA", "")) / "Avorion" / "ships"


def create_app(ships_dir: Path, static_dir: Path | None = None) -> FastAPI:
    # The API docs would load scripts from the internet; FastAPI's telemetry is not wanted.
    app = FastAPI(
        docs_url=None, redoc_url=None, openapi_url=None,
        telemetry={
            "tracing": False, "metrics": False, "logs": False,
            "operation_spans": False, "auto_configure": False,
        },
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    catalog = build_catalog()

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
            blocks = read_ship(path).blocks
        except ShipFormatError as error:
            raise HTTPException(422, f"Die Schiffsdatei „{name}“ ist fehlerhaft.") from error
        except OSError as error:
            raise HTTPException(422, f"Die Schiffsdatei „{name}“ kann nicht gelesen werden.") from error
        return {"name": name, "size": _size(blocks), "blocks": [_block_json(b) for b in blocks]}

    @app.get("/api/catalog")
    def get_catalog() -> dict:
        return catalog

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
