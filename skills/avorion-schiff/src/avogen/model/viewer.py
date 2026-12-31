"""A web page with the ship in 3D and the textures of the installed game.

The page is one file that needs no server and no network. The textures belong to the game: they
are only read, shrunk and put into the page, which is meant for the computer it was made on.
"""

import base64
import functools
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from avogen import game
from avogen.blockshapes import shape_from_name
from avogen.build import turrets
from avogen.model.picture import _faces
from avogen.shipfile import Ship

_SIZE, _WINDOW_SIZE = 512, 1024  # one tile of windows spans eight others
# family of a block type (its name without the shape) -> look; everything else is plating
_LOOKS = {
    "Armor": "armor",
    "CargoBay": "cargo",
    "Quarters": "windows",
    "Academy": "academy",
    "Engine": "engine",
    "Thruster": "thruster",
    "DirectionalThruster": "thruster",
    "InertiaDampener": "inertiadampener",
    "Gyro": "gyro",
    "Generator": "generator",
    "EnergyContainer": "battery",
    "ShieldGenerator": "shieldgenerator",
    "IntegrityGenerator": "integritygenerator",
    "ComputerCore": "computercore",
    "Dock": "dock",
    "TorpedoStorage": "torpedostorage",
    "TorpedoLauncher": "torpedotube",
    "FrontTorpedoLauncher": "torpedotube",
    "TurretBase": "turretbase",
    "ArmoredTurretBase": "turretbase",
    "Glass": "glass",
    **dict.fromkeys((
        "Light", "ColoredLight", "FlashingLight1000_1000", "FlashingLight500_1500",
        "FlashingLight1000_3000", "Glow"), "light"),
}
# family -> (name, colour) of what a cut shows; the rest is hull
_PARTS = {
    "Armor": ("Panzerung", "#56657a"),
    "Engine": ("Triebwerk", "#ef8a2f"),
    "Thruster": ("Steuerdüse", "#c95f2a"),
    "DirectionalThruster": ("Steuerdüse", "#c95f2a"),
    "InertiaDampener": ("Trägheitsdämpfer", "#b5588e"),
    "Gyro": ("Gyroskop", "#e58bc0"),
    "HyperspaceCore": ("Hyperraumkern", "#5b57d6"),
    "Generator": ("Generator", "#f2d23c"),
    "EnergyContainer": ("Energiespeicher", "#a8a02c"),
    "ShieldGenerator": ("Schildgenerator", "#38b6e8"),
    "IntegrityGenerator": ("Integritätsfeld", "#1f6f9c"),
    "CargoBay": ("Frachtraum", "#b07a4a"),
    "Quarters": ("Quartier", "#58c46a"),
    "Hangar": ("Hangar", "#9a78e0"),
    "TorpedoLauncher": ("Torpedoschacht", "#e2484d"),
    "FrontTorpedoLauncher": ("Torpedoschacht", "#e2484d"),
    "TorpedoStorage": ("Torpedolager", "#8f2c36"),
    "ComputerCore": ("Computerkern", "#37d3b4"),
    "Academy": ("Akademie", "#2f8a4a"),
    "CloningPod": ("Klonkapsel", "#2f8a4a"),
    "Transporter": ("Transporter", "#7fa3ff"),
    "Assembly": ("Montageblock", "#8b6fb0"),
}
_HULL = ("Hülle", "#aab4c0")
_PLAIN = ("hull", "engine", "windows", "armor", "cargo")  # looks without a picture of their own
_VERTEX = np.dtype([("at", "<f4", 3), ("normal", "<i2", 4), ("face", "<u2", 2),
                    ("color", "u1", 4), ("second", "u1", 4)])


@functools.cache
def _looks() -> dict[int, tuple]:
    """(look, (name, colour) in a cut) of every block type."""
    types = json.loads((game.DATA_DIR / "block_types.json").read_text(encoding="utf-8"))
    looks = {}
    for name, number in types.items():
        shape = shape_from_name(name)
        family = name if shape == "Box" else name.replace(shape, "")
        looks[number] = _LOOKS.get(family, "hull"), _PARTS.get(family, _HULL)
    return looks


def _maps(look: str, material: int) -> dict[str, str]:
    """The textures of a look by what they are for."""
    if look in ("light", "glass"):
        return {}
    plate = f"plates{material}"
    if look in ("armor", "cargo"):
        return {"plate": f"{plate}_{look}", "mask": f"{plate}_{look}_mask",
                "normal": f"{plate}_n" if look == "armor" else f"{plate}_cargo_n"}
    maps = {"plate": plate, "normal": f"{plate}_n"}
    if look == "windows":
        maps["windows"] = f"{plate}_windows"
    if look not in _PLAIN:
        maps |= {"overlay": look, "overlayNormal": f"{look}_n"}
    return maps


def _texture(folder: Path, name: str) -> str | None:
    """A texture as a data URL; None if the game does not have it."""
    for suffix in (".png", ".bmp"):  # the png wins where the game has both
        try:
            with Image.open(folder / f"{name}{suffix}") as image:
                image = image.convert("RGBA" if image.has_transparency_data else "RGB")
        except (OSError, ValueError, SyntaxError):  # what Pillow raises for broken files
            continue
        size = _WINDOW_SIZE if name.endswith("_windows") else _SIZE
        image.thumbnail((size, size), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        image.save(out, "WEBP", quality=90, exact=True, lossless=name.endswith(("_n", "_mask")))
        return "data:image/webp;base64," + base64.b64encode(out.getvalue()).decode()
    return None


def _rgba(color: str | None) -> list[int]:
    """Of "aarrggbb"; no colour is transparent."""
    if not color:
        return [0, 0, 0, 0]
    return [int(color[i:i + 2], 16) for i in (2, 4, 6, 0)]


def _vertices(blocks: list) -> np.ndarray:
    """The corners of all triangles."""
    alike = defaultdict(list)
    for block in blocks:
        alike[block.type, block.look, block.up].append(block)
    parts = []
    for key, group in alike.items():
        corners, triangles = _faces(*key)
        lower = np.array([b.lower for b in group], float)
        size = np.array([b.upper for b in group], float) - lower
        points = (lower[:, None] + corners * size[:, None])[:, triangles]  # block, triangle, corner
        normals = np.cross(points[:, :, 1] - points[:, :, 0], points[:, :, 2] - points[:, :, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-12)
        # how far a corner is along its face, from 0 to 1; triangles in one plane are one face
        level = np.abs(normals[..., 1:2]) > 0.99
        side = np.cross(np.where(level, (0.0, 0, 1), (0.0, 1, 0)), normals)
        side /= np.maximum(np.linalg.norm(side, axis=2, keepdims=True), 1e-12)
        flat = np.stack([np.einsum("btcx,btx->btc", points, axis)
                         for axis in (side, np.cross(normals, side))], -1)
        unit = np.cross(corners[triangles[:, 1]] - corners[triangles[:, 0]],
                        corners[triangles[:, 2]] - corners[triangles[:, 0]])
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
        for face in np.unique(np.round(unit, 3), axis=0):
            on = np.flatnonzero(np.abs(unit - face).max(1) < 2e-3)
            low = flat[:, on].min((1, 2), keepdims=True)
            flat[:, on] = (flat[:, on] - low) / np.maximum(
                flat[:, on].max((1, 2), keepdims=True) - low, 1e-9)
        made = np.zeros(points.shape[:3], _VERTEX)
        made["at"] = points
        made["normal"][..., :3] = np.round(normals * 32767)[:, :, None]
        made["face"] = np.round(np.clip(flat, 0, 1) * 65535)
        made["color"] = np.array([_rgba(b.color) for b in group])[:, None, None]
        made["second"] = np.array([_rgba(b.secondary_color) for b in group])[:, None, None]
        parts.append(made.reshape(-1))
    return np.concatenate(parts)


def write(ship: Ship, target: Path, name: str, notes: str = "") -> bool:
    """Write the page; whether it has the textures of the game."""
    groups = defaultdict(list)
    for block in ship.blocks + turrets.shown(ship):
        look, part = _looks().get(block.type, ("hull", _HULL))
        groups[look, 0 if look == "light" else block.material, part].append(block)
    found = game.find_game()
    folder = found / "data" / "textures" / "blocks" if found else None
    pictures: dict[str, str | None] = {}
    draws, vertices = [], []
    for (look, material, (part, color)), blocks in groups.items():
        maps = _maps(look, material)
        for picture in maps.values():
            if picture not in pictures:
                pictures[picture] = _texture(folder, picture) if folder else None
        vertices.append(_vertices(blocks))
        draws.append({"look": look, "count": len(vertices[-1]), "part": part, "color": color,
                      "maps": {use: p for use, p in maps.items() if pictures[p]}})
    pictures = {picture: data for picture, data in pictures.items() if data}
    corners = np.array([(b.lower, b.upper) for b in ship.blocks], float)
    data = {
        "name": name, "notes": notes, "draws": draws, "pictures": pictures,
        "low": corners[:, 0].min(0).tolist(), "high": corners[:, 1].max(0).tolist(),
        "vertices": base64.b64encode(gzip.compress(np.concatenate(vertices).tobytes())).decode(),
    }
    page = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    # "<" could end the script the data stands in
    text = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    target.write_text(page.replace("/*DATA*/null", text, 1), encoding="utf-8")
    return bool(pictures)
