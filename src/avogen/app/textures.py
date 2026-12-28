"""Block textures of the installed game for the view.

The files belong to the game: they are only read, shrunk into a cache below .work and
served to the local page, never copied into the project.
"""

import json
import os
import re
import threading
from pathlib import Path

from PIL import Image

from avogen.app.catalog import _FAMILY_ALIASES
from avogen.blockshapes import SHAPES_FILE, shape_from_name
from avogen.calibration.server import GAME_DIR

CACHE_DIR = Path(__file__).resolve().parents[3] / ".work" / "textures"
MATERIALS = 7
MAX_SIZE = 512
WINDOW_SIZE = 1024  # one tile spans 80 units; smaller would lose the windows

_PLATES = ("", "_n", "_armor", "_armor_mask", "_cargo", "_cargo_mask", "_cargo_n", "_windows")
_PARTS = (
    "academy", "battery", "computercore", "dock", "generator", "gyro", "inertiadampener",
    "integritygenerator", "shieldgenerator", "thruster", "torpedostorage", "torpedotube", "turretbase",
)
NAMES = (
    *(f"plates{m}{kind}" for m in range(MATERIALS) for kind in _PLATES),
    *_PARTS, *(f"{part}_n" for part in _PARTS), "rock", "rock_n",
)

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
    **dict.fromkeys((
        "Light", "ColoredLight", "FlashingLight1000_1000", "FlashingLight500_1500",
        "FlashingLight1000_3000", "Glow"), "light"),
    **dict.fromkeys((
        "Stone", "RichStone", "SuperRichStone", "RiftStone", "RichRiftStone",
        "SuperRichRiftStone", "GlowStone"), "rock"),
}


def type_looks() -> dict[str, str]:
    """The look of every block type, by type number."""
    types = json.loads(SHAPES_FILE.with_name("block_types.json").read_text(encoding="utf-8"))
    looks = {"0": "hull"}
    for name, type_id in types.items():
        shape = shape_from_name(name)
        family = name if shape == "Box" else name.replace(shape, "")
        looks[str(type_id)] = _LOOKS.get(_FAMILY_ALIASES.get(family, family), "hull")
    return looks


def _steam_roots() -> list[Path]:
    """Folders Steam may be installed in."""
    roots = []
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
            roots.append(Path(winreg.QueryValueEx(key, "SteamPath")[0]))
    except (ImportError, OSError):
        pass
    for variable in ("ProgramFiles(x86)", "ProgramFiles"):
        if os.environ.get(variable):
            roots.append(Path(os.environ[variable]) / "Steam")
    return roots


def _libraries(root: Path) -> list[Path]:
    """The Steam folder and the other libraries it lists."""
    try:
        listing = (root / "steamapps" / "libraryfolders.vdf").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return [root]
    return [root] + [
        Path(path.replace("\\\\", "\\")) for path in re.findall(r'"path"\s+"([^"]*)"', listing)]


def _has_textures(game: Path) -> bool:
    try:
        return (game / "data" / "textures" / "blocks").is_dir()
    except OSError:
        return False


def find_game() -> Path | None:
    """The game folder: AVORION_DIR if set, else the Steam libraries."""
    chosen = os.environ.get("AVORION_DIR")
    if chosen:
        return Path(chosen) if _has_textures(Path(chosen)) else None
    candidates = [
        library / "steamapps" / "common" / "Avorion"
        for root in _steam_roots() for library in _libraries(root)
    ]
    return next((game for game in [*candidates, GAME_DIR] if _has_textures(game)), None)


class Textures:
    def __init__(self, game_dir: Path | None = None, cache_dir: Path = CACHE_DIR):
        self._game_dir = game_dir
        self._cache_dir = cache_dir
        self._lock = threading.Lock()

    def _sources(self) -> dict[str, Path]:
        """The listed textures the game has, by name."""
        game = self._game_dir or find_game()
        if game is None:
            return {}
        folder = game / "data" / "textures" / "blocks"
        found = {}
        for name in NAMES:
            for suffix in (".png", ".bmp"):  # the png wins where the game has both
                if (folder / f"{name}{suffix}").is_file():
                    found[name] = folder / f"{name}{suffix}"
                    break
        return found

    def listing(self) -> dict:
        names = list(self._sources())
        return {"available": bool(names), "names": names, "types": type_looks()}

    def file(self, name: str) -> Path | None:
        """The cached PNG of a listed texture, made anew when the game's file or folder changed."""
        # only names of the list become paths, so a name cannot leave the folders
        source = self._sources().get(name)
        if source is None:
            return None
        target = self._cache_dir / f"{name}.png"
        stamp = target.with_suffix(".source")  # which file the PNG was made from
        try:
            with self._lock:
                made_from = f"{source.resolve()}\n{source.stat().st_mtime_ns}"
                if (not target.is_file() or not stamp.is_file()
                        or stamp.read_text(encoding="utf-8") != made_from):
                    self._shrink(source, target, WINDOW_SIZE if name.endswith("_windows") else MAX_SIZE)
                    stamp.write_text(made_from, encoding="utf-8")
        except (OSError, ValueError, SyntaxError):  # what Pillow raises for broken files
            return None
        return target

    def _shrink(self, source: Path, target: Path, size: int) -> None:
        with Image.open(source) as image:
            image = image.convert("RGBA" if image.has_transparency_data else "RGB")
        image.thumbnail((size, size), Image.Resampling.LANCZOS)
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".part")
        image.save(part, "PNG")
        part.replace(target)
