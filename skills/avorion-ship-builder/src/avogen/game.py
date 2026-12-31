"""Where the game, its folder of ships and our own working files are."""

import os
import re
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]  # the folder of the skill
DATA_DIR = ROOT_DIR / "data"
# the test server writes here, never into the folders of the game
WORK_DIR = Path(
    os.environ.get("AVORION_SHIP_CACHE") or Path.home() / ".cache" / "avorion-ship-builder") / "server"
SERVERS = ("AvorionServer.exe", "AvorionServer")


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
    return [*roots, Path.home() / ".steam" / "steam", Path.home() / ".local" / "share" / "Steam"]


def _libraries(root: Path) -> list[Path]:
    """The Steam folder and the other libraries it lists."""
    try:
        listing = (root / "steamapps" / "libraryfolders.vdf").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return [root]
    return [root] + [
        Path(path.replace("\\\\", "\\")) for path in re.findall(r'"path"\s+"([^"]*)"', listing)]


def server_of(game: Path) -> Path | None:
    return next((game / "bin" / name for name in SERVERS if (game / "bin" / name).is_file()), None)


def find_game() -> Path | None:
    """The game folder: AVORION_DIR if set, else the Steam libraries."""
    chosen = os.environ.get("AVORION_DIR")
    if chosen:
        return Path(chosen) if server_of(Path(chosen)) else None
    candidates = (library / "steamapps" / "common" / "Avorion"
                  for root in _steam_roots() for library in _libraries(root))
    return next((game for game in candidates if server_of(game)), None)


def ships_dir() -> Path:
    """Where the game keeps the ships of the player."""
    if os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "Avorion" / "ships"
    return Path.home() / ".avorion" / "ships"
