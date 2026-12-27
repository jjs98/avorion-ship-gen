"""Write a ship into a ships folder: never overwrite, and completely or not at all."""

import os
import re
import secrets
import unicodedata
from pathlib import Path

from avogen.build.hull import check_ship
from avogen.shipfile import Ship, ShipFormatError, read_ship, ship_to_xml, write_ship

MAX_NAME = 80
_FORBIDDEN = set('<>:"/\\|?*')
_DEVICE = re.compile(r"(CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(COM|LPT)[0-9¹²³])", re.IGNORECASE)


class ExportError(RuntimeError):
    """The ship was not written; status is the HTTP status that fits."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def check_name(name: str) -> str:
    """The trimmed name, or ExportError if it cannot be a file name on Windows."""
    name = name.strip()
    if not name:
        raise ExportError(422, "Bitte einen Namen für das Schiff angeben.")
    if len(name) > MAX_NAME:
        raise ExportError(422, f"Der Name ist zu lang (höchstens {MAX_NAME} Zeichen).")
    # Cc: control characters, Cs: unpaired surrogates
    if any(c in _FORBIDDEN or unicodedata.category(c) in ("Cc", "Cs") for c in name):
        raise ExportError(
            422, 'Der Name darf keine Steuerzeichen und keines dieser Zeichen enthalten: '
            '< > : " / \\ | ? *')
    if name.endswith("."):
        raise ExportError(422, "Der Name darf nicht mit einem Punkt enden.")
    # "nul.txt" is a device as well
    if _DEVICE.fullmatch(name.split(".")[0].rstrip()):
        raise ExportError(422, f"„{name}“ ist unter Windows als Name reserviert.")
    return name


def save_ship(ship: Ship, folder: Path, name: str) -> str:
    """Write the ship as <name>.xml, numbered if the name is taken; returns the final name."""
    name = check_name(name)
    if not folder.is_dir():
        raise ExportError(
            409, f"Der Schiffsordner „{folder}“ fehlt. Bitte Avorion einmal starten, ein "
            "Schiff speichern und dann erneut exportieren.")
    # not *.xml, so that the game does not list the unfinished file
    temporary = folder / f".avogen-{secrets.token_hex(8)}.tmp"
    created = False
    try:
        write_ship(ship, temporary)
        created = True
        _verify(ship, temporary)
        taken = {path.name.casefold() for path in folder.iterdir()}
        for number in range(1, 10_000):
            candidate = name if number == 1 else f"{name} ({number})"
            if f"{candidate}.xml".casefold() in taken:
                continue
            try:
                _publish(temporary, folder / f"{candidate}.xml")
            except FileExistsError:
                continue
            return candidate
        raise ExportError(409, f"Es gibt schon zu viele Schiffe mit dem Namen „{name}“.")
    except OSError as error:
        raise ExportError(500, f"Das Schiff konnte nicht geschrieben werden. ({error})") from error
    finally:
        if created:
            temporary.unlink(missing_ok=True)


def _verify(ship: Ship, path: Path) -> None:
    try:
        written = read_ship(path)
    except ShipFormatError as error:
        raise ExportError(500, "Die geschriebene Datei ist nicht wieder lesbar.") from error
    if ship_to_xml(written) != ship_to_xml(ship):
        raise ExportError(500, "Die geschriebene Datei weicht vom Schiff ab.")
    problems = check_ship(written)
    if problems:
        raise ExportError(422, f"Das Schiff ist ungültig: {' '.join(problems[:3])}")


def _publish(temporary: Path, target: Path) -> None:
    """Give the finished file its name in one step; FileExistsError if the name is taken."""
    if os.name == "nt":
        os.rename(temporary, target)  # does not overwrite on Windows
    else:
        os.link(temporary, target)
