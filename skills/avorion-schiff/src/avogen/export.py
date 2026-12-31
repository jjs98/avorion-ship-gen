"""Write a ship into a ships folder: never overwrite, and completely or not at all."""

import logging
import os
import re
import secrets
import time
import unicodedata
from pathlib import Path

from avogen.build.blocks import check_ship
from avogen.shipfile import Ship, ShipFormatError, read_ship, ship_to_xml, write_ship

MAX_NAME = 80
# seconds; virus scanners and sync tools lock new files for a moment
RETRY_PAUSES = (0.1, 0.3, 0.6)
_log = logging.getLogger(__name__)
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
        _log.warning("Schiffsordner fehlt: %s", folder)
        raise ExportError(
            409, "Der Schiffsordner von Avorion fehlt. Bitte Avorion einmal starten, ein "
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
                _publish_retrying(temporary, folder / f"{candidate}.xml")
            except FileExistsError:
                continue
            return candidate
        raise ExportError(409, f"Es gibt schon zu viele Schiffe mit dem Namen „{name}“.")
    except OSError as error:
        _log.exception("Export nach %s fehlgeschlagen", folder)
        reason = (
            "Die Datei ist gesperrt oder der Zugriff wurde verweigert (Virenscanner, "
            "Synchronisierung?). Bitte erneut versuchen."
            if isinstance(error, PermissionError) else "Ist der Datenträger voll?")
        raise ExportError(500, f"Das Schiff konnte nicht geschrieben werden. {reason}") from error
    finally:
        if created:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:  # must not replace the result or the first error
                _log.warning("Datei bleibt liegen: %s", temporary, exc_info=True)


def _publish_retrying(temporary: Path, target: Path) -> None:
    for pause in RETRY_PAUSES:
        try:
            return _publish(temporary, target)
        except PermissionError:
            time.sleep(pause)
    _publish(temporary, target)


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
