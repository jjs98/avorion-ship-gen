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
    """The ship was not written."""


def check_name(name: str) -> str:
    """The trimmed name, or ExportError if it cannot be a file name on Windows."""
    name = name.strip()
    if not name:
        raise ExportError("Please give the ship a name.")
    if len(name) > MAX_NAME:
        raise ExportError(f"The name is too long (at most {MAX_NAME} characters).")
    # Cc: control characters, Cs: unpaired surrogates
    if any(c in _FORBIDDEN or unicodedata.category(c) in ("Cc", "Cs") for c in name):
        raise ExportError(
            'The name must not contain control characters or any of these: '
            '< > : " / \\ | ? *')
    if name.endswith("."):
        raise ExportError("The name must not end with a dot.")
    # "nul.txt" is a device as well
    if _DEVICE.fullmatch(name.split(".")[0].rstrip()):
        raise ExportError(f'"{name}" is a reserved name on Windows.')
    return name


def save_ship(ship: Ship, folder: Path, name: str) -> str:
    """Write the ship as <name>.xml, numbered if the name is taken; returns the final name."""
    name = check_name(name)
    if not folder.is_dir():
        _log.warning("Ship folder missing: %s", folder)
        raise ExportError(
            "Avorion's ship folder is missing. Please start Avorion once, save a ship "
            "and try again.")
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
        raise ExportError(f'There are already too many ships named "{name}".')
    except OSError as error:
        _log.exception("Export to %s failed", folder)
        reason = (
            "The file is locked or access was denied (virus scanner, "
            "file sync?). Please try again."
            if isinstance(error, PermissionError) else "Is the disk full?")
        raise ExportError(f"The ship could not be written. {reason}") from error
    finally:
        if created:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:  # must not replace the result or the first error
                _log.warning("File left behind: %s", temporary, exc_info=True)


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
        raise ExportError("The written file cannot be read back.") from error
    if ship_to_xml(written) != ship_to_xml(ship):
        raise ExportError("The written file differs from the ship.")
    problems = check_ship(written)
    if problems:
        raise ExportError(f"The ship is invalid: {' '.join(problems[:3])}")


def _publish(temporary: Path, target: Path) -> None:
    """Give the finished file its name in one step; FileExistsError if the name is taken."""
    if os.name == "nt":
        os.rename(temporary, target)  # does not overwrite on Windows
    else:
        os.link(temporary, target)
