"""The commands of the skill, see SKILL.md:

    avorion-ship-builder new <folder>              empty script to start from
    avorion-ship-builder preview <ship.py>         picture of the hull -> hull.png
    avorion-ship-builder build <ship.py>           interior and turrets -> ship.xml, .png
    avorion-ship-builder test <ship.xml>           the ship on the game's own server
    avorion-ship-builder show <ship.xml>           the ship in 3D in the browser -> view.html
    avorion-ship-builder save <ship.xml> <name>    into the game's folder of ships
    avorion-ship-builder check                     whether game and folders are found
    avorion-ship-builder install                   the skill for AI tools

A script has the hull as `m` (a Model) and may have `ship`, a dict with the fields of
Settings, and `templates`, the pictures by the view they show. Results are written beside it.
"""

import argparse
import math
import runpy
import sys
import webbrowser
from pathlib import Path

from avogen import game, install
from avogen.build import mounts, turrets
from avogen.build.blocks import MAX_BLOCKS, BuildError, check_ship
from avogen.export import ExportError, save_ship
from avogen.interior.options import MATERIALS
from avogen.interior.targets import build_with_targets
from avogen.interior.values import Values, measured_values, ship_values
from avogen.model import picture, viewer
from avogen.settings import Settings
from avogen.shipfile import Ship, ShipFormatError, read_ship, write_ship

# with more blocks the interior may not find room below the limit of the game
_ROOM = 2600
# hull blocks that a ship with a shield should at least have; fewer below this length in metres
_DETAILED, _DETAILED_SMALL, _SMALL = 1000, 600, 30
_ALWAYS_SHOWN = ("front left", "back left", "bottom left")
_TEMPLATE = '''from avogen.model.parts import Model, circle

m = Model("c0c4c8", raster=.05)  # bow +z, up +y, port +x

ship = {"length": 30, "ship_class": "warship", "material": "Titanium"}
templates = {}
'''


def load(script: Path) -> tuple[Ship, Settings, dict]:
    """(hull in its final length, settings, templates) of a script."""
    found = runpy.run_path(str(script))
    if "m" not in found:
        raise ValueError(f"{script} has no model `m`.")
    settings = Settings.read(found.get("ship", {}))
    templates = {}
    for name, file in found.get("templates", {}).items():
        if name not in picture.VIEWS:
            raise ValueError(f"Unknown view `{name}`, possible are: {', '.join(picture.VIEWS)}.")
        templates[name] = script.parent / file
    ship = found["m"].ship(settings.length)
    _check(ship)
    return ship, settings, templates


def finish(hull: Ship, settings: Settings) -> tuple[Ship, Values, list[str]]:
    """The hull with turret bases, interior and turrets; the values; notes."""
    found = build_with_targets(
        hull, settings.options(), settings.targets,
        fitted=lambda ship: mounts.fit(ship, extra=settings.mounts, giant=settings.giant))
    kind = settings.turret_kind()
    ship = found.result.ship if kind == "none" else turrets.equip(found.result.ship, kind)
    _check(ship)
    checks = [f"Target {c.name}: {'met' if c.met else 'missed'} ({c.reached})"
              + (f" - {c.reason}" if c.reason else "") for c in found.checks]
    notes = found.result.notes + found.notes + _blind(ship) + checks
    return ship, ship_values(ship), notes


def _blind(ship: Ship) -> list[str]:
    """Notes on turrets that cannot fire to the bow."""
    notes = []
    for what, centres in (("Hull", mounts.blind(ship)), ("Another turret", mounts.shadowed(ship))):
        if centres:
            places = ", ".join("/".join(f"{v:.1f}" for v in centre) for centre in centres)
            notes.append(f"{what} in the line of fire to the bow of {len(centres)} turrets, "
                         f"at x/y/z in metres: {places}.")
    return notes


def _details(hull: Ship, settings: Settings) -> list[str]:
    """A note if the hull is too plain for a ship with a shield."""
    least = _DETAILED_SMALL if settings.length < _SMALL else _DETAILED
    if len(hull.blocks) >= least or not settings.options().offers("ShieldGenerator"):
        return []
    return [f"Small details are missing: the hull has {len(hull.blocks)} blocks, with a shield "
            f"it should have at least {least}."]


def _check(ship: Ship) -> None:
    problems = check_ship(ship)
    if problems:
        raise BuildError(" ".join(problems[:5]))


def report(ship: Ship, values: Values) -> str:
    turns = map(_seconds, (values.yaw, values.pitch, values.roll))
    rooms = "".join(f", {label} {value:,.0f}" for label, value in (
        ("cargo", values.cargo), ("shield", values.shield), ("hangar", values.hangar),
        ("torpedo storage", values.torpedoes)) if value)
    sizes = [max(b.upper[a] for b in ship.blocks) - min(b.lower[a] for b in ship.blocks)
             for a in (2, 0, 1)]
    energy = values.energy_use / values.energy_yield if values.energy_yield else math.inf
    return "\n".join((
        f"Size L/W/H: {' / '.join(f'{s:.1f}' for s in sizes)} m, {len(ship.blocks)} blocks, "
        f"{len(ship.turrets)} turrets",
        "Full turn (yaw/pitch/roll): " + " / ".join(f"{t:.1f} s" for t in turns),
        f"Speed {values.max_velocity:.0f} m/s, acceleration {values.acceleration:.0f}, brakes {values.brake:.0f}, "
        f"durability {values.durability:.0f}{rooms}",
        f"Energy: {energy:.0%} used, crew {values.crew_needed} of {values.crew_places}, "
        f"{values.sockets} system slots, {values.money:,.0f} credits",
        "Material: " + ", ".join(f"{amount:,.0f} {name}" for name, amount in zip(
            MATERIALS, values.by_material) if amount)))


def _seconds(rate: float) -> float:
    """The time of a full turn."""
    return 2 * math.pi / rate if rate else math.inf


def test(paths: list[Path]) -> bool:
    """Load ships on the game's server; whether all agree with the calculation. The server gives
    them to an AI faction, whose ships turn faster than those of a player."""
    from avogen.calibration import probes

    entries = [{"id": str(n), "xml": p.read_text(encoding="utf-8"), "details": True}
               for n, p in enumerate(paths)]
    records = probes._probe(plans=entries, ships=entries, timeout_s=100)
    probes._check_errors(records)
    merged: dict = {}
    for record in records:
        merged.setdefault(record.get("id"), {}).update(record)
    good = True
    for n, path in enumerate(paths):
        record, values = merged[str(n)], measured_values(read_ship(path))
        print(path.name)
        for label, game, own in (
                ("system slots", record["sockets"], values.sockets),
                ("credits", record["money"], values.money),
                ("yaw, s", record["craft"]["YawSpeed"], values.yaw),
                ("pitch, s", record["craft"]["PitchSpeed"], values.pitch),
                ("roll, s", record["craft"]["RollSpeed"], values.roll)):
            same = abs(game - own) <= max(0.02 * abs(own), 0.02)
            if label.endswith(", s"):
                game, own = round(_seconds(game), 1), round(_seconds(own), 1)
            good &= same
            print(f"  {label}: game {game:g}, calculated {own:g}{'' if same else '  <-- differs'}")
    return good


def environment() -> bool:
    """Say what is found; whether ships can be tested."""
    found, ships = game.find_game(), game.ships_dir()
    print(f"Game: {found or 'not found (set AVORION_DIR); building works anyway'}")
    print(f"Ship folder: {ships}{'' if ships.is_dir() else ' (missing, start Avorion once)'}")
    return found is not None


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="avorion-ship-builder", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("new").add_argument("folder", type=Path)
    for name in ("preview", "build"):
        sub = commands.add_parser(name)
        sub.add_argument("file", type=Path)
        sub.add_argument("--views", nargs="+", choices=tuple(picture.VIEWS))
        sub.add_argument("--center", nargs=3, type=float, metavar=("X", "Y", "Z"),
                         help="center of the picture, in metres of the finished ship")
        sub.add_argument("--width", type=float, help="width of the picture in metres, for details")
    commands.add_parser("test").add_argument("file", type=Path)
    sub = commands.add_parser("show")
    sub.add_argument("file", type=Path)
    sub.add_argument("--no-browser", action="store_true", help="only write the file")
    sub = commands.add_parser("save")
    sub.add_argument("file", type=Path)
    sub.add_argument("name")
    sub.add_argument("--folder", type=Path, default=game.ships_dir())
    commands.add_parser("check")
    sub = commands.add_parser("install")
    sub.add_argument("--tools", choices=tuple(install.PLACES), default="all")
    sub.add_argument("--project", type=Path, help="only for this project instead of for the user")
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (BuildError, ExportError, ShipFormatError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


def _run(args) -> int:
    if args.command == "check":
        return 0 if environment() else 1
    if args.command == "install":
        for path in install.install(args.tools, args.project or Path.home()):
            print(f"Installed: {path}")
        return 0
    if args.command == "new":
        args.folder.mkdir(parents=True, exist_ok=True)
        with open(args.folder / "ship.py", "x", encoding="utf-8") as file:
            file.write(_TEMPLATE)
        print(f"Created: {args.folder / 'ship.py'}")
        return 0
    if args.command == "test":
        from avogen.calibration.server import CalibrationError

        try:
            return 0 if test([args.file]) else 1
        except CalibrationError as error:
            raise ValueError(error) from error
    if args.command == "show":
        ship = read_ship(args.file)
        name = args.file.stem if args.file.stem != "ship" else args.file.resolve().parent.name
        target = args.file.with_name("view.html").resolve()
        if not viewer.write(ship, target, name, report(ship, ship_values(ship))):
            print("Without textures: Avorion not found (set AVORION_DIR).")
        print(f"3D view: {target}")
        if not args.no_browser and not webbrowser.open(target.as_uri()):
            print("No browser found, please open the file yourself.")
        return 0
    if args.command == "save":
        name = save_ship(read_ship(args.file), args.folder, args.name)
        print(f"Saved: {args.folder / name}.xml")
        return 0

    hull, settings, templates = load(args.file)
    views = args.views or [
        name for name in picture.VIEWS if name in templates or name in _ALWAYS_SHOWN]
    look = {"views": views, "middle": args.center, "width": args.width}
    print(f"Hull: {len(hull.blocks)} blocks", *_details(hull, settings), sep="\n")
    if len(hull.blocks) > _ROOM:
        print(f"Too many for a full interior (up to {_ROOM} are fine, "
              f"a finished ship may have {MAX_BLOCKS}).")
    if args.command == "preview":
        for note in _blind(hull):
            print(note)
        target = args.file.with_name("hull.png")
        picture.sheet(hull, target, templates, **look)
    else:
        ship, values, notes = finish(hull, settings)
        xml, target = (args.file.with_name(f"ship{end}") for end in (".xml", ".png"))
        xml.unlink(missing_ok=True)  # made by an earlier run
        write_ship(ship, xml)
        picture.sheet(ship, target, templates, **look)
        print(report(ship, values), *notes, f"File: {xml}", sep="\n")
    print(f"Picture: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
