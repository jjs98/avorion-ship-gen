"""The commands of the skill, see SKILL.md:

    avorion-schiff neu <Ordner>                    empty script to start from
    avorion-schiff ansehen <schiff.py>             picture of the hull -> huelle.png
    avorion-schiff bauen <schiff.py>               interior and turrets -> schiff.xml, .png
    avorion-schiff testen <schiff.xml>             the ship on the game's own server
    avorion-schiff zeigen <schiff.xml>             the ship in 3D in the browser -> ansicht.html
    avorion-schiff uebernehmen <schiff.xml> <Name> into the game's folder of ships
    avorion-schiff umgebung                        whether game and folders are found
    avorion-schiff installieren                    the skill for AI tools

A script has the hull as `m` (a Model) and may have `schiff`, a dict with the fields of
Settings, and `vorlagen`, the pictures by the view they show. Results are written beside it.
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
from avogen.interior.targets import build_with_targets
from avogen.interior.values import Values, measured_values, ship_values
from avogen.model import picture, viewer
from avogen.settings import Settings
from avogen.shipfile import Ship, ShipFormatError, read_ship, write_ship

# with more blocks the interior may not find room below the limit of the game
_ROOM = 2600
_ALWAYS_SHOWN = ("vorn links", "hinten links", "unten links")
_TEMPLATE = '''from avogen.model.parts import Model, circle

m = Model("c0c4c8", raster=.05)  # Bug +z, oben +y, links +x

schiff = {"length": 30, "ship_class": "warship", "material": "Titan"}
vorlagen = {}
'''


def load(script: Path) -> tuple[Ship, Settings, dict]:
    """(hull in its final length, settings, templates) of a script."""
    found = runpy.run_path(str(script))
    if "m" not in found:
        raise ValueError(f"{script} hat kein Modell „m“.")
    settings = Settings.read(found.get("schiff", {}))
    templates = {}
    for name, file in found.get("vorlagen", {}).items():
        if name not in picture.VIEWS:
            raise ValueError(f"Unbekannte Ansicht „{name}“, möglich: {', '.join(picture.VIEWS)}.")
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
    checks = [f"Ziel {c.name}: {'erreicht' if c.met else 'verfehlt'} ({c.reached})"
              + (f" – {c.reason}" if c.reason else "") for c in found.checks]
    return ship, ship_values(ship), found.result.notes + found.notes + checks


def _check(ship: Ship) -> None:
    problems = check_ship(ship)
    if problems:
        raise BuildError(" ".join(problems[:5]))


def report(ship: Ship, values: Values) -> str:
    turns = map(_seconds, (values.yaw, values.pitch, values.roll))
    rooms = "".join(f", {label} {value:,.0f}" for label, value in (
        ("Fracht", values.cargo), ("Schild", values.shield), ("Hangar", values.hangar),
        ("Torpedolager", values.torpedoes)) if value)
    sizes = [max(b.upper[a] for b in ship.blocks) - min(b.lower[a] for b in ship.blocks)
             for a in (2, 0, 1)]
    energy = values.energy_use / values.energy_yield if values.energy_yield else math.inf
    return "\n".join((
        f"Maße L/B/H: {' / '.join(f'{s:.1f}' for s in sizes)} m, {len(ship.blocks)} Blöcke, "
        f"{len(ship.turrets)} Türme",
        "Volle Drehung (gieren/nicken/rollen): " + " / ".join(f"{t:.1f} s" for t in turns),
        f"Tempo {values.max_velocity:.0f} m/s, Beschleunigung {values.acceleration:.0f}, Bremse {values.brake:.0f}, "
        f"Haltbarkeit {values.durability:.0f}{rooms}",
        f"Energie: {energy:.0%} genutzt, Crew {values.crew_needed} von {values.crew_places}, "
        f"{values.sockets} Systemplätze, {values.money:,.0f} Credits"))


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
                ("Systemplätze", record["sockets"], values.sockets),
                ("Credits", record["money"], values.money),
                ("Gieren, s", record["craft"]["YawSpeed"], values.yaw),
                ("Nicken, s", record["craft"]["PitchSpeed"], values.pitch),
                ("Rollen, s", record["craft"]["RollSpeed"], values.roll)):
            same = abs(game - own) <= max(0.02 * abs(own), 0.02)
            if label.endswith(", s"):
                game, own = round(_seconds(game), 1), round(_seconds(own), 1)
            good &= same
            print(f"  {label}: Spiel {game:g}, Rechnung {own:g}{'' if same else '  <-- weicht ab'}")
    return good


def environment() -> bool:
    """Say what is found; whether ships can be tested."""
    found, ships = game.find_game(), game.ships_dir()
    print(f"Spiel: {found or 'nicht gefunden (AVORION_DIR setzen); Bauen geht trotzdem'}")
    print(f"Schiffsordner: {ships}{'' if ships.is_dir() else ' (fehlt, Avorion einmal starten)'}")
    return found is not None


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="avorion-schiff", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="befehl", required=True)
    commands.add_parser("neu").add_argument("ordner", type=Path)
    for name in ("ansehen", "bauen"):
        sub = commands.add_parser(name)
        sub.add_argument("datei", type=Path)
        sub.add_argument("--ansichten", nargs="+", choices=tuple(picture.VIEWS))
        sub.add_argument("--mitte", nargs=3, type=float, metavar=("X", "Y", "Z"),
                         help="Bildmitte in Metern im fertigen Schiff")
        sub.add_argument("--breite", type=float, help="Bildbreite in Metern, für Ausschnitte")
    commands.add_parser("testen").add_argument("datei", type=Path)
    sub = commands.add_parser("zeigen")
    sub.add_argument("datei", type=Path)
    sub.add_argument("--nur-datei", action="store_true", help="den Browser nicht öffnen")
    sub = commands.add_parser("uebernehmen")
    sub.add_argument("datei", type=Path)
    sub.add_argument("name")
    sub.add_argument("--ordner", type=Path, default=game.ships_dir())
    commands.add_parser("umgebung")
    sub = commands.add_parser("installieren")
    sub.add_argument("--fuer", choices=tuple(install.PLACES), default="alle")
    sub.add_argument("--projekt", type=Path, help="nur für dieses Projekt statt für den Nutzer")
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (BuildError, ExportError, ShipFormatError, ValueError, OSError) as error:
        print(f"Fehler: {error}", file=sys.stderr)
        return 1


def _run(args) -> int:
    if args.befehl == "umgebung":
        return 0 if environment() else 1
    if args.befehl == "installieren":
        for path in install.install(args.fuer, args.projekt or Path.home()):
            print(f"Installiert: {path}")
        return 0
    if args.befehl == "neu":
        args.ordner.mkdir(parents=True, exist_ok=True)
        with open(args.ordner / "schiff.py", "x", encoding="utf-8") as file:
            file.write(_TEMPLATE)
        print(f"Angelegt: {args.ordner / 'schiff.py'}")
        return 0
    if args.befehl == "testen":
        from avogen.calibration.server import CalibrationError

        try:
            return 0 if test([args.datei]) else 1
        except CalibrationError as error:
            raise ValueError(error) from error
    if args.befehl == "zeigen":
        ship = read_ship(args.datei)
        name = args.datei.stem if args.datei.stem != "schiff" else args.datei.resolve().parent.name
        target = args.datei.with_name("ansicht.html").resolve()
        if not viewer.write(ship, target, name, report(ship, ship_values(ship))):
            print("Ohne Texturen: Avorion nicht gefunden (AVORION_DIR setzen).")
        print(f"3D-Ansicht: {target}")
        if not args.nur_datei and not webbrowser.open(target.as_uri()):
            print("Kein Browser gefunden, bitte die Datei selbst öffnen.")
        return 0
    if args.befehl == "uebernehmen":
        name = save_ship(read_ship(args.datei), args.ordner, args.name)
        print(f"Gespeichert: {args.ordner / name}.xml")
        return 0

    hull, settings, templates = load(args.datei)
    views = args.ansichten or [
        name for name in picture.VIEWS if name in templates or name in _ALWAYS_SHOWN]
    look = {"views": views, "middle": args.mitte, "width": args.breite}
    print(f"Hülle: {len(hull.blocks)} Blöcke")
    if len(hull.blocks) > _ROOM:
        print(f"Zu viele für ein volles Innenleben (gut sind bis {_ROOM}, "
              f"ein fertiges Schiff darf {MAX_BLOCKS} haben).")
    if args.befehl == "ansehen":
        target = args.datei.with_name("huelle.png")
        picture.sheet(hull, target, templates, **look)
    else:
        ship, values, notes = finish(hull, settings)
        xml, target = (args.datei.with_name(f"schiff{end}") for end in (".xml", ".png"))
        xml.unlink(missing_ok=True)  # made by an earlier run
        write_ship(ship, xml)
        picture.sheet(ship, target, templates, **look)
        print(report(ship, values), *notes, f"Datei: {xml}", sep="\n")
    print(f"Bild: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
