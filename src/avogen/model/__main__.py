"""Commands for a ship modelled in a script, see .claude/skills/avorion-schiff:

    python -m avogen.model ansehen <schiff.py>              picture of the hull -> huelle.png
    python -m avogen.model bauen <schiff.py>                interior and turrets -> schiff.xml, .png
    python -m avogen.model testen <schiff.xml>              the ship on the game's own server
    python -m avogen.model uebernehmen <schiff.xml> <Name>  into Avorion's folder of ships

The script has the hull as `m` (a Model) and may have `schiff`, a dict with length and settings,
and `vorlagen`, the pictures by the view they show. Results are written beside it.
"""

import argparse
import math
import os
import runpy
import sys
from dataclasses import replace
from pathlib import Path

from avogen.app.export import ExportError, save_ship
from avogen.app.interior import InteriorSettings, TargetSettings
from avogen.build import mounts, turrets
from avogen.build.hull import MAX_BLOCKS, BuildError, check_ship
from avogen.interior.targets import build_with_targets
from avogen.interior.values import Values, measured_values, ship_values
from avogen.model import picture
from avogen.shipfile import Ship, read_ship, write_ship

LENGTH = 30.0
# with more blocks the interior may not find room below the limit of the game
_ROOM = 2600


def load(script: Path) -> tuple[Ship, dict, dict]:
    """(hull in its final length, settings, templates) of a script."""
    found = runpy.run_path(str(script))
    settings = dict(found.get("schiff", {}))
    length = float(settings.pop("length", LENGTH))
    templates = {}
    for name, file in found.get("vorlagen", {}).items():
        if name not in picture.VIEWS:
            raise ValueError(f"Unbekannte Ansicht „{name}“, möglich: {', '.join(picture.VIEWS)}.")
        templates[name] = script.parent / file
    ship = found["m"].ship(length)
    problems = check_ship(ship)
    if problems:
        raise BuildError(" ".join(problems[:5]))
    return ship, settings, templates


def finish(hull: Ship, settings: dict) -> tuple[Ship, Values, list[str]]:
    """The hull with turret bases, interior and turrets. settings: the fields of
    InteriorSettings, and `targets` with those of TargetSettings."""
    settings = dict(settings)
    targets = TargetSettings(**settings.pop("targets", {})).targets()
    interior = InteriorSettings(**settings)
    found = build_with_targets(
        hull, interior.options(), targets,
        fitted=lambda ship: mounts.fit(ship, extra=interior.mounts, giant=bool(interior.giant)))
    kind = interior.turret_kind()
    ship = found.result.ship if kind == "none" else turrets.equip(found.result.ship, kind)
    problems = check_ship(ship)
    if problems:
        raise BuildError(" ".join(problems[:5]))
    checks = [f"Ziel {c.name}: {'erreicht' if c.met else 'verfehlt'} ({c.reached})"
              + (f" – {c.reason}" if c.reason else "") for c in found.checks]
    return ship, ship_values(ship), found.result.notes + found.notes + checks


def report(ship: Ship, values: Values) -> str:
    turns = (2 * math.pi / v if v else math.inf for v in (values.yaw, values.pitch, values.roll))
    sizes = [max(b.upper[a] for b in ship.blocks) - min(b.lower[a] for b in ship.blocks)
             for a in (2, 0, 1)]
    energy = values.energy_use / values.energy_yield if values.energy_yield else math.inf
    return "\n".join((
        f"Maße L/B/H: {' / '.join(f'{s:.1f}' for s in sizes)} m, {len(ship.blocks)} Blöcke, "
        f"{len(ship.turrets)} Türme",
        "Volle Drehung (gieren/nicken/rollen): " + " / ".join(f"{t:.1f} s" for t in turns),
        f"Beschleunigung {values.acceleration:.0f}, Bremse {values.brake:.0f}, "
        f"Haltbarkeit {values.durability:.0f}",
        f"Energie: {energy:.0%} genutzt, Crew {values.crew_needed} von {values.crew_places}, "
        f"{values.sockets} Systemplätze, {values.money:,.0f} Credits"))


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
                ("Gieren", record["craft"]["YawSpeed"], values.yaw),
                ("Nicken", record["craft"]["PitchSpeed"], values.pitch),
                ("Rollen", record["craft"]["RollSpeed"], values.roll)):
            same = abs(game - own) <= max(0.02 * abs(own), 0.02)
            good &= same
            print(f"  {label}: Spiel {game:g}, Rechnung {own:g}{'' if same else '  <-- weicht ab'}")
    return good


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="avogen.model")
    parser.add_argument("befehl", choices=("ansehen", "bauen", "testen", "uebernehmen"))
    parser.add_argument("datei", type=Path)
    parser.add_argument("name", nargs="?", help="Name im Spiel (nur uebernehmen)")
    parser.add_argument("--ordner", type=Path, default=Path(
        os.environ.get("APPDATA", "."), "Avorion", "ships", "generated"))
    parser.add_argument("--ansichten", nargs="+", choices=tuple(picture.VIEWS))
    parser.add_argument("--mitte", nargs=3, type=float, help="Bildmitte x y z im fertigen Schiff")
    parser.add_argument("--breite", type=float, help="Bildbreite in Metern, für Ausschnitte")
    args = parser.parse_args(argv)
    look = {"views": args.ansichten or tuple(picture.VIEWS), "middle": args.mitte,
            "width": args.breite}
    try:
        if args.befehl == "testen":
            return 0 if test([args.datei]) else 1
        if args.befehl == "uebernehmen":
            name = save_ship(read_ship(args.datei), args.ordner, args.name or args.datei.stem)
            print(f"Gespeichert: {args.ordner / name}.xml")
            return 0
        hull, settings, templates = load(args.datei)
        print(f"Hülle: {len(hull.blocks)} Blöcke")
        if len(hull.blocks) > _ROOM:
            print(f"Zu viele für ein volles Innenleben (gut sind bis {_ROOM}, "
                  f"das Spielschiff darf {MAX_BLOCKS} haben).")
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
    except (BuildError, ExportError, ValueError) as error:
        print(f"Fehler: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main(sys.argv[1:]))
