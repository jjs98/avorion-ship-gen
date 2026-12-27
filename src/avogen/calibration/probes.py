"""Measure block values, costs, system slots and ship values with the calibration server."""

import json
import math
import re
import statistics
from dataclasses import replace
from pathlib import Path

from avogen.calibration.server import (
    GALAXY,
    GAME_DIR,
    REPO_DIR,
    WORK_DIR,
    CalibrationError,
    run_probe,
)
from avogen.shipfile import Block, Ship, read_ship, ship_to_xml

DATA_DIR = REPO_DIR / "data"
CUBE_TYPES = (
    "Hull", "Armor", "Engine", "Thruster", "CargoBay", "Quarters", "Generator",
    "EnergyContainer", "ShieldGenerator", "ComputerCore", "Hangar", "Framework", "Gyro",
    "InertiaDampener", "TorpedoLauncher", "TorpedoStorage", "IntegrityGenerator",
)
MATERIALS = range(7)
EDGES = (2.0, 4.0, 8.0)
SCALES = (1, 2, 4, 8)
SHIP_VALUES = ("sockets", "max_velocity", "acceleration", "yaw", "pitch", "roll")
SPEC_SOCKETS = (4, 5, 6, 8, 10, 12, 15)


def read_block_type_names(enums_html: Path) -> dict[str, list[str]]:
    """Return the names of the enums BlockType and BlockType2 from the API documentation."""
    html = enums_html.read_text(encoding="utf-8", errors="replace")
    sections = re.findall(r"enum (BlockType2?)\b(.*?)(?=enum |</div>|\Z)", html, re.DOTALL)
    return {name: re.findall(r">\s*(\w+)\s*<", body) for name, body in sections}


def cube_probe(type_id: int, material: int, edge: float) -> Ship:
    """A ship made of a single cube."""
    half = edge / 2
    block = Block(
        id=0, parent=-1, lower=(-half,) * 3, upper=(half,) * 3,
        type=type_id, material=material, look=1, up=3, color="ff808080",
    )
    return Ship([block])


def volume_exponent(edges: list[float], values: list[float]) -> float:
    """Slope of log(value) over log(volume) of cubes with the given edge lengths."""
    volumes = [math.log(edge**3) for edge in edges]
    return statistics.linear_regression(volumes, [math.log(v) for v in values]).slope


def measure_plans(plans: list[dict]) -> list[dict]:
    """Measure ships given as {"id", "xml"}: costs, plan stats and the values of the flying ship.

    Returns one record per entry in input order; a value the game does not give is None.
    """
    records = _probe(plans=plans, ships=plans)
    _check_errors(records)
    by_id = {entry["id"]: dict.fromkeys(SHIP_VALUES) for entry in plans}
    for record in records:
        if record["kind"] in ("plan", "ship"):
            by_id[record["id"]].update((k, v) for k, v in record.items() if k != "kind")
    return [by_id[entry["id"]] for entry in plans]


def measure() -> None:
    """Write data/block_types.json and data/measurements.json."""
    block_types = _read_block_types()
    cubes = [
        {"type": name, "material": material, "edge": edge}
        for name in CUBE_TYPES
        if name in block_types
        for material in MATERIALS
        for edge in EDGES
    ]
    for cube in cubes:
        ship = cube_probe(block_types[cube["type"]], cube["material"], cube["edge"])
        cube["xml"] = ship_to_xml(ship)
        cube["id"] = f"{cube['type']}/{cube['material']}/{cube['edge']:g}"
    cube_records = _probe(plans=cubes)
    _check_errors(cube_records)
    plans = {r["id"]: r for r in cube_records if r["kind"] == "plan"}
    for cube in cubes:
        record = plans[cube.pop("id")]
        del cube["xml"]
        cube.update((k, record[k]) for k in ("money", "resources", "stats"))

    ships = _ship_series()
    measured = measure_plans([{"id": s["id"], "xml": s.pop("xml")} for s in ships])
    for ship, record in zip(ships, measured):
        ship.update(record)

    _write_json(DATA_DIR / "block_types.json", block_types)
    _write_json(
        DATA_DIR / "measurements.json",
        {"game_version": _game_version(), "cubes": cubes, "ships": ships},
    )
    _print_summary(cubes, ships)


def _probe(types=(), plans=(), ships=()) -> list[dict]:
    def entries(items):
        # Lua long brackets, so that neither XML nor ids need escaping
        return ",".join(f"{{id=[==[{i['id']}]==],xml=[==[{i['xml']}]==]}}" for i in items)

    names = ",".join(f"[==[{name}]==]" for name in types)
    return run_probe(f"return {{types={{{names}}},plans={{{entries(plans)}}},ships={{{entries(ships)}}}}}")


def _check_errors(records: list[dict]) -> None:
    errors = [f"{r['id']}: {r['message']}" for r in records if r["kind"] == "error"]
    if errors:
        raise CalibrationError("Messung fehlgeschlagen:\n" + "\n".join(errors[:10]))


def _read_block_types() -> dict[str, int]:
    """Ask the game for the number of every documented and every measured block type."""
    documented = read_block_type_names(GAME_DIR / "Documentation" / "Enums.html")
    names = dict.fromkeys([*documented.get("BlockType", []), *documented.get("BlockType2", []), *CUBE_TYPES])
    records = _probe(types=names)
    block_types = {r["name"]: r["value"] for r in records if r["kind"] == "type"}
    for name in names:
        if name not in block_types:
            print(f"Warnung: Blocktyp {name} kennt das Spiel nicht, wird ausgelassen.")
    return block_types


def _ship_series() -> list[dict]:
    """The game's tutorial ship in every material and several sizes."""
    template = read_ship(GAME_DIR / "data" / "plans" / "tutorialship.xml")
    series = []
    for material in MATERIALS:
        for scale in SCALES:
            blocks = [
                replace(
                    block,
                    material=material,
                    lower=tuple(c * scale for c in block.lower),
                    upper=tuple(c * scale for c in block.upper),
                )
                for block in template.blocks
            ]
            xml = ship_to_xml(replace(template, blocks=blocks))
            series.append(
                {"id": f"tutorialship/{material}/{scale}", "material": material, "scale": scale, "xml": xml}
            )
    return series


def _game_version() -> str:
    for log in (WORK_DIR / GALAXY).glob("serverlog*.txt"):
        found = re.search(r"Avorion server (.+?) running on", log.read_text(errors="replace"))
        if found:
            return found[1]
    raise CalibrationError("Spielversion steht nicht im Serverprotokoll.")


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")


def _print_summary(cubes: list[dict], ships: list[dict]) -> None:
    print("Volumen-Exponent je Blocktyp und Wert (kleinster bis größter Wert über die Materialien):")
    series = {}
    for cube in cubes:
        values = {"money": cube["money"], "resources": sum(cube["resources"]), **cube["stats"]}
        for stat, value in values.items():
            if isinstance(value, list):
                value = math.hypot(*value)
            series.setdefault((cube["type"], stat), {}).setdefault(cube["material"], []).append(value)
    for (name, stat), by_material in series.items():
        # a logarithm needs positive values; stats a block does not have are 0
        exponents = [
            volume_exponent(EDGES, values)
            for values in by_material.values()
            if all(v is not None and v > 0 for v in values)
        ]
        if exponents:
            print(f"  {name:20} {stat:20} {min(exponents):6.3f} {max(exponents):6.3f}")

    print("Höchste Slotzahl je Material (gemessen / Spec):")
    for material, expected in zip(MATERIALS, SPEC_SOCKETS):
        sockets = [s["sockets"] for s in ships if s["material"] == material and s["sockets"] is not None]
        print(f"  {material}: {max(sockets, default=None)} / {expected}")

    missing = [f"{s['id']} {name}" for s in ships for name in SHIP_VALUES if s[name] is None]
    if missing:
        print(f"Nicht lesbare Werte ({len(missing)}): {', '.join(missing[:10])}")


if __name__ == "__main__":
    measure()
