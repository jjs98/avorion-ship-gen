"""Measure block values, costs, system slots and ship values with the calibration server."""

import json
import math
import re
import statistics
from dataclasses import replace
from pathlib import Path

from avogen.game import DATA_DIR, WORK_DIR
from avogen.calibration.server import (
    GALAXY,
    CalibrationError,
    game_dir,
    run_probe,
)
from avogen.shipfile import Block, Ship, read_ship, ship_to_xml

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
# The stat each block type contributes; thrusterPower and gyroPower are summed over the axes
FIT_STATS = {
    "Engine": "thrust", "Thruster": "thrusterPower", "Gyro": "gyroPower",
    "InertiaDampener": "inertiaDampening", "ShieldGenerator": "shield",
    "Generator": "energyYield", "EnergyContainer": "storableEnergy", "CargoBay": "cargoHold",
    "Hangar": "hangarSpace", "TorpedoStorage": "torpedoSpace",
}
# every ship has these even without a block that provides them
BASE_STATS = ("energyYield", "storableEnergy")
# blocks of the check plans, not cubes: one block alone, and both as a two-block ship
CHECK_BLOCKS = (((0, 0, 0), (3, 5, 10)), ((3, 0, 0), (7, 4, 4)))
MAX_FIT_ERROR = 1e-4
GRID_CELLS = 343  # places for ships in the sector, see gridPosition in the sector script
# caveats for everyone who uses the measured values
NOTES = [
    "fits for thrusterPower and gyroPower hold the SUM over x/y/z, not a per-axis value",
    "the thruster split over the axes depends on block shape; the gyro axis depends on orientation",
    "turn rates (yaw, pitch, roll) have a floor of 0.2, max_velocity a floor of 7.5; "
    "do not fit floored points",
    "Framework resources are floor(0.75*V)+1 per block (V = block volume)",
]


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


def fit_box(edges: list[float], values: list[float], base: float = 0.0) -> tuple[float, float]:
    """Fit value = base + k * (edge - t)**3 to cubes; t is the wall thickness that does not count."""
    first, last = values[0] - base, values[-1] - base
    ratio = (last / first) ** (1 / 3)
    t = round((ratio * edges[0] - edges[-1]) / (ratio - 1), 6) + 0.0
    return first / (edges[0] - t) ** 3, t


def predict(sizes: list, k: float, t: float, base: float = 0.0) -> float:
    """Value of a ship with blocks of these sizes: the base once, the wall thickness per block."""
    return base + sum(k * (x - t) * (y - t) * (z - t) for x, y, z in sizes)


def socket_thresholds(samples: list[tuple[float, int]]) -> list[dict]:
    """Bracket the processing power needed for 2..15 sockets from (processingPower, sockets) pairs."""
    thresholds = []
    for sockets in range(2, 16):
        at = min((power for power, n in samples if n >= sockets), default=None)
        below = max((power for power, n in samples if n < sockets), default=None)
        thresholds.append({
            "sockets": sockets,
            "processing_power": at,
            "below": below,
            "bracket_width": None if at is None or below is None else at - below,
        })
    return thresholds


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
    """Write data/block_types.json, data/measurements.json and data/cubes.json."""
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
    checks = _check_plans(block_types)
    records = _probe(plans=cubes + checks)
    _check_errors(records)
    plans = {r["id"]: r for r in records if r["kind"] == "plan"}
    for cube in cubes:
        record = plans[cube.pop("id")]
        del cube["xml"]
        cube.update((k, record[k]) for k in ("money", "resources", "stats"))
    fits = _fit(cubes, checks, plans)

    ships = _ship_series()
    measured = measure_plans([{"id": s["id"], "xml": s.pop("xml")} for s in ships])
    for ship, record in zip(ships, measured):
        ship.update(record)

    thresholds = _sweep_sockets(block_types["ComputerCore"])

    _write_json(DATA_DIR / "block_types.json", block_types)
    _write_json(
        DATA_DIR / "measurements.json",
        {
            "game_version": _from_log(r"Avorion server (.+?) running on"),
            "conditions": _conditions(),
            "fits": fits,
            "socket_thresholds": {
                "note": (
                    "processing_power is the minimum processingPower measured to give that many "
                    "sockets; the real threshold lies in (below, processing_power], "
                    "bracket_width apart. Sockets depend on processingPower; the limit per "
                    "material from building knowledge is not included."
                ),
                "thresholds": thresholds,
            },
            "ships": ships,
        },
    )
    _write_records(DATA_DIR / "cubes.json", cubes)
    _print_summary(cubes, fits, ships, thresholds)


def _probe(types=(), plans=(), ships=(), scans=(), rays=(), **run_options) -> list[dict]:
    """Run the game once. scans are ships at which only the rays (origin, direction) are cast."""
    if len(ships) + len(scans) > GRID_CELLS:
        raise CalibrationError(f"At most {GRID_CELLS} ships per run, not {len(ships) + len(scans)}.")

    def entries(items):
        # Lua long brackets, so that neither XML nor ids need escaping
        return ",".join(
            f"{{id=[==[{i['id']}]==],xml=[==[{i['xml']}]==]{',details=true' if i.get('details') else ''}"
            f"{',drained=true' if i.get('drained') else ''}{',inspect=true' if i.get('inspect') else ''}"
            f"{',stores=true' if i.get('stores') else ''}}}"
            for i in items
        )

    names = ",".join(f"[==[{name}]==]" for name in types)
    lines = ",".join("{%s}" % ",".join(map(repr, (*origin, *direction))) for origin, direction in rays)
    return run_probe(
        f"return {{types={{{names}}},plans={{{entries(plans)}}},ships={{{entries(ships)}}},"
        f"scans={{{entries(scans)}}},rays={{{lines}}}}}",
        **run_options,
    )


def _check_errors(records: list[dict]) -> None:
    errors = [f"{r['id']}: {r['message']}" for r in records if r["kind"] == "error"]
    if errors:
        raise CalibrationError("Measurement failed:\n" + "\n".join(errors[:10]))


def _read_block_types() -> dict[str, int]:
    """Ask the game for the number of every documented and every measured block type."""
    documented = read_block_type_names(game_dir() / "Documentation" / "Enums.html")
    names = dict.fromkeys([*documented.get("BlockType", []), *documented.get("BlockType2", []), *CUBE_TYPES])
    records = _probe(types=names)
    block_types = {r["name"]: r["value"] for r in records if r["kind"] == "type"}
    for name in names:
        if name not in block_types:
            print(f"Warning: the game does not know block type {name}, left out.")
    return block_types


def _ship_series() -> list[dict]:
    """The game's tutorial ship in every material and several sizes."""
    template = read_ship(game_dir() / "data" / "plans" / "tutorialship.xml")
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


def _check_plans(block_types: dict[str, int]) -> list[dict]:
    """A single non-cubic block and a two-block ship per block type and material."""
    checks = []
    for name in CUBE_TYPES:
        if name not in block_types:
            continue
        for material in MATERIALS:
            for count in (1, 2):
                blocks = [
                    Block(
                        id=i, parent=i - 1, lower=lower, upper=upper, type=block_types[name],
                        material=material, look=1, up=3, color="ff808080",
                    )
                    for i, (lower, upper) in enumerate(CHECK_BLOCKS[:count])
                ]
                checks.append({
                    "id": f"check/{name}/{material}/{count}",
                    "type": name,
                    "material": material,
                    "sizes": [block.size for block in blocks],
                    "xml": ship_to_xml(Ship(blocks)),
                })
    return checks


def _stat(record: dict, stat: str) -> float:
    value = record["stats"][stat]
    return sum(value) if isinstance(value, list) else value


def _fit(cubes: list[dict], checks: list[dict], plans: dict) -> list[dict]:
    """Fit value = base + k * (x - t)(y - t)(z - t) per block type, material and stat.

    max_error is the largest relative deviation over the cubes and the check plans.
    """
    by_key = {(c["type"], c["material"], c["edge"]): c for c in cubes}
    fits = []
    for name, material in dict.fromkeys((c["type"], c["material"]) for c in cubes):
        for stat in filter(None, (FIT_STATS.get(name), "processingPower")):
            base = _stat(by_key["Hull", material, EDGES[0]], stat) if stat in BASE_STATS else 0
            values = [_stat(by_key[name, material, edge], stat) for edge in EDGES]
            if values[0] <= base:
                continue  # the block does not provide this stat
            k, t = fit_box(EDGES, values, base)
            samples = [([(edge,) * 3], value) for edge, value in zip(EDGES, values)]
            samples += [
                (check["sizes"], _stat(plans[check["id"]], stat))
                for check in checks
                if (check["type"], check["material"]) == (name, material)
            ]
            max_error = max(
                abs(predict(sizes, k, t, base) - value) / (value - base) for sizes, value in samples
            )
            fits.append({
                "type": name, "material": material, "stat": stat,
                "k": k, "t": t, "base": base, "max_error": max_error,
            })
    return fits


def _sweep_sockets(core_type: int) -> list[dict]:
    """Measure computer core cubes and narrow down where each further socket starts."""
    samples = {}  # volume -> (processingPower, sockets)

    def measure_volumes(volumes):
        cubes = [
            {"id": str(i), "xml": ship_to_xml(cube_probe(core_type, 0, volume ** (1 / 3)))}
            for i, volume in enumerate(volumes)
        ]
        for volume, record in zip(volumes, measure_plans(cubes)):
            if record["sockets"] is None:
                raise CalibrationError("The number of sockets cannot be read.")
            samples[volume] = (record["stats"]["processingPower"], record["sockets"])

    measure_volumes([1.12**i for i in range(90)])
    for _ in range(2):
        volume_of = {power: volume for volume, (power, _) in samples.items()}
        finer = set()
        for threshold in socket_thresholds(list(samples.values())):
            if threshold["bracket_width"] is not None:
                low, high = volume_of[threshold["below"]], volume_of[threshold["processing_power"]]
                finer.update(low * (high / low) ** (i / 12) for i in range(1, 12))
        measure_volumes(sorted(finer))
    return socket_thresholds(list(samples.values()))


def _from_log(pattern: str) -> str:
    for log in (WORK_DIR / GALAXY).glob("serverlog*.txt"):
        found = re.search(pattern, log.read_text(errors="replace"))
        if found:
            return found[1]
    raise CalibrationError(f"Missing in the server log: {pattern}")


def _conditions() -> dict:
    """What the measured values depend on."""
    return {
        "crew": "ships carry their ideal crew; without crew speed and acceleration are far lower",
        "faction": "ships belong to an AI faction, player ships are unverified",
        "difficulty": _from_log(r"difficulty: (\w+)"),
        "mods": "only the calibration mod",
        "units": "game units, unverified in the game's UI: max_velocity, acceleration, "
                 "yaw, pitch, roll (assumed rad/s)",
        "notes": NOTES,
    }


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")


def _write_records(path: Path, records: list[dict]) -> None:
    """One record a line, which keeps the file below 256 KiB."""
    lines = ",\n".join(json.dumps(record, separators=(",", ":")) for record in records)
    path.write_text(f"[\n{lines}\n]\n", encoding="utf-8", newline="\n")


def _print_summary(cubes: list[dict], fits: list[dict], ships: list[dict], thresholds: list[dict]) -> None:
    print("Volume exponent per block type and value (smallest to largest over the materials),")
    print("without the base value of the ship, and over the inner volume for wall thickness t:")
    hull = {(c["material"], c["edge"]): c for c in cubes if c["type"] == "Hull"}
    walls = {(f["type"], f["stat"], f["material"]): f["t"] for f in fits}
    series = {}
    for cube in cubes:
        values = {"money": cube["money"], "resources": sum(cube["resources"]), **cube["stats"]}
        for stat, value in values.items():
            if isinstance(value, list):
                value = sum(value) if stat in FIT_STATS.values() else math.hypot(*value)
            if stat in BASE_STATS:
                value -= _stat(hull[cube["material"], cube["edge"]], stat)
            series.setdefault((cube["type"], stat), {}).setdefault(cube["material"], []).append(value)
    for (name, stat), by_material in series.items():
        # a logarithm needs positive values; stats a block does not have are 0
        exponents = [
            volume_exponent([edge - walls.get((name, stat, material), 0) for edge in EDGES], values)
            for material, values in by_material.items()
            if all(v is not None and v > 0 for v in values)
        ]
        if exponents:
            print(f"  {name:20} {stat:20} {min(exponents):6.3f} {max(exponents):6.3f}")

    print("Formula: base value + k * (x - t)(y - t)(z - t) per block (k per material, largest error):")
    for name, stat in dict.fromkeys((f["type"], f["stat"]) for f in fits):
        group = [f for f in fits if (f["type"], f["stat"]) == (name, stat)]
        factors = ", ".join(f"{f['k']:.6g}" for f in group)
        walls_text = "/".join(sorted({f"{f['t']:g}" for f in group}))
        error = max(f["max_error"] for f in group)
        print(f"  {name:20} {stat:18} t={walls_text:5} k={factors} error={error:.1e}")
        if error > MAX_FIT_ERROR:
            print(f"Warning: the formula for {name} {stat} does not fit the measurements.")

    print("Sockets from processingPower on (width of the bracket):")
    for entry in thresholds:
        print(f"  {entry['sockets']:2}: {entry['processing_power']} ({entry['bracket_width']})")

    print("Highest number of sockets per material (measured / spec):")
    for material, expected in zip(MATERIALS, SPEC_SOCKETS):
        sockets = [s["sockets"] for s in ships if s["material"] == material and s["sockets"] is not None]
        print(f"  {material}: {max(sockets, default=None)} / {expected}")

    missing = [f"{s['id']} {name}" for s in ships for name in SHIP_VALUES if s[name] is None]
    if missing:
        print(f"Unreadable values ({len(missing)}): {', '.join(missing[:10])}")


if __name__ == "__main__":
    measure()
