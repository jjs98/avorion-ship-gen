"""Second round of block measurements: what the first round assumed without measuring it.

collect() runs the game and keeps the raw records under .work; write() adds the findings to
data/components.json without changing what is there.
"""

import itertools
import json
import math

from avogen.calibration import components, probes
from avogen.calibration.server import WORK_DIR
from avogen.interior import values
from avogen.shipfile import ship_to_xml

RAW_FILE = WORK_DIR / "component-checks-raw.json"
ORIENTATIONS = tuple(
    (look, up) for look, up in itertools.product(range(6), repeat=2) if look // 2 != up // 2
)
# generator output as a share of the consumption at rest, per kind of ship
ENERGY_SHARES = {
    "thrusters": (0.1, 0.5, 0.9, 1.02, 1.2),
    "mixed": (0.25, 0.5, 0.75, 0.9, 1.02, 1.5),
    "engine": (1.02, 1.2),
}


def _data() -> dict:
    return json.loads(components.OUTPUT.read_text(encoding="utf-8"))


def _energy_ship(kind: str, height: float) -> list:
    """A ship whose generator has the given height; 0 leaves the generator out."""
    if kind == "thrusters":
        blocks = [
            ["Hull", 1, [0, 0, 0], [8, 8, 8]],
            ["Thruster", 1, [0, 0, 16], [12, 12, 12]],
            ["Thruster", 1, [0, 0, -16], [12, 12, 12]],
        ]
    elif kind == "engine":
        blocks = [
            ["Hull", 3, [0, 0, 0], [8, 8, 8]],
            ["Engine", 3, [0, 0, -12], [16, 16, 16]],
            ["Thruster", 3, [0, 0, 8], [4, 4, 4]],
        ]
    else:
        blocks = [
            ["Hull", 3, [0, 0, 0], [8, 8, 8]],
            ["Engine", 3, [0, 0, -8], [8, 8, 8]],
            ["Thruster", 3, [0, 0, 8], [8, 8, 8]],
            ["Thruster", 3, [0, 0, -16], [8, 8, 8]],
            ["Gyro", 3, [0, 8, 0], [4, 4, 4], 3, 1],
            ["InertiaDampener", 0, [0, -8, 0], [6, 6, 6]],
            ["ShieldGenerator", 3, [8, 0, 0], [8, 8, 8]],
            ["Quarters", 3, [-8, 0, 0], [8, 8, 8]],
            ["IntegrityGenerator", 3, [0, 0, 16], [8, 8, 8]],
            ["HyperspaceCore", 3, [16, 0, 0], [6, 6, 6]],
            ["ComputerCore", 3, [-16, 0, 0], [8, 8, 8]],
        ]
    if height:
        material = 1 if kind == "thrusters" else 3
        blocks.append(["Generator", material, [0, 24, 0], [16, height, 16]])
    return blocks


def energy_ships(data: dict) -> dict[str, list]:
    ships = {}
    for kind, shares in ENERGY_SHARES.items():
        need = components.predict_ship(_energy_ship(kind, 0), data)["energy_required"]
        generator = _energy_ship(kind, 1)[-1]
        per_height = data["components"]["Generator"]["k"][str(generator[1])] * 16 * 16
        for share in shares:
            height = (share * need - data["base"]["energy_produced"]) / per_height
            ships[f"energy/{kind}/{share}"] = _energy_ship(kind, round(height, 4))
    return ships


def orientation_ships() -> dict[str, list]:
    """A flat engine and two flat thrusters, turned all 24 ways inside the same boxes."""
    return {
        f"turned/{look}/{up}": [
            ["Hull", 1, [0, 0, 0], [8, 8, 8]],
            ["Engine", 1, [0, 0, -10], [4, 6, 8], look, up],
            ["Thruster", 1, [12, 0, 16], [2, 4, 8], look, up],
            ["Thruster", 1, [-12, 0, -16], [2, 4, 8], look, up],
        ]
        for look, up in ORIENTATIONS
    }


def place_ships(core_materials: list[int]) -> dict[str, list]:
    """Several small blocks with places, and hyperspace cores of different materials."""
    hull = ["Hull", 1, [0, 0, 0], [4, 4, 4]]
    groups = {
        "quarters-5": ("Quarters", 1, [2, 2, 2], 5),
        "quarters-8": ("Quarters", 1, [1, 1, 1.5], 8),
        "academy-4": ("Academy", 3, [2, 2, 4], 4),
        "academy-7": ("Academy", 3, [2, 2, 2], 7),
        "cloning-5": ("CloningPod", 4, [2, 2, 2], 5),
    }
    ships = {
        f"places/{key}": [hull, *([name, material, [4 + 3 * i, 0, 0], size] for i in range(count))]
        for key, (name, material, size, count) in groups.items()
    }
    low, high = core_materials[0], core_materials[-1]
    mixes = {
        "low-high": [(low, 8), (high, 8)],
        "high-low": [(high, 8), (low, 8)],
        "low-smallhigh": [(low, 8), (high, 4)],
        "smalllow-high": [(low, 4), (high, 8)],
        "middle": [(core_materials[1], 8), (core_materials[2], 8)],
        "three": [(low, 8), (core_materials[1], 8), (high, 8)],
    }
    for key, cores in mixes.items():
        ships[f"jump/{key}"] = [
            ["HyperspaceCore", material, [10 * i, 0, 0], [edge] * 3]
            for i, (material, edge) in enumerate(cores)
        ]
    return ships


def door_ships() -> dict[str, list]:
    """A hangar with its back covered and something in front of the front exit."""
    hangar = ["Hangar", 3, [0, 0, 0], [8, 8, 8]]
    back = ["Hull", 3, [0, 0, -4.5], [8, 8, 1]]
    plates = {
        "nothing": [],
        "corner": [([3, 3, 4.5], [2, 2, 1])],
        "quarter": [([2, 2, 4.5], [4, 4, 1])],
        "middle": [([0, 0, 4.5], [2, 2, 1])],
        "beside": [([6, 0, 4.5], [4, 8, 1])],
        "gap-4": [([0, 0, 8.5], [8, 8, 1])],
        "gap-40": [([0, 0, 44.5], [8, 8, 1])],
    }
    return {
        f"door/{key}": [hangar, back, *(["Hull", 3, centre, size] for centre, size in found)]
        for key, found in plates.items()
    }


def slanted_ship() -> list:
    """Thrusters and a gyro on a hull with large slanted armor far from the centre."""
    return [
        ["Hull", 3, [0, 0, 0], [12, 8, 40]],
        ["EdgeArmor", 3, [0, 0, 28], [12, 8, 16], 1, 3],
        ["CornerArmor", 3, [11, 0, 12], [10, 8, 16], 3, 5],
        ["OuterCornerArmor", 3, [-11, 0, 12], [10, 8, 16], 0, 3],
        ["InnerCornerArmor", 3, [0, 9, -12], [12, 10, 12], 4, 2],
        ["TwistedCorner1Armor", 3, [11, 0, -12], [10, 8, 16], 1, 3],
        ["FlatCornerArmor", 3, [-11, 0, -12], [10, 8, 16], 3, 5],
        ["Engine", 3, [0, 0, -24], [8, 8, 8]],
        ["Generator", 3, [0, -8, 0], [8, 8, 8]],
        ["Thruster", 3, [0, 8, 14], [6, 6, 6]],
        ["Thruster", 3, [0, -8, -14], [6, 6, 6]],
        ["Gyro", 3, [0, 6, 4], [3, 3, 3], 1, 3],
    ]


def large_ship() -> list:
    """About 150 units long with every component."""
    pair = lambda name, material, x, y, z, size, *turn: [
        [name, material, [side * x, y, z], size, *turn] for side in (1, -1)
    ]
    return [
        ["Hull", 3, [0, 0, 0], [20, 16, 90]],
        *pair("Engine", 3, 7, 0, -60, [12, 14, 20]),
        ["Generator", 3, [0, 18, -20], [20, 20, 36]],
        ["EnergyContainer", 3, [0, 14, 8], [16, 12, 14]],
        ["Quarters", 3, [0, -16, -10], [18, 16, 30]],
        ["CargoBay", 3, [18, 0, -10], [16, 14, 30]],
        ["ShieldGenerator", 3, [-18, 0, -10], [14, 12, 16]],
        ["ComputerCore", 3, [-16, 0, 6], [10, 10, 12]],
        ["HyperspaceCore", 3, [0, 13, 24], [10, 10, 12]],
        ["IntegrityGenerator", 3, [0, -12, 14], [6, 6, 8]],
        ["InertiaDampener", 0, [0, -13, 26], [8, 8, 8]],
        ["Hangar", 3, [20, 0, 18], [20, 14, 24]],
        ["Academy", 3, [-16, 0, 20], [10, 10, 12]],
        ["CloningPod", 4, [-16, 0, 34], [10, 8, 12]],
        ["Transporter", 4, [0, 11, 36], [6, 6, 6]],
        ["Assembly", 3, [0, -12, 36], [8, 6, 8]],
        ["TurretBase", 3, [0, 10, 44], [4, 3, 4]],
        ["TorpedoStorage", 3, [13, 0, 38], [6, 8, 12]],
        ["TorpedoLauncher", 3, [13, 0, 50], [6, 6, 10]],
        *pair("Thruster", 3, 13, -10, 44, [6, 6, 10]),
        *pair("DirectionalThruster", 3, 6, 0, 54, [8, 8, 8], 1, 3),
        ["DirectionalThruster", 3, [0, 13, -52], [8, 8, 8], 3, 5],
        ["Gyro", 3, [0, -12, -36], [8, 8, 8], 3, 1],
        ["Armor", 3, [0, 0, 62], [20, 16, 8]],
        ["EdgeArmor", 3, [0, 0, 73], [20, 16, 14], 1, 3],
        *pair("Armor", 3, 11, 0, -40, [2, 16, 16]),
    ]


def _run(block_types: dict, ships: dict[str, list], drained=False) -> dict[str, dict]:
    entries = [
        {"id": key, "xml": ship_to_xml(components.make_ship(block_types, specs)),
         "details": True, "drained": drained}
        for key, specs in ships.items()
    ]
    records = probes._probe(plans=entries, ships=entries, timeout_s=90)
    probes._check_errors(records)
    result = {key: {"specs": specs} for key, specs in ships.items()}
    for record in records:
        if record["kind"] in ("plan", "ship"):
            result[record.pop("id")].update((k, v) for k, v in record.items() if k != "kind")
        elif record["kind"] == "drained":
            result[record.pop("id")]["drained"] = {k: v for k, v in record.items() if k != "kind"}
    return result


PLACES = {"Quarters": "crew_places", "Academy": "academy_places", "CloningPod": "cloning_places"}
# blocks whose values grow with the box, although the game reports a smaller volume
FULL_VOLUME = ("Hangar",)
UNKNOWN = [
    ("Which way an engine or thruster pushes", "no value changes with look/up; only the drawing "
     "of the exhaust could differ, which a server does not show"),
    ("Energy used by boosting", "the AI ships of a server never drew more than at rest; the boost "
     "flag stayed on only on ships whose generator had left energy in the storage"),
    ("Order in which consumers are starved", "only the three ship mixes under energy.ladder"),
    ("Shield recharge", "the shield did not refill within the measured seconds, with or without energy"),
    ("Flight itself", "AI ships on the server reach their top speed at once; only the ship's "
     "values were read, not a flight"),
    ("Hangar exits", "anything behind a face in exit direction gave no start position, but a plate "
     "beside the face led to one on a side face; one random sample per case"),
]


def jump_range(cores: list, single: dict) -> float:
    """Range of (material, volume) cores; single holds a and b of a + b ln(volume) per material."""
    b = next(iter(single.values()))["b"]
    return b * math.log(sum(volume * math.exp(single[str(m)]["a"] / b) for m, volume in cores))


def in_field(block: list, generator: list, half_extent_per_edge: float) -> bool:
    """Whether any part of the block reaches into the box around the integrity generator."""
    return all(
        abs(block[2][a] - generator[2][a])
        < half_extent_per_edge * generator[3][a] + block[3][a] / 2
        for a in range(3)
    )


def game_values(blocks: list, data: dict) -> dict[str, float]:
    """Predicted values of [name, material, centre, size, (look, up)] blocks, as measured here.

    Every shape counts as a box of its volume factor standing at the box centre, hangars count
    their full volume, and places are rounded once per ship.
    """
    block_types = json.loads((probes.DATA_DIR / "block_types.json").read_text(encoding="utf-8"))
    ship = components.make_ship(block_types, [[*spec] for spec in blocks])
    parts = []
    for block in ship.blocks:
        part = values.part_of(block, data)[0]
        part.centre = tuple((low + high) / 2 for low, high in zip(block.lower, block.upper))
        part.spread = tuple(edge**2 / 12 for edge in block.size)
        if part.name in FULL_VOLUME:
            part.volume = math.prod(block.size)
        parts.append(part)
    found = values.compute(parts, data)

    for name, key in PLACES.items():
        entry = data["components"][name]
        sizes = [part.volume for part in parts if part.name == name]
        total = math.floor(sum(sizes) / entry["volume_per_unit"] + 1e-9)
        per_block = sum(math.floor(size / entry["volume_per_unit"] + 1e-9) for size in sizes)
        found[key] = total + (data["base"]["crew_places"] if name == "Quarters" else 0)
        found["energy_required"] += entry.get("energy_per_place", 0) * (total - per_block)

    cores = [(int(p.material), p.volume) for p in parts if p.name == "HyperspaceCore"]
    hyperspace = data["formulas"]["hyperspace"]
    found["jump_range"] = jump_range(cores, hyperspace["range"]) if cores else hyperspace["without_core"]
    return found


def _measured(record: dict) -> dict[str, float]:
    craft = record["craft"]
    return {
        **components._measured_ship(record),
        "academy_places": craft["AcademyCapacity"], "cloning_places": craft["CloningCapacity"],
        "sockets": craft["SubsystemSockets"], "torpedoes": craft["TorpedoSpace"],
        "jump_range": craft["HyperspaceRange"],
    }


def _check(name: str, record: dict, data: dict) -> dict:
    blocks = record["specs"]
    check = {"name": name, "blocks": blocks, "measured": _measured(record)}
    generators = [b for b in blocks if b[0] == "IntegrityGenerator"]
    if generators:
        reach = data["formulas"]["integrity_field"]["half_extent_per_edge"]
        check["protected"] = sorted(record["protected"])
        check["protected_predicted"] = [
            i for i, block in enumerate(blocks) if any(in_field(block, g, reach) for g in generators)
        ]
    return check


def _orientation(records: dict) -> dict:
    def seen(record):
        stats, craft = record["stats"], record["craft"]
        return [stats["thrust"], stats["thrusterPower"]] + [craft[name] for name in (
            "MainThrust", "BrakeThrust", "MaxVelocity", "YawSpeed", "PitchSpeed", "RollSpeed")]

    turned = {key: seen(r) for key, r in records.items() if key.startswith("turned/")}
    reference = turned["turned/1/3"]
    return {
        "orientations": len(turned),
        "differing": sorted(key for key, found in turned.items() if found != reference),
    }


def _ladder(records: dict, data: dict) -> list[dict]:
    """Each value of a ship short of energy as a share of its value with enough energy."""
    ladder = []
    for key, record in records.items():
        if not key.startswith("energy/"):
            continue
        _, ship, share = key.split("/")
        full, craft = game_values(record["specs"], data), record["drained"]["craft"]
        of = lambda name, value: round(craft[value] / full[name], 3) if full[name] else None
        ladder.append({
            "ship": ship, "share": float(share), "thrust": of("acceleration", "MainThrust"),
            "yaw": of("yaw", "YawSpeed"), "pitch": of("pitch", "PitchSpeed"),
            "brake": of("brake", "BrakeThrust"), "shield_capacity": of("shield", "Shield"),
            "jump_range": of("jump_range", "HyperspaceRange"),
            "boost_stays_on": bool(record["drained"].get("engine_boost")),
        })
    return ladder


def evaluate(raw: dict, data: dict) -> dict:
    """The content of the key round_2 of data/components.json."""
    records = raw["records"]
    return {
        "orientation": _orientation(records),
        "rules": {
            "shaped_blocks": "a box of volume * volume_factor at the box centre, for mass, centre "
                             "of mass and inertia; no real geometry",
            "places": "floor(total volume / volume_per_unit) per ship, not per block",
            "mixed_hyperspace_cores": "range = b * ln(sum of volume * exp(a_material / b))",
            "full_volume": "Hangar values, cost and crew go with the box volume (volume factor 1)",
            "integrity_field": "a block is protected if any part of it reaches into the box",
        },
        "places": {
            key.split("/")[1]: {
                "crew_places": r["quarters"], "academy": r["craft"]["AcademyCapacity"],
                "cloning": r["craft"]["CloningCapacity"],
            }
            for key, r in records.items() if key.startswith("places/")
        },
        "hangar_exit_with_back_covered": {
            key.split("/")[1]: "hangar_start" in r for key, r in records.items() if key.startswith("door/")
        },
        "energy": {
            "rule": "generator output >= sum of energy_required of all blocks (thrusters included, "
                    "engines 0): no value was lower then; engine energy_drain need not be covered",
            "ladder": _ladder(records, data),
        },
        "checks": [_check(name, records[name], data) for name in ("check/slanted", "check/large")],
        "unknown": [{"what": what, "reason": reason} for what, reason in UNKNOWN],
    }


def write() -> None:
    """Add the findings to data/components.json; everything else in it stays."""
    data = _data()
    data["round_2"] = evaluate(json.loads(RAW_FILE.read_text(encoding="utf-8")), data)
    probes._write_json(components.OUTPUT, data)


def collect() -> None:
    """Run the game twice and write the raw records to RAW_FILE."""
    block_types = json.loads((probes.DATA_DIR / "block_types.json").read_text(encoding="utf-8"))
    data = _data()
    records = _run(block_types, {
        **orientation_ships(),
        **place_ships(data["components"]["HyperspaceCore"]["materials"]),
        **door_ships(),
        "check/slanted": slanted_ship(),
        "check/large": large_ship(),
    })
    records.update(_run(block_types, energy_ships(data), drained=True))
    probes._write_json(RAW_FILE, {"records": records})
    print(f"{len(records)} Schiffe gemessen, Rohdaten: {RAW_FILE}")


if __name__ == "__main__":
    collect()
    write()
