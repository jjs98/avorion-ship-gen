"""Measure what the interior needs to know about functional blocks and flight values.

collect() runs the game and keeps the raw records under .work; evaluate() turns them into
data/components.json.
"""

import itertools
import json
import math
import statistics

import numpy as np
from scipy.optimize import least_squares

from avogen.blockshapes import SHAPES_FILE
from avogen.calibration import probes
from avogen.calibration.server import WORK_DIR, CalibrationError
from avogen.shipfile import Block, Ship, ship_to_xml

RAW_FILE = WORK_DIR / "components-raw.json"
COMPONENTS = (
    "Hull", "Armor", "Engine", "Thruster", "DirectionalThruster", "Gyro", "InertiaDampener",
    "Generator", "EnergyContainer", "Quarters", "CargoBay", "ShieldGenerator", "IntegrityGenerator",
    "ComputerCore", "HyperspaceCore", "TorpedoLauncher", "TorpedoStorage", "Hangar", "Academy",
    "CloningPod", "Transporter", "Assembly", "TurretBase",
)
ARMOR_SHAPES = (
    "Armor", "EdgeArmor", "CornerArmor", "InnerCornerArmor", "OuterCornerArmor",
    "TwistedCorner1Armor", "TwistedCorner2Armor", "FlatCornerArmor",
)
EDGES = (4, 8, 16, 32)
OUTPUT = probes.DATA_DIR / "components.json"
# the block stat each component contributes: value = base + k * (x - t)(y - t)(z - t)
BOX_STATS = {
    "Engine": "thrust", "Thruster": "thrusterPower", "DirectionalThruster": "thrusterPower",
    "Gyro": "gyroPower", "InertiaDampener": "inertiaDampening", "Generator": "energyYield",
    "EnergyContainer": "storableEnergy", "CargoBay": "cargoHold", "ShieldGenerator": "shield",
    "ComputerCore": "processingPower", "Hangar": "hangarSpace", "TorpedoStorage": "torpedoSpace",
}
# stats the game counts in whole units: floor(volume / volume per unit)
COUNT_STATS = {
    "Quarters": ("places", "CrewCapacities"),
    "Academy": ("academyPlaces", "AcademyCapacity"),
    "CloningPod": ("cloningPlaces", "CloningCapacity"),
    "Assembly": ("productionCapacity", "ProductionCapacity"),
}
BASE = {"crew_places": 4, "energy_produced": 5e8, "energy_stored": 2e10}
# their energy is used per place, not per volume
PLACE_ENERGY = ("Academy", "CloningPod")
UNITS = (
    "values of the game's ship overview: max_velocity in m/s, acceleration and brake in m/s^2, "
    "yaw, pitch and roll in rad/s, energy in W and J; lengths in block units; mass as the game shows it"
)
NOTES = [
    "materials: the game keeps the block in BlockPlan:forceMaterial; else it cannot be built",
    "density, durability, money, resources, processing_power, energy_* are per block volume "
    "(times the volume factor for slanted armor)",
    "resources are all in the block's own material",
    "crew is volume per crew member; the ship needs max(1, ceil(sum of volume / value)) "
    "per profession; 0: the block needs nobody",
    "energy_required is what the ship overview shows at rest, energy_drain the plan's total drain, "
    "which includes engines under thrust",
    "Academy and CloningPod use energy_per_place * places instead of energy_required * volume",
    "a generator that does not cover the consumption lets turn rates collapse (threshold unknown)",
]
ORIENTATIONS = {
    "Engine": "look/up change neither thrust nor any ship value",
    "Thruster": "look/up irrelevant; force per axis = k*V * (1/edge_axis) / sum(1/edges)",
    "DirectionalThruster": "all force k*V on the axis of look (look//2: 0 x, 1 y, 2 z), both ways",
    "Gyro": "turns only about the axis of look (look//2: x pitch, y yaw, z roll); position irrelevant",
    "Hangar": "exits on the two faces of the axis cross(look, up); default look=1 up=3: front and back",
}
EXPOSED = {
    "Engine": "none for the game's values: a fully covered engine keeps its thrust",
    "Thruster": "none for the game's values: a fully covered thruster keeps its force",
    "Hangar": "one of the two exit faces (see orientation) must be free, else no fighter can start",
    "TorpedoLauncher": "unknown; the game text asks for 'accessible' launchers",
}
UNKNOWN = [
    ("Transporter range", "the ship reports 0 without the transporter software subsystem"),
    ("TorpedoLauncher: active shafts and blocked muzzle",
     "the script API shows ten shafts for every ship and no 'obstructed' state; launcher size "
     "and covering it changed nothing"),
    ("TurretBase slots", "the block adds no value; turret slots come from system upgrades"),
    ("Engine exhaust blocked in the game client", "only server values were measured"),
    ("Energy shortage", "turn rates collapse under a large deficit; no threshold or formula measured"),
    ("Player ships", "measured on ships of an AI faction with their ideal crew, difficulty Veteran"),
    ("Sockets per material", "the material limit is the player's building knowledge, not measured"),
    ("Academy and cloning duration", "only the number of places is readable"),
    ("Integrity field for large blocks", "measured with 0.25 blocks; how much of a block must be inside is unknown"),
    ("Torpedo launcher storage", "shaft storage did not scale with the launcher volume"),
]


def block(type_id, material, centre, size, look=1, up=3, index=0, parent=-1) -> Block:
    return Block(
        id=index, parent=parent,
        lower=tuple(c - s / 2 for c, s in zip(centre, size)),
        upper=tuple(c + s / 2 for c, s in zip(centre, size)),
        type=type_id, material=material, look=look, up=up, color="ff808080",
    )


def make_ship(block_types: dict[str, int], specs: list) -> Ship:
    """A ship of (name, material, centre, size[, look, up]) blocks, all children of the first."""
    return Ship([
        block(block_types[name], material, centre, size, *turn, index=i, parent=0 if i else -1)
        for i, (name, material, centre, size, *turn) in enumerate(specs)
    ])


def _run(block_types: dict, ships: dict[str, list], plans_only=False) -> dict[str, dict]:
    """Measure ships given as {id: specs}; returns {id: record} with the specs in it."""
    entries = [
        {"id": key, "xml": ship_to_xml(make_ship(block_types, specs)), "details": True}
        for key, specs in ships.items()
    ]
    records = probes._probe(plans=entries, ships=() if plans_only else entries, timeout_s=120)
    probes._check_errors(records)
    result = {key: {"specs": specs} for key, specs in ships.items()}
    for record in records:
        if record["kind"] in ("plan", "ship"):
            result[record.pop("id")].update((k, v) for k, v in record.items() if k != "kind")
    return result


def allowed_materials(record: dict, type_id: int) -> list[int]:
    """Materials in which the game keeps the block type instead of replacing it."""
    return [material for material, forced in enumerate(record["allowed"]) if forced == type_id]


def _cube(name, material, edge):
    return [(name, material, (0, 0, 0), (edge,) * 3)]


def _shell(name: str, faces: str, look=1, up=3) -> list:
    """An 8x8x8 block with hull plates on the named faces (x/y/z negative, X/Y/Z positive)."""
    specs = [(name, 1, (0, 0, 0), (8, 8, 8), look, up)]
    for face in faces:
        axis = "xyz".index(face.lower())
        centre, size = [0, 0, 0], [8, 8, 8]
        centre[axis], size[axis] = (4.5 if face.isupper() else -4.5), 1
        specs.append(("Hull", 1, tuple(centre), tuple(size)))
    return specs


def _geometry_ships(materials: dict[str, list[int]]) -> dict[str, list]:
    """Ships for exits, integrity fields and the flight formulas."""
    ships = {}
    # only one side free, per side and for three block orientations
    for (look, up), free in itertools.product(((1, 3), (3, 5), (5, 1)), "xXyYzZ"):
        ships[f"hangar/{look}{up}/{free}"] = _shell("Hangar", "xXyYzZ".replace(free, ""), look, up)
    for faces in ("", "xXyYzZ"):
        for name in ("Engine", "TorpedoLauncher", "Thruster"):
            ships[f"cover/{name}/{faces}"] = _shell(name, faces)

    # thin slices away from a generator show how far its field reaches
    for material, edge in itertools.product(materials["IntegrityGenerator"], (2, 4, 8, 16)):
        for direction, axes in (("x", (1, 0, 0)), ("y", (0, 1, 0)), ("d", (1, 1, 1))):
            if direction != "x" and (material != 1 or edge not in (4, 8)):
                continue
            specs = [("IntegrityGenerator", material, (0, 0, 0), (edge,) * 3)]
            for step in range(120):
                distance = edge / 2 + 0.25 + step * max(edge, 4) / 16
                specs.append(("Hull", material, tuple(distance * a for a in axes), (0.25,) * 3))
            ships[f"field/{material}/{edge}/{direction}"] = specs

    # a generator with three different edges, and two of them: the shape and sum of fields
    for axis, name in enumerate("xyz"):
        specs = [("IntegrityGenerator", 1, (0, 0, 0), (2, 4, 8))]
        for step in range(160):
            centre = [0, 0, 0]
            centre[axis] = (1, 2, 4)[axis] + 0.25 + step / 4
            specs.append(("Hull", 1, tuple(centre), (0.25,) * 3))
        ships[f"field-box/{name}"] = specs
    core = materials["HyperspaceCore"][0]
    ships["jump/two-cores"] = [
        ("HyperspaceCore", core, (0, 0, 0), (8, 8, 8)), ("HyperspaceCore", core, (8, 0, 0), (8, 8, 8)),
    ]

    for thrust_edge in (1, 2, 4, 8, 16, 32, 64):
        for material in (0, 3, 6):
            ships[f"speed/{material}/{thrust_edge}"] = _cube("Engine", material, thrust_edge)

    hull = ("Hull", 1, (0, 0, 0), (8, 8, 8))
    for name, size in (("x", (2, 8, 8)), ("y", (8, 2, 8)), ("z", (8, 8, 2))):
        for axis in range(3):
            centre = tuple(16 if a == axis else 0 for a in range(3))
            mirrored = tuple(-c for c in centre)
            ships[f"turn/flat-{name}/{axis}"] = [hull, ("Thruster", 1, centre, size), ("Thruster", 1, mirrored, size)]
    for look, up, axis in itertools.product((1, 3, 5), (1,), range(3)):
        centre = tuple(16 if a == axis else 0 for a in range(3))
        turn = (look, 3 if look != 3 else up)
        ships[f"turn/directional-{look}/{axis}"] = [
            hull,
            ("DirectionalThruster", 1, centre, (4, 4, 4), *turn),
            ("DirectionalThruster", 1, tuple(-c for c in centre), (4, 4, 4), *turn),
        ]
    ships["turn/one"] = [hull, ("Thruster", 1, (0, 0, 16), (4, 4, 4))]
    ships["turn/uneven"] = [hull, ("Thruster", 1, (0, 0, 16), (4, 4, 4)), ("Thruster", 1, (0, 0, -32), (4, 4, 4))]
    ships["turn/diagonal"] = [hull, ("Thruster", 1, (12, 20, 16), (4, 4, 4)), ("Thruster", 1, (-12, -20, -16), (4, 4, 4))]
    for edge in (1, 1.5, 2):
        for look, up in ((1, 3), (3, 5), (5, 1)):
            ships[f"turn/gyro-{look}/{edge:g}"] = [hull, ("Gyro", 1, (6, 0, 0), (edge,) * 3, look, up)]
        ships[f"turn/both/{edge:g}"] = [
            hull, ("Thruster", 1, (0, 0, 32), (4, 4, 4)), ("Thruster", 1, (0, 0, -32), (4, 4, 4)),
            ("Gyro", 1, (0, 6, 0), (edge,) * 3, 3, 1),
        ]
    big = ("Hull", 1, (0, 0, 0), (16, 16, 16))
    for edge in (0.5, 2, 6, 10):
        dampener = ("InertiaDampener", materials["InertiaDampener"][0], (8 + edge / 2, 0, 0), (edge,) * 3)
        ships[f"brake/{edge:g}"] = [big, dampener]
        ships[f"brake/thruster-{edge:g}"] = [big, dampener, ("Thruster", 1, (-10, 0, 0), (4, 4, 4))]
    ships["brake/none"] = [big, ("Thruster", 1, (-10, 0, 0), (4, 4, 4))]

    # inertia of single blocks and of two blocks apart
    for i, size in enumerate(((4, 4, 4), (2, 4, 8), (16, 4, 4))):
        ships[f"inertia/own-{i}"] = [("Hull", 1, (0, 0, 0), size)]
        ships[f"inertia/pair-{i}"] = [("Hull", 1, (0, 0, 0), size), ("Armor", 0, (20, 10, 6), (4, 6, 2))]

    for name in ARMOR_SHAPES:
        for material in materials["Armor"]:
            ships[f"shape/{name}/{material}"] = [(name, material, (0, 0, 0), (4, 6, 10))]
    return ships


def check_ships() -> dict[str, list]:
    """Three composed ships that none of the constants were fitted to."""
    fighter = [
        ("Hull", 1, (0, 0, 0), (6, 4, 20)),
        ("Engine", 1, (0, 0, -13), (6, 4, 6)),
        ("Generator", 1, (0, 4, -2), (4, 4, 5)),
        ("EnergyContainer", 1, (0, -4, -2), (4, 4, 5)),
        ("Thruster", 1, (5, 0, 7), (4, 2, 5)),
        ("Thruster", 1, (-5, 0, 7), (4, 2, 5)),
        ("Gyro", 1, (0, 3, 7), (3, 2, 3), 3, 1),
        ("Quarters", 1, (0, -3, 7), (4, 2, 5)),
    ]
    freighter = [
        ("Hull", 0, (0, 0, 0), (12, 10, 40)),
        ("CargoBay", 0, (12, 0, 0), (12, 10, 30)),
        ("CargoBay", 0, (-12, 0, 0), (12, 10, 30)),
        ("Engine", 0, (0, 0, -25), (14, 10, 10)),
        ("Generator", 1, (0, 9, -8), (8, 8, 10)),
        ("Quarters", 0, (0, -9, 0), (10, 8, 20)),
        ("Thruster", 0, (0, 0, 30), (16, 4, 10)),
        ("Thruster", 0, (0, 9, 22), (10, 12, 6)),
        ("InertiaDampener", 0, (0, 9, 4), (5, 8, 8)),
        ("Armor", 0, (0, 0, 31), (12, 10, 2)),
    ]
    warship = [
        ("Hull", 3, (0, 0, 0), (16, 12, 48)),
        ("Armor", 3, (0, 0, 26), (16, 12, 4)),
        ("Armor", 3, (9, 0, 0), (2, 12, 48)),
        ("Engine", 3, (-4, 0, -30), (8, 12, 12)),
        ("Engine", 3, (4, 0, -30), (8, 12, 12)),
        ("Generator", 3, (0, 10, -6), (10, 8, 14)),
        ("ShieldGenerator", 3, (0, -10, -6), (10, 8, 14)),
        ("Quarters", 3, (0, 10, 10), (10, 8, 16)),
        ("DirectionalThruster", 3, (0, 10, 24), (6, 8, 6), 1, 3),
        ("DirectionalThruster", 3, (0, -10, 24), (6, 8, 6), 3, 5),
        ("Thruster", 3, (-12, 0, -18), (8, 6, 10)),
        ("Gyro", 3, (-10, 0, 8), (4, 5, 4), 5, 1),
        ("InertiaDampener", 0, (0, -10, 10), (6, 8, 8)),
        ("ComputerCore", 3, (12, 0, 0), (4, 6, 8)),
    ]
    return {"check/fighter": fighter, "check/freighter": freighter, "check/warship": warship}


def collect() -> None:
    """Run the game and write the raw records to RAW_FILE."""
    block_types = json.loads((probes.DATA_DIR / "block_types.json").read_text(encoding="utf-8"))
    singles = _run(block_types, {name: _cube(name, 6, 4) for name in COMPONENTS}, plans_only=True)
    materials = {name: allowed_materials(r, block_types[name]) for name, r in singles.items()}
    cubes = {
        f"cube/{name}/{material}/{edge}": _cube(name, material, edge)
        for name in COMPONENTS for material in materials[name] for edge in EDGES
    }
    records = {}
    keys = list(cubes)
    for start in range(0, len(keys), probes.GRID_CELLS):
        records.update(_run(block_types, {k: cubes[k] for k in keys[start:start + probes.GRID_CELLS]}))
    records.update(_run(block_types, _geometry_ships(materials)))
    records.update(_run(block_types, check_ships()))
    probes._write_json(RAW_FILE, {
        "game_version": probes._from_log(r"Avorion server (.+?) running on"),
        "materials": materials,
        "records": records,
    })
    print(f"{len(records)} Schiffe gemessen, Rohdaten: {RAW_FILE}")


def fit_ceil(volumes: list, counts: list) -> float:
    """Volume per unit d with counts = ceil(volume / d), the simplest such number; 0 if none."""
    if max(counts) <= 1:
        return 0
    low = max(v / n for v, n in zip(volumes, counts))
    high = min((v / (n - 1) for v, n in zip(volumes, counts) if n > 1), default=math.inf)
    return _simplest(low, high)


def fit_floor(volumes: list, values: list, base: int = 0) -> float:
    """Volume per unit d with values = base + floor(volume / d), the simplest such number."""
    low = max(v / (n - base + 1) for v, n in zip(volumes, values))
    high = min(v / (n - base) for v, n in zip(volumes, values) if n > base)
    return _simplest(low, high)


def _simplest(low: float, high: float) -> float:
    """The roundest number from low to high (a multiple of 100, 50, 25, 10, ...), else their middle."""
    for step in (100, 50, 25, 10, 5, 2.5, 1, 0.5, 0.25, 0.1, 0.05, 0.01):
        first, last = math.ceil(low / step - 1e-9), math.floor(high / step + 1e-9)
        if first <= last:
            middle = round((low + min(high, 2 * low)) / 2 / step)
            return round(min(max(middle, first), last) * step, 2)
    return (low + high) / 2


def fit_log(volumes: list, values: list) -> tuple[float, float]:
    """(a, b) of value = a + b * ln(volume)."""
    line = statistics.linear_regression([math.log(v) for v in volumes], values)
    return line.intercept, line.slope


def fit_speed(thrusts: list, speeds: list) -> dict[str, float]:
    """speed = base + slope * ln(1 + thrust / scale)."""
    thrusts, speeds = np.array(thrusts, float), np.array(speeds, float)

    def error(p):
        return (p[0] + p[1] * np.log1p(thrusts / 10 ** p[2]) - speeds) / speeds

    base, slope, scale = least_squares(error, (speeds.min(), speeds.max() / 10, 6)).x
    return {"base": float(base), "slope": float(slope), "scale": float(10**scale)}


def fit_inertia(ships: list) -> tuple[float, float]:
    """(own, offset) of I_a = sum m (own (b^2 + c^2) + offset (db^2 + dc^2)).

    ships are (blocks, inertia) with blocks as (mass, size, centre relative to the centre of mass).
    """
    rows, values = [], []
    for blocks, inertia in ships:
        for axis in range(3):
            b, c = (axis + 1) % 3, (axis + 2) % 3
            rows.append([
                sum(m * (size[b] ** 2 + size[c] ** 2) for m, size, _ in blocks),
                sum(m * (d[b] ** 2 + d[c] ** 2) for m, _, d in blocks),
            ])
            values.append(inertia[axis])
    rows, values = np.array(rows), np.array(values)
    own, offset = np.linalg.lstsq(rows / values[:, None], np.ones(len(values)), rcond=None)[0]
    return float(own), float(offset)


def _unpack(spec: list) -> tuple:
    name, material, centre, size, *turn = spec
    return name, material, centre, size, *(turn or (1, 3))


def axis_force(spec: list, k: dict[str, float]) -> tuple[float, float, float]:
    """Force of a thruster, directional thruster or gyro block on x, y and z."""
    name, material, _, size, look, _ = _unpack(spec)
    total = k[str(material)] * math.prod(size)
    if name != "Thruster":
        return tuple(total if axis == look // 2 else 0.0 for axis in range(3))
    weights = [1 / edge for edge in size]
    return tuple(total * w / sum(weights) for w in weights)


def _box_value(entry: dict, material: str, size: list) -> float:
    t = entry["t"][material]
    return entry["k"][material] * math.prod(edge - t for edge in size)


def predict_ship(blocks: list, data: dict) -> dict[str, float]:
    """Values of a ship of [name, material, centre, size, (look, up)] blocks, from data alone."""
    components, formulas, base = data["components"], data["formulas"], data["base"]
    parts, volume_by_type, total = [], {}, dict.fromkeys(
        ("money", "resources", "durability", "processing_power", "energy_required"), 0.0
    )
    for spec in blocks:
        name, material, centre, size, look, up = _unpack(spec)
        shape = data["armor_shapes"].get(name)
        factor = shape["volume_factor"] if shape else 1
        name = "Armor" if shape else name
        entry, m = components[name], str(material)
        volume = factor * math.prod(size)
        volume_by_type[name] = volume_by_type.get(name, 0) + volume
        for key in total:
            if not (key == "energy_required" and name in PLACE_ENERGY):
                total[key] += entry[key][m] * volume
        parts.append((name, m, [name, material, centre, size, look, up], entry["density"][m] * volume))

    mass = sum(part[3] for part in parts)
    com = [sum(part[3] * part[2][2][a] for part in parts) / mass for a in range(3)]
    inertia, torque, gyro = [0.0] * 3, [0.0] * 3, [0.0] * 3
    thrust = damping = brake_force = shield = cargo = hangar = torpedoes = 0.0
    produced, stored = base["energy_produced"], base["energy_stored"]
    own, offset = formulas["inertia"]["own"], formulas["inertia"]["offset"]
    for name, m, spec, block_mass in parts:
        _, _, centre, size, _, _ = spec
        d = [c - o for c, o in zip(centre, com)]
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            inertia[a] += block_mass * (own * (size[b] ** 2 + size[c] ** 2) + offset * (d[b] ** 2 + d[c] ** 2))
        entry = components[name]
        if name in ("Thruster", "DirectionalThruster"):
            force = axis_force(spec, entry["k"])
            brake_force += force[2]
            for a in range(3):
                b, c = (a + 1) % 3, (a + 2) % 3
                torque[a] += force[b] * abs(d[c]) + force[c] * abs(d[b])
        elif name == "Gyro":
            gyro = [g + f for g, f in zip(gyro, axis_force(spec, entry["k"]))]
        elif name in BOX_STATS and name != "ComputerCore":
            value = _box_value(entry, m, size)
            if name == "Engine":
                thrust += value
            elif name == "InertiaDampener":
                damping += value
            elif name == "Generator":
                produced += value
            elif name == "EnergyContainer":
                stored += value
            elif name == "ShieldGenerator":
                shield += value
            elif name == "CargoBay":
                cargo += value
            elif name == "Hangar":
                hangar += value
            else:
                torpedoes += value

    speed, turn, brake = formulas["speed"], formulas["turn"], formulas["brake"]
    rates = [
        min(turn["cap"], max(turn["floor"], turn["thruster"] * torque[a] / inertia[a])
            + turn["gyro"] * gyro[a] / inertia[a])
        for a in range(3)
    ]
    crew = {}
    for profession in ("engineers", "mechanics"):
        need = sum(
            volume / components[name]["crew"][profession]
            for name, volume in volume_by_type.items() if components[name]["crew"][profession]
        )
        crew[profession] = max(1, math.ceil(need - 1e-9))
    places = base["crew_places"] + math.floor(
        volume_by_type.get("Quarters", 0) / components["Quarters"]["volume_per_unit"]
    )
    for name in PLACE_ENERGY:
        if name in volume_by_type:
            entry = components[name]
            places_of_type = math.floor(volume_by_type[name] / entry["volume_per_unit"])
            total["energy_required"] += entry["energy_per_place"] * places_of_type
    power = total["processing_power"]
    return {
        **total,
        **crew,
        "mass": mass,
        "max_velocity": speed["base"] + speed["slope"] * math.log1p(thrust / speed["scale"]),
        "acceleration": thrust / (brake["force_per_mass"] * mass),
        "brake": brake["base"] + max(brake["minimum_damping"], damping / (brake["force_per_mass"] * mass))
                 + brake_force / (brake["force_per_mass"] * mass),
        "yaw": rates[1],
        "pitch": rates[0],
        "roll": rates[2],
        "energy_produced": produced,
        "energy_stored": stored,
        "crew_places": places,
        "sockets": 1 + sum(power >= needed for needed in data["socket_thresholds"]),
        "shield": shield,
        "cargo": cargo,
        "hangar": hangar,
        "torpedoes": torpedoes,
    }


def _measured_ship(record: dict) -> dict[str, float]:
    craft, stats, crew = record["craft"], record["stats"], record["crew_min"]
    return {
        "mass": stats["mass"], "max_velocity": craft["MaxVelocity"], "acceleration": craft["MainThrust"],
        "brake": craft["BrakeThrust"], "yaw": craft["YawSpeed"], "pitch": craft["PitchSpeed"],
        "roll": craft["RollSpeed"], "processing_power": craft["ProcessingPower"],
        "energy_produced": craft["ProducedEnergy"], "energy_required": craft["RequiredEnergy"],
        "energy_stored": craft["StorableEnergy"], "engineers": crew["engineers"],
        "mechanics": crew["mechanics"], "crew_places": record["quarters"], "money": record["money"],
        "resources": sum(record["resources"]), "durability": stats["durability"],
        "shield": craft["Shield"], "cargo": craft["CargoHold"], "hangar": craft["HangarSpace"],
    }


def _relative(value: float, expected: float) -> float:
    return abs(value - expected) / abs(expected) if expected else abs(value)


def _component(name: str, type_id: int, materials: list, records: dict) -> dict:
    """The measured values of one block type from its cubes."""
    keys = ("density", "durability", "money", "resources", "processing_power", "energy_required",
            "energy_drain")
    entry = {key: {} for key in keys}
    entry.update(type=type_id, materials=materials, stat=None, k=None, t=None, quarters=None)
    crew = {"engineers": [], "mechanics": []}
    counts, count_values, errors = {}, {}, [0.0]
    for material in materials:
        cubes = [records[f"cube/{name}/{material}/{edge}"] for edge in EDGES]
        volumes = [edge**3 for edge in EDGES]
        m = str(material)
        series = {
            "density": [c["stats"]["mass"] for c in cubes],
            "durability": [c["stats"]["durability"] for c in cubes],
            "money": [c["money"] for c in cubes],
            "resources": [c["resources"][material] for c in cubes],
            "processing_power": [c["stats"]["processingPower"] for c in cubes],
            "energy_required": [c["craft"]["RequiredEnergy"] for c in cubes],
            "energy_drain": [c["drain"] for c in cubes],
        }
        if any(sum(c["resources"]) != c["resources"][material] for c in cubes):
            raise CalibrationError(f"{name}: Kosten in einem anderen Material als {material}")
        for key, values in series.items():
            # money and resources are rounded: the large cubes give the factor
            entry[key][m] = values[-1] / volumes[-1]
            # the energy of academy and cloning pods follows their places, checked below
            if not (key == "energy_required" and name in PLACE_ENERGY):
                errors += [_relative(entry[key][m] * v, x) for v, x in zip(volumes, values)]
        for profession, found in crew.items():
            found.append(fit_ceil(volumes, [c["crew_min"][profession] for c in cubes]))
        if name in COUNT_STATS:
            values = [c["quarters"] if name == "Quarters" else c["craft"][COUNT_STATS[name][1]] for c in cubes]
            base = BASE["crew_places"] if name == "Quarters" else 0
            counts[m] = fit_floor(volumes, values, base)
            count_values[m] = 1 / counts[m]
            errors += [_relative(base + math.floor(v / counts[m]), x) for v, x in zip(volumes, values)]
            if name in PLACE_ENERGY:
                required = [c["craft"]["RequiredEnergy"] for c in cubes]
                entry["energy_per_place"] = required[-1] / values[-1]
                errors += [_relative(entry["energy_per_place"] * n, x) for n, x in zip(values, required)]
    for profession, found in crew.items():
        if len(set(found)) != 1:
            raise CalibrationError(f"{name}: Crewbedarf {profession} hängt vom Material ab: {found}")
    entry["crew"] = {profession: found[0] for profession, found in crew.items()}

    if name in BOX_STATS:
        stat = BOX_STATS[name]
        base = BASE["energy_produced"] if stat == "energyYield" else BASE["energy_stored"] if stat == "storableEnergy" else 0
        entry.update(stat=stat, k={}, t={}, base=base)
        for material in materials:
            values = [probes._stat(records[f"cube/{name}/{material}/{e}"], stat) for e in EDGES]
            k, t = probes.fit_box(EDGES, values, base)
            entry["k"][str(material)], entry["t"][str(material)] = k, t
            errors += [_relative(probes.predict([(e,) * 3], k, t, base) - base, v - base) for e, v in zip(EDGES, values)]
    elif name in COUNT_STATS:
        entry.update(stat=COUNT_STATS[name][0], k=count_values, t=dict.fromkeys(counts, 0))
        if len(set(counts.values())) == 1:
            entry["volume_per_unit"] = next(iter(counts.values()))
        else:
            entry["volume_per_unit"] = counts
        if name == "Quarters":
            entry["quarters"] = count_values
    if name in ("HyperspaceCore", "IntegrityGenerator"):
        # not a box stat: see formulas.hyperspace.range and formulas.integrity_field
        entry["stat"] = "hyperspaceRange" if name == "HyperspaceCore" else "fieldHalfExtent"
    entry["orientation"] = ORIENTATIONS.get(name, "look/up change nothing that was measured")
    entry["exposed"] = EXPOSED.get(name, "none found")
    entry["max_error"] = max(errors)
    return entry


def _armor_shapes(block_types: dict, materials: list, records: dict) -> dict:
    factors = json.loads(SHAPES_FILE.read_text(encoding="utf-8"))["volume_factors"]
    shapes = {}
    for name in ARMOR_SHAPES[1:]:
        factor = factors[str(block_types[name])]
        errors = [0.0]
        for material in materials:
            box, shape = records[f"shape/Armor/{material}"], records[f"shape/{name}/{material}"]
            values = lambda r: (r["stats"]["mass"], r["stats"]["durability"], r["money"], sum(r["resources"]))
            errors += [_relative(factor * b, s) for b, s in zip(values(box), values(shape))]
        shapes[name] = {"type": block_types[name], "volume_factor": factor, "max_error": max(errors)}
    return shapes


def _turn_factors(records: dict) -> tuple[float, float]:
    """Factors of thruster torque / inertia and gyro power / inertia."""
    thruster, gyro = [], []
    for key, record in records.items():
        if not key.startswith("turn/"):
            continue
        stats, craft = record["stats"], record["craft"]
        inertia, com = stats["momentOfInertia"], stats["centerOfMass"]
        rates = (craft["PitchSpeed"], craft["YawSpeed"], craft["RollSpeed"])
        forces = [s for s in record["specs"] if "Thruster" in s[0]]
        torque = [0.0] * 3
        for spec in forces:
            # one block: its share of the plan's force
            k = {"1": 1.0}
            unit = axis_force([spec[0], 1, *spec[2:]], k)
            scale = sum(stats["thrusterPower"]) / sum(sum(axis_force([s[0], 1, *s[2:]], k)) for s in forces)
            d = [c - o for c, o in zip(spec[2], com)]
            for a in range(3):
                b, c = (a + 1) % 3, (a + 2) % 3
                torque[a] += scale * (unit[b] * abs(d[c]) + unit[c] * abs(d[b]))
        for a in range(3):
            power = stats["gyroPower"][a] / inertia[a]
            # the floor and the cap of 4 hide the factor, rounding hides it for tiny rates
            if not power and 0.5 < rates[a] < 3.9:
                thruster.append(rates[a] * inertia[a] / torque[a])
            if power and not torque[a] and 0.3 < rates[a] < 3.9:
                gyro.append((rates[a] - 0.2) / power)
    return statistics.median(thruster), statistics.median(gyro)


def _formulas(records: dict) -> tuple[dict, dict]:
    """The formulas of speed, turning and jumping with their largest relative error."""
    errors = {}
    speeds = [r for k, r in records.items() if k.startswith("speed/")]
    speed = fit_speed([r["stats"]["thrust"] for r in speeds], [r["craft"]["MaxVelocity"] for r in speeds])
    errors["speed"] = max(
        _relative(speed["base"] + speed["slope"] * math.log1p(r["stats"]["thrust"] / speed["scale"]),
                  r["craft"]["MaxVelocity"]) for r in speeds
    )
    errors["acceleration"] = max(
        _relative(r["stats"]["thrust"] / (100 * r["stats"]["mass"]), r["craft"]["MainThrust"]) for r in speeds
    )

    ships = []
    for key, record in records.items():
        if key.startswith("inertia/") and len(record["specs"]) == 2:
            masses = _block_masses(record)
            total = sum(masses)
            com = [sum(m * s[2][a] for m, s in zip(masses, record["specs"])) / total for a in range(3)]
            blocks = [(m, s[3], [c - o for c, o in zip(s[2], com)]) for m, s in zip(masses, record["specs"])]
            ships.append((blocks, record["stats"]["momentOfInertia"]))
    own, offset = fit_inertia(ships)

    thruster, gyro = _turn_factors(records)

    jumps = [r for k, r in records.items() if k.startswith("cube/HyperspaceCore/")]
    hyper = {}
    for material in sorted({r["specs"][0][1] for r in jumps}):
        cubes = [records[f"cube/HyperspaceCore/{material}/{e}"] for e in EDGES]
        a, b = fit_log([e**3 for e in EDGES], [c["craft"]["HyperspaceRange"] for c in cubes])
        hyper[str(material)] = {"a": a, "b": b}
    errors["jump_range"] = max(
        _relative(hyper[str(r["specs"][0][1])]["a"] + hyper[str(r["specs"][0][1])]["b"]
                  * math.log(r["specs"][0][3][0] ** 3), r["craft"]["HyperspaceRange"]) for r in jumps
    )

    cubes = [r for k, r in records.items() if k.startswith("cube/") and r["craft"]["HyperspaceCooldown"] < 89]
    roots = [math.sqrt(r["stats"]["mass"]) for r in cubes]
    line = statistics.linear_regression(roots, [r["craft"]["HyperspaceCooldown"] for r in cubes])
    errors["jump_cooldown"] = max(
        _relative(line.intercept + line.slope * x, r["craft"]["HyperspaceCooldown"]) for x, r in zip(roots, cubes)
    )
    formulas = {
        "speed": speed,
        "brake": {"base": 1.0, "minimum_damping": 100.0, "force_per_mass": 100.0},
        "inertia": {"own": own, "offset": offset},
        "turn": {"thruster": thruster, "gyro": gyro, "floor": 0.2, "cap": 4.0},
        "hyperspace": {"range": hyper, "without_core": 4.1,
                       "cooldown": {"a": line.intercept, "b": line.slope, "cap": 90},
                       "jump_energy_per_mass": 1e6},
        "integrity_field": {"half_extent_per_edge": _field_reach(records)},
        "text": {
            "max_velocity": "base + slope * ln(1 + thrust / scale); thrust = sum of the engine stat",
            "acceleration": "thrust / (force_per_mass * mass)",
            "brake": "base + max(minimum_damping, dampening / (force_per_mass * mass)) "
                     "+ z force of all thrusters / (force_per_mass * mass)",
            "inertia": "I_x = sum m (own (size_y^2 + size_z^2) + offset (dy^2 + dz^2)), d from the centre of mass",
            "turn": "rate_a = min(cap, max(floor, thruster * torque_a / I_a) + gyro * gyro_a / I_a); "
                    "torque_z = sum over thrusters of Fx*|dy| + Fy*|dx| (others cyclic); "
                    "pitch = x, yaw = y, roll = z",
            "jump_range": "a + b * ln(total core volume) of the core material; without a core 4.1",
            "jump_cooldown": "min(cap, a + b * sqrt(mass)) seconds",
            "integrity_field": "a box around the generator, half extent per axis = value * its edge",
        },
    }
    return formulas, errors


def _block_masses(record: dict) -> list[float]:
    """Masses of the two blocks of an inertia pair, from the plan's mass and centre of mass."""
    first, second = record["specs"]
    axis = 0
    share = (record["stats"]["centerOfMass"][axis] - first[2][axis]) / (second[2][axis] - first[2][axis])
    return [record["stats"]["mass"] * (1 - share), record["stats"]["mass"] * share]


def _field_reach(records: dict) -> float:
    """Protected half extent per generator edge, as far as every ship protected its blocks."""
    low, high = 0.0, math.inf
    for key, record in records.items():
        if not key.startswith("field"):
            continue
        axis = "xyz".index(key[-1]) if key[-1] in "xyz" else 0
        protected = [i for i in record["protected"] if i > 0]
        edge = record["specs"][0][3][axis]
        low = max(low, record["specs"][max(protected)][2][axis] / edge)
        if max(protected) + 1 < len(record["specs"]):
            high = min(high, record["specs"][max(protected) + 1][2][axis] / edge)
    if not low < high:
        raise CalibrationError(f"Reichweite des Integritätsfelds passt nicht: {low} bis {high}")
    return low


def evaluate(raw: dict) -> dict:
    """The content of data/components.json from the raw records of collect()."""
    block_types = json.loads((probes.DATA_DIR / "block_types.json").read_text(encoding="utf-8"))
    measurements = json.loads((probes.DATA_DIR / "measurements.json").read_text(encoding="utf-8"))
    records, materials = raw["records"], raw["materials"]
    formulas, errors = _formulas(records)
    data = {
        "game_version": raw["game_version"],
        "units": UNITS,
        "notes": NOTES,
        "base": BASE,
        "components": {
            name: _component(name, block_types[name], materials[name], records) for name in COMPONENTS
        },
        "armor_shapes": _armor_shapes(block_types, materials["Armor"], records),
        "formulas": formulas,
        "formula_errors": errors,
        "socket_thresholds": [t["processing_power"] for t in measurements["socket_thresholds"]["thresholds"]],
        "checks": [],
        "unknown": [{"what": what, "reason": reason} for what, reason in UNKNOWN],
    }
    # ships that isolate turning or braking; the game shows these values with two decimals
    for prefix, values in (("turn/", ("yaw", "pitch", "roll")), ("brake/", ("brake",))):
        for key, record in records.items():
            if key.startswith(prefix):
                predicted, measured = predict_ship(record["specs"], data), _measured_ship(record)
                for name in values:
                    error = max(0.0, abs(predicted[name] - measured[name]) - 0.005) / measured[name]
                    errors[name] = max(errors.get(name, 0.0), error)
    for name in check_ships():
        record = records[name]
        blocks, measured = record["specs"], _measured_ship(record)
        predicted = predict_ship(blocks, data)
        data["checks"].append({
            "name": name, "blocks": blocks, "sockets": record["craft"]["SubsystemSockets"],
            "measured": measured,
            "errors": {key: _relative(predicted[key], value) for key, value in measured.items()},
        })
    return data


def measure() -> None:
    """Measure in the game and write data/components.json."""
    collect()
    write()


def write() -> None:
    """Write data/components.json from the raw records of the last collect()."""
    data = evaluate(json.loads(RAW_FILE.read_text(encoding="utf-8")))
    probes._write_json(OUTPUT, data)
    print("Fehler der Formeln:", {k: f"{v:.2%}" for k, v in data["formula_errors"].items()})
    for name, entry in data["components"].items():
        print(f"  {name:20} Material {entry['materials']} {entry['stat']} Fehler {entry['max_error']:.2%}")
    for name, shape in data["armor_shapes"].items():
        print(f"  {name:20} Faktor {shape['volume_factor']} Fehler {shape['max_error']:.2%}")
    for check in data["checks"]:
        worst = sorted(check["errors"].items(), key=lambda item: -item[1])[:4]
        print(check["name"], {k: f"{v:.2%}" for k, v in worst}, "Slots", check["sockets"])


if __name__ == "__main__":
    measure()
