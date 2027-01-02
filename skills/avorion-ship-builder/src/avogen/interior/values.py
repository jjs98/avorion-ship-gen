"""Values and cost of a ship, computed from the game measurements in data/components.json."""

import functools
import json
import math
from dataclasses import dataclass

import numpy as np

from avogen.blockshapes import SHAPES_FILE
from avogen.shipfile import Block, Ship

DATA_FILE = SHAPES_FILE.parent / "components.json"
# the block stat each component contributes: value = base + k * (x - t)(y - t)(z - t)
BOX_STATS = {
    "Engine": "thrust", "Thruster": "thrusterPower", "DirectionalThruster": "thrusterPower",
    "Gyro": "gyroPower", "InertiaDampener": "inertiaDampening", "Generator": "energyYield",
    "EnergyContainer": "storableEnergy", "CargoBay": "cargoHold", "ShieldGenerator": "shield",
    "ComputerCore": "processingPower", "Hangar": "hangarSpace", "TorpedoStorage": "torpedoSpace",
}
PLACE_ENERGY = ("Academy", "CloningPod")
# blocks whose values go with the whole box, whatever the volume factor of the type
FULL_VOLUME = ("Hangar",)
# hull blocks of all shapes ("Smart" in the game), the same without computing power and without
# windows, and quarters of all shapes
HULL_IDS = (1, 2, 100, 101, 102, 103, 108, 109, 112)
PLAIN_OF = {1: 122, 2: 122, 100: 123, 101: 124, 102: 125, 103: 126, 108: 128, 109: 129, 112: 127}
PLAIN_IDS = range(121, 130)
QUARTERS_IDS = (6, 114, 115, 116, 117, 118, 119, 120)
# speed and turning were measured up to this length
MEASURED_SIZE = 155
# the game rounds these up for every block; this much above a whole number is only noise
ROUNDED_UP, _NOISE = ("money", "resources"), 1e-6


@dataclass
class Values:
    mass: float
    thrust: float
    max_velocity: float
    acceleration: float
    brake: float
    yaw: float
    pitch: float
    roll: float
    energy_yield: float
    energy_use: float  # at rest, engines not counted; the use while boosting is unknown
    stored_energy: float
    shield: float
    cargo: float
    hangar: float
    torpedoes: float
    processing_power: float
    sockets: int
    engineers: int
    mechanics: int
    crew_needed: int
    crew_places: int
    money: float
    resources: float
    durability: float
    estimated: tuple[str, ...] = ()
    # the resources by material number, from iron to avorion
    by_material: tuple[float, ...] = (0.0,) * 7


GLOW_IDS = range(150, 158)
# glowing blocks as shares of the hull, measured on the server for iron, titanium and trinium;
# price and resources are the same
_GLOW = {"density": 1 / 3, "durability": 1 / 4, "processing_power": 0, "energy_required": 0,
         "energy_drain": 0}
# plain hull measured on the server in all materials: all else is as of the smart one
_PLAIN = ("processing_power", "energy_required", "energy_drain")
GLASS_IDS = range(170, 178)
# of glass only the density is measured, as a share of the hull; else it is taken for hull
_GLASS_DENSITY = 1 / 3


@dataclass
class Part:
    """One block as the formulas see it."""

    name: str  # component
    material: str
    volume: float  # as the game counts it
    size: tuple
    centre: tuple
    look: int = 1
    up: int = 3


@functools.cache
def _raw_data() -> dict:
    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    hull = data["components"]["Hull"]
    data["components"]["PlainHull"] = {**hull, "type": PLAIN_IDS[0], **{
        key: dict.fromkeys(hull[key], 0.0) for key in _PLAIN}}
    return data


@functools.cache
def load_data() -> dict:
    """The measurements, for ships of players: without the least values of AI ships."""
    data = _raw_data()
    formulas = data["formulas"]
    hull = data["components"]["Hull"]
    glow = {**hull, "type": GLOW_IDS[0], **{
        key: {material: share * value for material, value in hull[key].items()}
        for key, share in _GLOW.items()}}
    glass = {**hull, "type": GLASS_IDS[0], "density": {
        material: _GLASS_DENSITY * value for material, value in hull["density"].items()}}
    return {**data, "components": {
        **data["components"], "Glow": glow, "Glass": glass}, "formulas": {
        **formulas, "turn": {**formulas["turn"], "floor": 0.0},
        "brake": {**formulas["brake"], "minimum_damping": 0.0}}}


@functools.cache
def _volume_factors() -> dict:
    return json.loads(SHAPES_FILE.read_text(encoding="utf-8"))["volume_factors"]


def usable_material(allowed: list, wanted: int, others: tuple = ()) -> int:
    """The wanted material, else the highest of the others that may be used, else the next lower
    one the block exists in, else the next higher: players cannot build above what they have
    unlocked."""
    if wanted not in allowed and set(others) & set(allowed):
        return max(set(others) & set(allowed))
    return max((m for m in allowed if m <= wanted), default=min(allowed))


def component_of(type_id: int, data: dict) -> tuple[str, bool]:
    """(component, whether it is only an assumption) of a block type."""
    if type_id in HULL_IDS:
        return "Hull", False
    if type_id in GLOW_IDS and "Glow" in data["components"]:
        return "Glow", False
    if type_id in PLAIN_IDS:
        return "PlainHull", False
    if type_id in GLASS_IDS and "Glass" in data["components"]:
        return "Glass", True
    if type_id in QUARTERS_IDS:
        return "Quarters", False
    for name, entry in data["components"].items():
        if entry["type"] == type_id:
            return name, False
    if any(shape["type"] == type_id for shape in data["armor_shapes"].values()):
        return "Armor", False
    return "Hull", True


def part_of(block: Block, data: dict) -> tuple[Part, str | None]:
    """The block as a part, and why its values are an estimate if they are."""
    name, assumed = component_of(block.type, data)
    materials = data["components"][name]["materials"]
    material = usable_material(materials, block.material)
    note = None
    if assumed:
        note = str(block.type)
    elif material != block.material:
        note = f"{name} in material {block.material}"
    # the game counts every shape as a box of this share of the volume at the box centre
    factor = 1.0 if name in FULL_VOLUME else _volume_factors().get(str(block.type), 1.0)
    centre = tuple((low + high) / 2 for low, high in zip(block.lower, block.upper))
    part = Part(name, str(material), math.prod(block.size) * factor, block.size, centre,
                block.look, block.up)
    return part, note


def axis_share(name: str, size, look: int) -> tuple[float, float, float]:
    """Share of the force of a thruster, directional thruster or gyro on x, y and z."""
    if name != "Thruster":
        return tuple(1.0 if axis == look // 2 else 0.0 for axis in range(3))
    weights = [1 / edge for edge in size]
    return tuple(w / sum(weights) for w in weights)


def _box_value(entry: dict, material: str, size) -> float:
    t = entry["t"][material]
    return entry["k"][material] * math.prod(max(edge - t, 0) for edge in size)


def compute(parts: list[Part], data: dict) -> dict[str, float]:
    """All values of a ship of these parts."""
    components, formulas, base = data["components"], data["formulas"], data["base"]
    total = dict.fromkeys(
        ("money", "resources", "durability", "processing_power", "energy_required"), 0.0)
    volume_by_type, masses = {}, []
    by_material = [0.0] * 7
    for part in parts:
        entry = components[part.name]
        volume_by_type[part.name] = volume_by_type.get(part.name, 0) + part.volume
        for key in total:
            if not (key == "energy_required" and part.name in PLACE_ENERGY):
                value = entry[key][part.material] * part.volume
                value = math.ceil(value - _NOISE) if key in ROUNDED_UP else value
                total[key] += value
                if key == "resources":
                    by_material[int(part.material)] += value
        masses.append(entry["density"][part.material] * part.volume)

    mass = sum(masses)
    com = [sum(m * p.centre[a] for m, p in zip(masses, parts)) / mass for a in range(3)]
    inertia, torque, gyro = [0.0] * 3, [0.0] * 3, [0.0] * 3
    thrust = damping = brake_force = shield = cargo = hangar = torpedoes = 0.0
    produced, stored = base["energy_produced"], base["energy_stored"]
    own = formulas["inertia"]["own"]
    offset = formulas["inertia"]["offset"]
    for part, block_mass in zip(parts, masses):
        d = [c - o for c, o in zip(part.centre, com)]
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            inertia[a] += block_mass * (
                own * (part.size[b] ** 2 + part.size[c] ** 2) + offset * (d[b] ** 2 + d[c] ** 2))
        entry = components[part.name]
        if part.name in ("Thruster", "DirectionalThruster"):
            strength = entry["k"][part.material] * part.volume
            force = [strength * s for s in axis_share(part.name, part.size, part.look)]
            brake_force += force[2]
            for a in range(3):
                b, c = (a + 1) % 3, (a + 2) % 3
                torque[a] += force[b] * abs(d[c]) + force[c] * abs(d[b])
        elif part.name == "Gyro":
            strength = entry["k"][part.material] * part.volume
            share = axis_share(part.name, part.size, part.look)
            gyro = [g + strength * s for g, s in zip(gyro, share)]
        elif part.name in BOX_STATS and part.name != "ComputerCore":
            value = _box_value(entry, part.material, part.size)
            value *= part.volume / math.prod(part.size)
            if part.name == "Engine":
                thrust += value
            elif part.name == "InertiaDampener":
                damping += value
            elif part.name == "Generator":
                produced += value
            elif part.name == "EnergyContainer":
                stored += value
            elif part.name == "ShieldGenerator":
                shield += value
            elif part.name == "CargoBay":
                cargo += value
            elif part.name == "Hangar":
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
    # places are rounded once, on the total volume of the ship
    places = {
        name: math.floor(volume_by_type.get(name, 0) / components[name]["volume_per_unit"] + 1e-9)
        for name in ("Quarters", *PLACE_ENERGY)
    }
    for name in PLACE_ENERGY:
        total["energy_required"] += components[name].get("energy_per_place", 0) * places[name]
    power = total["processing_power"]
    return {
        **total,
        **crew,
        "by_material": tuple(by_material),
        "mass": mass,
        "thrust": thrust,
        "max_velocity": speed["base"] + speed["slope"] * math.log1p(thrust / speed["scale"]),
        "acceleration": thrust / (brake["force_per_mass"] * mass),
        "brake": brake["base"] + max(brake["minimum_damping"], damping / (brake["force_per_mass"] * mass))
                 + brake_force / (brake["force_per_mass"] * mass),
        "yaw": rates[1],
        "pitch": rates[0],
        "roll": rates[2],
        "energy_produced": produced,
        "energy_stored": stored,
        "crew_places": base["crew_places"] + places["Quarters"],
        "academy_places": places["Academy"],
        "cloning_places": places["CloningPod"],
        "sockets": 1 + sum(power >= needed for needed in data["socket_thresholds"]),
        "shield": shield,
        "cargo": cargo,
        "hangar": hangar,
        "torpedoes": torpedoes,
    }


def measured_values(ship: Ship) -> Values:
    """The values of the ship when an AI faction owns it, as on the measuring server: these get
    a least turn rate and braking that the ship of a player does not have."""
    return ship_values(ship, _raw_data())


def ship_values(ship: Ship, data: dict | None = None) -> Values:
    """The values the game shows for the ship of a player."""
    data = data or load_data()
    parts, notes = [], set()
    for block in ship.blocks:
        part, note = part_of(block, data)
        parts.append(part)
        if note is not None:
            notes.add(note)
    found = compute(parts, data)

    estimated = []
    unknown = sorted((n for n in notes if n.isdigit()), key=int)
    if unknown:
        estimated.append(f"block types {', '.join(unknown)} counted as hull")
    estimated += [f"{n}: cannot be built, substitute values" for n in sorted(notes - set(unknown))]
    if ship.blocks:
        extent = max(
            max(b.upper[a] for b in ship.blocks) - min(b.lower[a] for b in ship.blocks)
            for a in range(3))
        if extent > MEASURED_SIZE:
            estimated.append(f"speed and turning: only measured up to {MEASURED_SIZE} block lengths")

    renamed = {
        "energy_yield": "energy_produced", "energy_use": "energy_required",
        "stored_energy": "energy_stored",
    }
    fields = {
        name: found[renamed.get(name, name)] for name in Values.__dataclass_fields__
        if name not in ("estimated", "crew_needed")
    }
    return Values(
        **fields, crew_needed=found["engineers"] + found["mechanics"], estimated=tuple(estimated))


@dataclass
class SizeValues:
    """The values that targets are about."""

    money: float
    resources: float
    processing_power: float
    sockets: int
    hangar: float
    torpedoes: float
    max_velocity: float
    yaw: float
    pitch: float
    roll: float
    by_material: tuple[float, ...] = (0.0,) * 7


class Resized:
    """The values of a ship in other sizes, much faster than `ship_values` of scaled copies."""

    def __init__(self, ship: Ship):
        self.data = data = load_data()
        components, formulas = data["components"], data["formulas"]
        parts = [part_of(block, data)[0] for block in ship.blocks]
        self.costs = {
            key: np.array([components[p.name][key][p.material] * p.volume for p in parts])
            for key in ROUNDED_UP}
        self.materials = np.array([int(p.material) for p in parts])
        self.power = sum(
            components[p.name]["processing_power"][p.material] * p.volume for p in parts)
        self.boxes = {}
        for name in ("Engine", "Hangar", "TorpedoStorage"):
            own, entry = [p for p in parts if p.name == name], components[name]
            self.boxes[name] = (
                np.array([p.size for p in own]).reshape(-1, 3),
                np.array([entry["t"][p.material] for p in own]).reshape(-1, 1),
                np.array([entry["k"][p.material] * p.volume / math.prod(p.size) for p in own]))
        # the two terms of the turn rate change differently with the size
        self.turning = []
        for term in ("thruster", "gyro"):
            turn = {"cap": math.inf, "floor": 0.0, "thruster": 0.0, "gyro": 0.0,
                    term: formulas["turn"][term]}
            found = compute(parts, {**data, "formulas": {**formulas, "turn": turn}})
            self.turning.append([found[axis] for axis in ("yaw", "pitch", "roll")])

    def at(self, factor: float) -> SizeValues:
        cube = factor ** 3
        each = {key: np.ceil(value * cube - _NOISE) for key, value in self.costs.items()}
        costs = {key: float(value.sum()) for key, value in each.items()}
        by_material = tuple(np.bincount(self.materials, each["resources"], 7).tolist())
        thrust, hangar, torpedoes = (
            float((k * np.maximum(sizes * factor - t, 0).prod(1)).sum())
            for sizes, t, k in self.boxes.values())
        speed, turn = self.data["formulas"]["speed"], self.data["formulas"]["turn"]
        rates = [
            min(turn["cap"], max(turn["floor"], thruster / factor) + gyro / factor ** 2)
            for thruster, gyro in zip(*self.turning)]
        power = self.power * cube
        return SizeValues(
            **costs, processing_power=power,
            sockets=1 + sum(power >= needed for needed in self.data["socket_thresholds"]),
            hangar=hangar, torpedoes=torpedoes,
            max_velocity=speed["base"] + speed["slope"] * math.log1p(thrust / speed["scale"]),
            yaw=rates[0], pitch=rates[1], roll=rates[2], by_material=by_material)
