"""Load generated ships in the game and compare them with what was generated.

`python -m avogen.calibration.ship_checks a.xml b.xml` builds interiors into these hulls, runs them
on the eich server and writes the findings to .work/server/ship-checks.json.
"""

import dataclasses
import itertools
import json
import math
import sys
from pathlib import Path

from avogen.blockshapes import block_vertices, shape_of
from avogen.build.hull import check_ship
from avogen.calibration import components, probes
from avogen.calibration.server import WORK_DIR
from avogen.interior.layout import build_interior
from avogen.interior.options import EXTRAS, OPTIONAL, InteriorOptions
from avogen.interior.values import Values, load_data, measured_values
from avogen.shipfile import Block, Ship, read_ship, ship_to_xml

RESULT_FILE = WORK_DIR / "ship-checks.json"
RAW_FILE = WORK_DIR / "ship-checks-raw.json"
# the game keeps the orientation of these boxes, all others get its default
TURNED = ("Gyro", "Hangar", "TorpedoLauncher")
# look and up of the default orientation as the record has them
DEFAULT = (5, 3)
EXACT = ("sockets", "engineers", "mechanics", "crew_places")
# the game shows these rounded: half a step of its display
SHOWN = {"yaw": 0.005, "pitch": 0.005, "roll": 0.005, "brake": 0.005, "acceleration": 0.5,
         "max_velocity": 0.5}
CONFIGS = {
    "fighter-titan": InteriorOptions(ship_class="fighter"),
    "freighter-titan": InteriorOptions(ship_class="freighter"),
    "warship-titan": InteriorOptions(ship_class="warship"),
    "miner-titan": InteriorOptions(ship_class="miner"),
    "warship-trinium-all": InteriorOptions(
        ship_class="warship", material=3, extras=frozenset(EXTRAS),
        select=dict.fromkeys(OPTIONAL, True)),
    "freighter-avorion": InteriorOptions(ship_class="freighter", material=6),
}


def complementary_wedges() -> list[tuple[int, int]]:
    """Two (look, up) of the wedge which fill one box together."""
    seen = {}
    for look, up in itertools.product(range(6), repeat=2):
        if look // 2 != up // 2:
            wedge = Block(0, -1, (-1,) * 3, (1,) * 3, 100, 0, look, up, "")
            seen.setdefault(frozenset(block_vertices(wedge)), (look, up))
    corners = set(itertools.product((-1, 1), repeat=3))
    return next(
        [seen[a], seen[b]] for a, b in itertools.combinations(seen, 2)
        if a | b == corners and {tuple(-v for v in corner) for corner in a} == b
    )


def overlapping_pairs(ship: Ship) -> int:
    """Pairs with a shaped block whose bounding boxes overlap."""
    blocks = sorted(ship.blocks, key=lambda b: b.lower[0])
    found = 0
    for i, a in enumerate(blocks):
        for b in blocks[i + 1:]:
            if b.lower[0] >= a.upper[0] - 1e-6:
                break
            if (shape_of(a.type) != "Box" or shape_of(b.type) != "Box") and all(
                    min(a.upper[n], b.upper[n]) - max(a.lower[n], b.lower[n]) > 1e-6 for n in range(3)):
                found += 1
    return found


def differences(ship: Ship, record: dict) -> list[str]:
    """What the game's plan has different from the generated ship, block by block.

    A block of the record is [index, parent, type, material, color, secondary color,
    lower x, y, z, upper x, y, z, look, up].
    """
    turned = {load_data()["components"][name]["type"] for name in TURNED}
    loaded = {row[0]: row for row in record["blocks"]}
    found = [f"Block {index}: zusätzlich im Spiel" for index in sorted(set(loaded) - {b.id for b in ship.blocks})]
    for block in ship.blocks:
        row = loaded.get(block.id)
        if row is None:
            found.append(f"Block {block.id}: fehlt im Spiel")
            continue
        expected = {"type": (block.type, row[2]), "material": (block.material, row[3]),
                    "color": (block.color.lower(), row[4])}
        plain = shape_of(block.type) == "Box" and block.type not in turned
        if not (plain and tuple(row[12:14]) == DEFAULT):
            expected.update(look=(block.look, row[12]), up=(block.up, row[13]))
        if block.secondary_color:
            expected["secondary"] = (block.secondary_color.lower(), row[5])
        found += [
            f"Block {block.id}: {key} {sent} -> {got}"
            for key, (sent, got) in expected.items() if sent != got
        ]
        # the game keeps coordinates as 32 bit floats
        if any(abs(a - b) > 1e-3 for a, b in zip((*block.lower, *block.upper), row[6:12])):
            found.append(f"Block {block.id}: Maße {(*block.lower, *block.upper)} -> {tuple(row[6:12])}")
    return found


def predicted(values: Values) -> dict[str, float]:
    """The fields of Values under the names of the measured ones."""
    names = {"energy_yield": "energy_produced", "energy_use": "energy_required",
             "stored_energy": "energy_stored"}
    return {names.get(k, k): v for k, v in dataclasses.asdict(values).items() if k != "estimated"}


def measured(record: dict) -> dict[str, float]:
    craft = record["craft"]
    return {
        **components._measured_ship(record),
        "sockets": craft["SubsystemSockets"], "torpedoes": craft["TorpedoSpace"],
    }


def compare(prediction: dict, measurement: dict) -> dict[str, dict]:
    """Per measured field the two values and how far off they are (a share; absolute if exact)."""
    found = {}
    for key, value in measurement.items():
        other = prediction[key]
        gap = abs(other - value)
        if key in EXACT:
            off = gap
        elif gap <= SHOWN.get(key, 0) + 1e-9:
            off = 0
        else:
            off = gap / abs(value) if value else gap
        found[key] = {"predicted": other, "measured": value, "off": off}
    return found


def _overlap(a_low, a_high, b_low, b_high) -> bool:
    return all(min(a_high[n], b_high[n]) - max(a_low[n], b_low[n]) > 1e-6 for n in range(3))


def doors(ship: Ship, starts: list) -> list[dict]:
    """For each start position of a fighter: the face of the hangar block it lies in front of."""
    hangar = load_data()["components"]["Hangar"]["type"]
    hangars = [b for b in ship.blocks if b.type == hangar]
    found = []
    for start in starts:
        def outside(block):
            return [max(block.lower[n] - start[n], start[n] - block.upper[n], 0) for n in range(3)]
        block = min(hangars, key=lambda b: math.hypot(*outside(b)))
        gaps = outside(block)
        axis = max(range(3), key=gaps.__getitem__)
        positive = start[axis] > block.upper[axis]
        low, high = list(block.lower), list(block.upper)
        end = math.inf
        low[axis], high[axis] = (block.upper[axis], end) if positive else (-end, block.lower[axis])
        found.append({
            "face": ("+" if positive else "-") + "xyz"[axis], "distance": round(gaps[axis], 2),
            "free_ahead": not any(_overlap(low, high, b.lower, b.upper) for b in ship.blocks),
        })
    return found


def run(ships: dict[str, Ship], controls: dict[str, Ship] | None = None) -> dict:
    """One server run: {"ships": {name: record}, "controls": {...}, "frames": matrices}."""
    controls = controls or {}
    entries = [
        {"id": name, "xml": ship_to_xml(ship), "details": True, "inspect": True}
        for name, ship in {**ships, **controls}.items()
    ]
    records = probes._probe(plans=entries, ships=entries, timeout_s=240)
    probes._check_errors(records)
    result = {
        "ships": {name: {"blocks": []} for name in ships},
        "controls": {name: {"blocks": []} for name in controls},
    }
    by_name = {**result["ships"], **result["controls"]}
    for record in records:
        kind = record.pop("kind")
        if kind in ("plan", "ship"):
            by_name[record.pop("id")].update(record)
        elif kind == "blocks":
            by_name[record["id"]]["blocks"] += record["blocks"]
        elif kind in ("flown", "reassigned"):
            if kind == "flown":
                # velocities of the game are in units of 10 m/s
                record["speed"] *= 10
            by_name[record.pop("id")][kind] = record
        elif kind == "log":
            name = record["message"].split(": Error")[0]
            by_name.get(name, {}).setdefault("loose", []).append(record["message"])
        elif kind == "frames":
            result["frames"] = record
    return result


def _controls() -> dict[str, Ship]:
    """Plans a player could not build: what of this does loading reject?"""
    def cube(i, parent, lower, upper):
        return Block(i, parent, lower, upper, 1, 1, 1, 3, "ff808080")

    root = cube(0, -1, (0, 0, 0), (4, 4, 4))
    orientations = [
        (look, up) for look, up in itertools.product(range(6), repeat=2) if look // 2 != up // 2
    ]
    turned = [
        Block(i, i - 1, (4 * i, 0, 0), (4 * i + 4, 4, 4), type_id, 1, look, up, "ff808080")
        for i, (type_id, (look, up)) in enumerate(itertools.product((14, 100), orientations))
    ]
    turned[0].parent = -1
    return {
        "turned": Ship(turned),
        "gap": Ship([root, cube(1, 0, (10, 0, 0), (12, 2, 2))]),
        "same-place": Ship([root, cube(1, 0, (0, 0, 0), (4, 4, 4))]),
        # one block on the +x side, to see where +x ends up
        "plus-x": Ship([root, cube(1, 0, (4, 0, 0), (8, 2, 2))]),
    }


def _report(ship: Ship, record: dict) -> dict:
    values = measured_values(ship)
    wrong_parents = [
        [row[0], row[1]] for row in record["blocks"]
        if {b.id: b.parent for b in ship.blocks}.get(row[0]) != row[1]
    ]
    return {
        "sent": len(ship.blocks), "loaded": len(record["blocks"]),
        "check_ship": check_ship(ship), "overlapping_pairs": overlapping_pairs(ship),
        "differences": differences(ship, record)[:20], "changed_parents": len(wrong_parents),
        "values": compare(predicted(values), measured(record)),
        "estimated": values.estimated,
        "doors": doors(ship, record.get("hangar_starts") or []),
        "hangar_blocks": sum(b.type == 10 for b in ship.blocks),
        "launchers": sum(b.type == 18 for b in ship.blocks),
        "shafts": record.get("shafts"), "loose": record.get("loose", []), "torpedo_space": record["craft"]["TorpedoSpace"],
        "protected": len(record.get("protected") or []),
        "quarters": record["quarters"], "crew_min": record["crew_min"],
        "crew_ideal": record["crew_ideal"],
        "energy": [record["craft"]["ProducedEnergy"], record["craft"]["RequiredEnergy"]],
        "flown": record["flown"], "reassigned": record.get("reassigned"),
    }


def main(paths: list[str]) -> None:
    ships = {}
    for path in map(Path, paths):
        hull = read_ship(path)
        for name, options in CONFIGS.items():
            built = build_interior(hull, options)
            ships[f"{path.stem}/{name}"] = built.ship
    result = run(ships, _controls())
    probes._write_json(RAW_FILE, result)
    report = {
        "ships": {name: _report(ship, result["ships"][name]) for name, ship in ships.items()},
        "controls": {
            name: {
                "sent": len(ship.blocks), "loaded": len(result["controls"][name]["blocks"]),
                "differences": differences(ship, result["controls"][name]),
                "loose": result["controls"][name].get("loose", []),
                "flown": result["controls"][name]["flown"],
                "boxes": [row[6:12] for row in result["controls"][name]["blocks"]],
            }
            for name, ship in _controls().items()
        },
        "frames": result["frames"],
    }
    probes._write_json(RESULT_FILE, report)
    print(f"{len(ships)} Schiffe geprüft: {RESULT_FILE}")


if __name__ == "__main__":
    main(sys.argv[1:])
