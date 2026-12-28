"""How much hangar space a fighter takes and how much storage a torpedo.

`python -m avogen.calibration.stores` asks the game and adds round_3 to data/components.json.
"""

import json

from avogen.calibration import components, probes
from avogen.shipfile import ship_to_xml


def evaluate(record: dict) -> dict:
    """The content of the key round_3."""
    torpedoes = {}
    for body, warhead, size in record["torpedoes"]:
        torpedoes.setdefault(body, {})[warhead] = round(size, 2)
    hangar, storage = record["hangar"], record["storage"]

    def taken(measured, key):
        return abs(measured["free_before"] - measured["free_after"] - measured[key]) < 1e-3

    return {
        "fighter_diameter_range": [round(d, 3) for d in record["diameter_range"]],
        "fighter_volume": [
            {"diameter": round(d, 3), "volume": round(v, 3)} for d, v in record["fighters"]
        ],
        "torpedo_size": torpedoes,
        "confirmed": {"hangar": taken(hangar, "volume"), "torpedo_storage": taken(storage, "size")},
    }


def measure() -> dict:
    block_types = json.loads((probes.DATA_DIR / "block_types.json").read_text(encoding="utf-8"))
    specs = [
        ["Hull", 3, [0, 0, 0], [4, 4, 4]],
        ["Hangar", 3, [0, 0, 12], [20, 20, 20]],
        ["TorpedoStorage", 3, [0, 0, -12], [20, 20, 20]],
    ]
    entry = {"id": "stores", "xml": ship_to_xml(components.make_ship(block_types, specs)),
             "stores": True}
    records = probes._probe(ships=[entry], timeout_s=90)
    probes._check_errors(records)
    return next(r for r in records if r["kind"] == "stores")


def main() -> None:
    record = measure()
    data = json.loads(components.OUTPUT.read_text(encoding="utf-8"))
    data["round_3"] = evaluate(record)
    probes._write_json(components.OUTPUT, data)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
