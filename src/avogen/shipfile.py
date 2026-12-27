"""Read and write Avorion ship files (XML)."""

import contextlib
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

Vec3 = tuple[float, float, float]
# far beyond any ship; keeps sizes and the geometry of the viewer finite
MAX_COORDINATE = 1e6


class ShipFormatError(ValueError):
    """The file is not a readable Avorion ship."""


@dataclass
class Block:
    id: int
    parent: int
    lower: Vec3
    upper: Vec3
    type: int
    material: int
    look: int
    up: int
    color: str
    secondary_color: str | None = None

    @property
    def size(self) -> Vec3:
        return tuple(u - l for l, u in zip(self.lower, self.upper))


@dataclass
class Ship:
    blocks: list[Block]
    accumulate_health: bool = True
    convex: bool = False


def read_ship(path: Path) -> Ship:
    """Read a ship with either <ship_design> or <plan> as root element."""
    try:
        root = ET.parse(path).getroot()
        plan = root.find("plan") if root.tag == "ship_design" else root
        if plan is None or plan.tag != "plan":
            raise ShipFormatError(f"Kein Schiffsplan in {path}")
        return Ship(
            blocks=[_read_block(item) for item in plan.findall("item")],
            accumulate_health=plan.get("accumulateHealth", "true") == "true",
            convex=plan.get("convex", "false") == "true",
        )
    except ShipFormatError:
        raise
    except (ET.ParseError, AttributeError, LookupError, ValueError) as error:
        raise ShipFormatError(f"Schiffsdatei {path} ist fehlerhaft: {error!r}") from error


def _read_block(item: ET.Element) -> Block:
    block = item.find("block").attrib
    lower = (float(block["lx"]), float(block["ly"]), float(block["lz"]))
    upper = (float(block["ux"]), float(block["uy"]), float(block["uz"]))
    # also false for nan and inf
    if not all(abs(value) <= MAX_COORDINATE for value in lower + upper):
        raise ValueError("Koordinate ist keine Zahl oder viel zu groß")
    return Block(
        id=int(item.attrib["index"]),
        parent=int(item.attrib["parent"]),
        lower=lower,
        upper=upper,
        type=int(block["index"]),
        material=int(block["material"]),
        look=int(block["look"]),
        up=int(block["up"]),
        color=block["color"],
        secondary_color=block.get("secondaryColor"),
    )


def ship_to_xml(ship: Ship) -> str:
    """Serialize a ship with <ship_design> as root element."""
    root = ET.Element("ship_design")
    plan = ET.SubElement(
        root,
        "plan",
        accumulateHealth=str(ship.accumulate_health).lower(),
        convex=str(ship.convex).lower(),
    )
    for b in ship.blocks:
        item = ET.SubElement(plan, "item", parent=str(b.parent), index=str(b.id))
        coords = zip(("lx", "ly", "lz", "ux", "uy", "uz"), (*b.lower, *b.upper))
        attributes = {name: format(value, ".9g") for name, value in coords}
        attributes.update(
            index=str(b.type),
            material=str(b.material),
            look=str(b.look),
            up=str(b.up),
            color=b.color,
        )
        if b.secondary_color is not None:
            attributes["secondaryColor"] = b.secondary_color
        ET.SubElement(item, "block", attributes)
    ET.indent(root, space="\t")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def write_ship(ship: Ship, path: Path) -> None:
    """Write a ship to a new file; raises FileExistsError if the path is taken.

    The file is on disk when this returns; if it fails, no file is left.
    """
    xml = ship_to_xml(ship)
    file = open(path, "x", encoding="utf-8")
    try:
        with file:
            file.write(xml)
            file.flush()
            os.fsync(file.fileno())
    except BaseException:
        with contextlib.suppress(OSError):  # the first error matters
            Path(path).unlink()
        raise
