"""Read and write Avorion ship files (XML)."""

import contextlib
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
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
    mount: str = ""  # what a turret base is meant for (build/mounts.py); not in the file

    @property
    def size(self) -> Vec3:
        return tuple(u - l for l, u in zip(self.lower, self.upper))


@dataclass
class TurretPart:
    position: Vec3  # its turning point; the coordinates of the blocks count from there
    blocks: list[Block]


@dataclass
class TurretDesign:
    """The looks of a turret on a turret base, with the foot at y = 0 and the bow at +z."""

    block: int  # id of the turret base
    size: float
    base: TurretPart
    body: TurretPart
    barrel: TurretPart
    muzzles: list[Vec3]  # from the turning point of the barrel
    coaxial: bool = False
    shot_color: str | None = None  # None: that of the weapon


@dataclass
class Ship:
    blocks: list[Block]
    accumulate_health: bool = True
    convex: bool = False
    turrets: list[TurretDesign] = field(default_factory=list)


def read_ship(path: Path) -> Ship:
    """Read a ship with <ship_design>, <craft_design> (workshop) or <plan> as root element."""
    try:
        root = ET.parse(path).getroot()
        plan = root.find("plan") if root.tag in ("ship_design", "craft_design") else root
        if plan is None or plan.tag != "plan":
            raise ShipFormatError(f"Kein Schiffsplan in {path}")
        return Ship(
            blocks=[_read_block(item) for item in plan.findall("item")],
            accumulate_health=plan.get("accumulateHealth", "true") == "true",
            convex=plan.get("convex", "false") == "true",
            turrets=[_read_turret(found) for found in root.findall("turretDesign")],
        )
    except ShipFormatError:
        raise
    except (ET.ParseError, AttributeError, LookupError, ValueError) as error:
        raise ShipFormatError(f"Schiffsdatei {path} ist fehlerhaft: {error!r}") from error


def _read_turret(found: ET.Element) -> TurretDesign:
    def part(name: str) -> TurretPart:
        element = found.find(name)
        return TurretPart(
            position=_point(element, "px", "py", "pz"),
            blocks=[_read_block(item) for item in element.find("plan").findall("item")])

    return TurretDesign(
        block=int(found.attrib["blockIndex"]), size=float(found.attrib["size"]),
        base=part("base"), body=part("body"), barrel=part("barrel"),
        muzzles=[_point(m, "x", "y", "z") for m in found.findall("muzzlePosition")],
        coaxial=found.get("coaxial", "false") == "true", shot_color=found.get("shot_color"))


def _point(element: ET.Element, *names: str) -> Vec3:
    point = tuple(float(element.attrib[name]) for name in names)
    if not all(abs(value) <= MAX_COORDINATE for value in point):
        raise ValueError("Koordinate ist keine Zahl oder viel zu groß")
    return point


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
    for turret in ship.turrets:
        _write_turret(root, turret)
    _write_plan(root, ship.blocks, ship.accumulate_health, ship.convex)
    ET.indent(root, space="\t")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def _write_turret(root: ET.Element, turret: TurretDesign) -> None:
    element = ET.SubElement(
        root, "turretDesign", size=_number(turret.size), coaxial=str(turret.coaxial).lower())
    if turret.shot_color is not None:
        element.set("shot_color", turret.shot_color)
    element.set("blockIndex", str(turret.block))
    for name in ("base", "body", "barrel"):
        part = getattr(turret, name)
        position = dict(zip(("px", "py", "pz"), map(_number, part.position)))
        _write_plan(ET.SubElement(element, name, position), part.blocks)
    for muzzle in turret.muzzles:
        ET.SubElement(element, "muzzlePosition", dict(zip("xyz", map(_number, muzzle))))


def _number(value: float) -> str:
    return format(value, ".9g")


def _write_plan(root: ET.Element, blocks: list[Block], health=True, convex=False) -> None:
    plan = ET.SubElement(
        root, "plan", accumulateHealth=str(health).lower(), convex=str(convex).lower())
    for b in blocks:
        item = ET.SubElement(plan, "item", parent=str(b.parent), index=str(b.id))
        coords = zip(("lx", "ly", "lz", "ux", "uy", "uz"), (*b.lower, *b.upper))
        attributes = {name: _number(value) for name, value in coords}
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
