"""Names, shapes, groups and materials of the block types, for the frontend."""

import json

from avogen.blockshapes import SHAPES_FILE, shape_from_name

# family (type name without the shape) -> (German name, group)
FAMILIES = {
    "Hull": ("Smart-Hülle", "huelle"),
    "BlankHull": ("Fensterlose Smart-Hülle", "huelle"),
    "DumbHull": ("Hülle", "huelle"),
    "DumbBlankHull": ("Fensterlose Hülle", "huelle"),
    "Armor": ("Panzerung", "panzerung"),
    "Engine": ("Triebwerk", "antrieb"),
    "Thruster": ("Steuerdüse", "antrieb"),
    "DirectionalThruster": ("Richtungsdüse", "antrieb"),
    "InertiaDampener": ("Trägheitsdämpfer", "antrieb"),
    "Gyro": ("Gyroskop", "antrieb"),
    "HyperspaceCore": ("Hyperraumkern", "antrieb"),
    "Generator": ("Generator", "energie"),
    "EnergyContainer": ("Energiespeicher", "energie"),
    "SolarPanel": ("Solarpanel", "energie"),
    "ShieldGenerator": ("Schildgenerator", "schild"),
    "IntegrityGenerator": ("Integritätsfeldgenerator", "schild"),
    "CargoBay": ("Frachtraum", "fracht"),
    "Quarters": ("Quartier", "crew"),
    "Academy": ("Akademie", "crew"),
    "CloningPod": ("Klonkapsel", "crew"),
    "Hangar": ("Hangar", "hangar"),
    "Dock": ("Dock", "hangar"),
    "TorpedoLauncher": ("Torpedowerfer", "torpedo"),
    "FrontTorpedoLauncher": ("Front-Torpedowerfer", "torpedo"),
    "TorpedoStorage": ("Torpedolager", "torpedo"),
    "ComputerCore": ("Computerkern", "rechner"),
    "Light": ("Licht", "licht"),
    "ColoredLight": ("Farbiges Licht", "licht"),
    "FlashingLight1000_1000": ("Blinklicht 1000/1000", "licht"),
    "FlashingLight500_1500": ("Blinklicht 500/1500", "licht"),
    "FlashingLight1000_3000": ("Blinklicht 1000/3000", "licht"),
    "Glow": ("Leuchtblock", "licht"),
    "Framework": ("Gerüst", "sonstiges"),
    "Glass": ("Glas", "sonstiges"),
    "Reflector": ("Reflektor", "sonstiges"),
    "Holo": ("Holoblock", "sonstiges"),
    "Stone": ("Gestein", "sonstiges"),
    "RichStone": ("Reiches Gestein", "sonstiges"),
    "SuperRichStone": ("Sehr reiches Gestein", "sonstiges"),
    "RiftStone": ("Riftgestein", "sonstiges"),
    "RichRiftStone": ("Reiches Riftgestein", "sonstiges"),
    "SuperRichRiftStone": ("Sehr reiches Riftgestein", "sonstiges"),
    "GlowStone": ("Leuchtgestein", "sonstiges"),
    "Wreckage": ("Wrackteil", "sonstiges"),
    "Portal": ("Portal", "sonstiges"),
    "Assembly": ("Montageblock", "sonstiges"),
    "TurretBase": ("Turmbasis", "sonstiges"),
    "ArmoredTurretBase": ("Gepanzerte Turmbasis", "sonstiges"),
    "TurretImmobilizer": ("Turmfixierung", "sonstiges"),
    "BlackBox": ("Blackbox", "sonstiges"),
    "Transporter": ("Transporter", "sonstiges"),
    "ShipName": ("Schiffsname", "sonstiges"),
    "Emblem": ("Emblem", "sonstiges"),
}
# type names that are only the shape, or that leave only a prefix without it
_FAMILY_ALIASES = {"": "Hull", "Dumb": "DumbHull"}
SHAPE_NAMES = {
    "Edge": "Schräge",
    "Corner": "Ecke",
    "InnerCorner": "Innenecke",
    "OuterCorner": "Außenecke",
    "TwistedCorner1": "verdrehte Ecke 1",
    "TwistedCorner2": "verdrehte Ecke 2",
    "FlatCorner": "flache Ecke",
}
# in the order of the material numbers of ship files
MATERIALS = (
    ("Eisen", "#8c8c8c"),
    ("Titan", "#d9dde2"),
    ("Naonit", "#4cc24c"),
    ("Trinium", "#4a90e2"),
    ("Xanion", "#e8d23c"),
    ("Ogonit", "#ee8a2a"),
    ("Avorion", "#e0393e"),
)


def build_catalog() -> dict:
    shapes = json.loads(SHAPES_FILE.read_text(encoding="utf-8"))
    block_types = json.loads(SHAPES_FILE.with_name("block_types.json").read_text(encoding="utf-8"))
    # type 0 has no name in the game, but ships use it
    types = {"0": {"name": "Hülle (Typ 0)", "shape": shapes["types"]["0"], "group": "huelle"}}
    for name, type_id in block_types.items():
        german, group = _describe(name)
        types[str(type_id)] = {"name": german, "shape": shapes["types"][str(type_id)], "group": group}
    return {
        "axes": shapes["axes"],
        "corners": shapes["corners"],
        "types": types,
        "materials": [{"name": name, "color": color} for name, color in MATERIALS],
    }


def _describe(type_name: str) -> tuple[str, str]:
    """German name and group of a block type."""
    shape = shape_from_name(type_name)
    family = type_name if shape == "Box" else type_name.replace(shape, "")
    german, group = FAMILIES[_FAMILY_ALIASES.get(family, family)]
    return (german if shape == "Box" else f"{german}, {SHAPE_NAMES[shape]}"), group
