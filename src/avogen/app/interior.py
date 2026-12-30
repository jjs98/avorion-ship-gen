"""The interior as the app sees it: settings, the choices for the page, the values to show."""

import math
import re
from dataclasses import asdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from avogen.build import turrets
from avogen.interior.options import (
    ALWAYS, ARMOR, CLASSES, EXTRAS, LABELS, MATERIALS, OPTIONAL, InteriorOptions, buildable,
)
from avogen.interior.targets import AGILITY, AGILITY_WORDS, RESOURCES, Targets, impossible
from avogen.interior.values import Values, load_data, part_of, ship_values, usable_material
from avogen.shipfile import Ship

ARMOR_LABELS = {"none": "Keine", "low": "Wenig", "medium": "Mittel", "high": "Viel"}
HELP = {
    "Engine": "Schiebt das Schiff nach vorn.",
    "Generator": "Erzeugt den Strom.",
    "Quarters": "Schlafplätze für die Crew.",
    "Thruster": "Bewegen und drehen das Schiff und helfen beim Bremsen.",
    "Gyro": "Dreht das Schiff schneller.",
    "EnergyContainer": "Hält Strom für Spitzen bereit.",
    "InertiaDampener": "Lässt das Schiff schneller anhalten.",
    "CargoBay": "Lädt Handelswaren.",
    "ShieldGenerator": "Legt einen Schutzschild um das Schiff.",
    "IntegrityGenerator": "Schützt Blöcke in seiner Nähe davor, abzubrechen.",
    "ComputerCore": "Mehr Steckplätze für Systeme.",
    "HyperspaceCore": "Weitere Sprünge zwischen den Sektoren.",
    "Torpedoes": "Lager und Abschussschacht für Torpedos.",
    "Hangar": "Platz für Jäger.",
    "Academy": "Bildet Crew zu Spezialisten aus.",
    "CloningPod": "Züchtet neue Crewmitglieder.",
    "Transporter": "Schickt Waren ohne Andocken hinüber (mit passendem System).",
    "Assembly": "Baut Kopien deiner Jäger an Bord.",
    "TurretBase": "Sockel, auf denen Geschütze stehen.",
}
# what the page calls the settings
FIELD_LABELS = {
    "enabled": "An/Aus", "ship_class": "Klasse", "material": "Material", "armor": "Panzerung",
    "turret": "Geschütze", "giant": "Gedachte Größe",
    "amounts": "Mengen", "select": "Wählbare Teile", "extras": "Extras",
}
TARGET_LABELS = {
    "max_credits": "Höchstkosten (Credits)", "max_material": "Höchstmenge Material (gesamt)",
    **{f"max_{name}": f"Höchstmenge {label}" for name, label in zip(RESOURCES, MATERIALS)},
    "min_slots": "Slots mindestens", "min_fighters": "Kleine Jäger mindestens",
    "min_torpedoes": "Torpedo-Lagerplatz mindestens", "min_speed": "Tempo mindestens (m/s)",
    "min_agility": "Wendigkeit mindestens",
}
# names of the parts that the command line takes
WORDS = {
    "frachtraum": "CargoBay", "schild": "ShieldGenerator", "integritaetsfeld": "IntegrityGenerator",
    "computerkern": "ComputerCore", "hyperraumkern": "HyperspaceCore", "torpedos": "Torpedoes",
    "hangar": "Hangar", "akademie": "Academy", "klonkapseln": "CloningPod",
    "transporter": "Transporter", "montageblock": "Assembly", "turmbasen": "TurretBase",
}

Amount = Literal["less", "normal", "more"]
Component = Literal[(*ALWAYS, *OPTIONAL, *EXTRAS)]


class InteriorSettings(BaseModel):
    """InteriorOptions as a request sends them."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    ship_class: Literal[tuple(CLASSES)] = "warship"
    material: int = Field(1, ge=0, le=len(MATERIALS) - 1, strict=True)
    armor: Literal[tuple(ARMOR)] | None = None
    amounts: dict[Component, Amount] = Field(default_factory=dict)
    select: dict[Literal[OPTIONAL], bool] = Field(default_factory=dict)
    extras: list[Literal[EXTRAS]] = Field(default_factory=list)
    # the design on the turret bases; None: as the class has it
    turret: Literal[("none", *turrets.KINDS)] | None = None
    # turret bases for point defence and lasers as well
    mounts: bool = True
    # meant to be so big that turrets look small on it; None: as the pictures have it
    giant: bool | None = None

    def options(self) -> InteriorOptions:
        return InteriorOptions(
            **{**self.model_dump(exclude={"turret", "mounts", "giant"}), "extras": frozenset(self.extras)})

    def turret_kind(self) -> str:
        return self.turret or turrets.OF_CLASS[self.ship_class]


def _target(highest: float):
    return Field(None, ge=0, le=highest, allow_inf_nan=False)


class TargetSettings(BaseModel):
    """Targets as a request sends them; a missing one does not matter."""

    model_config = ConfigDict(extra="forbid")

    max_credits: float | None = _target(1e15)
    max_material: float | None = _target(1e15)
    max_iron: float | None = _target(1e15)
    max_titanium: float | None = _target(1e15)
    max_naonite: float | None = _target(1e15)
    max_trinium: float | None = _target(1e15)
    max_xanion: float | None = _target(1e15)
    max_ogonite: float | None = _target(1e15)
    max_avorion: float | None = _target(1e15)
    min_slots: int | None = _target(1000)
    min_fighters: int | None = _target(1e5)
    min_torpedoes: float | None = _target(1e7)
    min_speed: float | None = _target(1e5)
    min_agility: Literal[tuple(AGILITY)] | None = None

    def targets(self) -> Targets:
        return Targets(**self.model_dump())


def impossible_targets(interior: InteriorSettings, targets: TargetSettings) -> dict[str, str]:
    """By target what cannot be met whatever the hull looks like."""
    if not interior.enabled:
        return {}  # targets have no effect then
    found = {}
    for name, value in targets.model_dump(exclude_none=True).items():
        reasons = impossible(interior.options(), Targets(**{name: value}))
        if reasons:
            found[name] = " ".join(reasons)
    return found


def _materials(name: str) -> list[int]:
    components = load_data()["components"]
    if name == "Torpedoes":
        return sorted(set(components["TorpedoStorage"]["materials"])
                      & set(components["TorpedoLauncher"]["materials"]))
    return components[name]["materials"]


def _built(name: str) -> list[int]:
    """Per wanted material the one the component is made of."""
    return [usable_material(_materials(name), m) for m in range(len(MATERIALS))]


def choices() -> dict:
    """What the page offers; materials and presets come from the measurements."""
    groups = (("always", ALWAYS), ("optional", OPTIONAL), ("extra", EXTRAS))
    return {
        "materials": list(MATERIALS),
        "armor": [{"id": level, "label": ARMOR_LABELS[level]} for level in ARMOR],
        "armor_built": _built("Armor"),
        "turrets": [{"id": "none", "label": "Keine"}, *(
            {"id": kind, "label": label} for kind, label in turrets.KINDS.items())],
        "classes": [
            {"id": key, "label": spec.label, "armor": spec.armor,
             "turret": turrets.OF_CLASS[key],
             "preset": [[n for n in spec.preset if buildable(n, m)] for m in range(len(MATERIALS))]}
            for key, spec in CLASSES.items()],
        "components": [
            {"id": name, "name": LABELS[name], "group": group, "help": HELP[name],
             "built": _built(name)}
            for group, names in groups for name in names],
        "defaults": InteriorSettings().model_dump(),
        "agility": [{"id": key, "label": AGILITY_WORDS[key]} for key in AGILITY],
    }


def values_json(values: Values, placed: dict) -> dict:
    """The values for the page, with the places of academy and cloning pods."""
    found = asdict(values)
    for name, key in (("Academy", "academy_places"), ("CloningPod", "cloning_places")):
        unit = load_data()["components"][name]["volume_per_unit"]
        found[key] = math.floor(placed.get(name, 0) / unit + 1e-9)
    # the model names components as the data file does
    found["estimated"] = german(values.estimated)
    return found


def file_values(ship: Ship) -> dict | None:
    """The values of a ship from a file, None if it has no blocks."""
    if not ship.blocks:
        return None
    data, placed = load_data(), {}
    for block in ship.blocks:
        part = part_of(block, data)[0]
        placed[part.name] = placed.get(part.name, 0.0) + part.volume
    return values_json(ship_values(ship), placed)


def german(estimated: tuple) -> list[str]:
    """The estimates of the model in plain words."""
    return [_german(text) for text in estimated]


def _german(text: str) -> str:
    if text.startswith("Blocktypen "):
        numbers = [int(n) for n in re.findall(r"\d+", text)]
        kind = "Leuchtblöcke" if all(150 <= n <= 157 for n in numbers) else "Einige Blöcke"
        return f"{kind} sind wie Hülle gerechnet."
    name, found, rest = text.partition(" ")
    return f"{LABELS[name[:-1]]}: {rest}" if found and name[:-1] in LABELS else text
