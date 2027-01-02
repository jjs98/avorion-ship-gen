"""What the user can choose for the interior, and what the ship classes preset."""

from dataclasses import dataclass, field
from typing import Literal

from avogen.interior.values import load_data

Amount = Literal["less", "normal", "more"]
AMOUNTS = {"less": 0.5, "normal": 1.0, "more": 1.8}
# armour thickness as a share of the ship's length
ARMOR = {"none": 0.0, "low": 0.007, "medium": 0.015, "high": 0.03}
# share of the interior without armour that stays; a flat ship gets a thinner layer
ROOM = {"none": 1.0, "low": 0.75, "medium": 0.6, "high": 0.45}
MATERIALS = ("Iron", "Titanium", "Naonite", "Trinium", "Xanion", "Ogonite", "Avorion")
ALWAYS = ("Engine", "Generator", "Quarters", "Thruster", "Gyro", "EnergyContainer", "InertiaDampener")
# "Torpedoes" are storage and launcher together
OPTIONAL = (
    "CargoBay", "ShieldGenerator", "IntegrityGenerator", "ComputerCore", "HyperspaceCore",
    "Torpedoes", "Hangar",
)
EXTRAS = ("Academy", "CloningPod", "Transporter", "Assembly", "TurretBase")
LABELS = {
    "Engine": "Engine", "Thruster": "Thrusters", "InertiaDampener": "Inertia dampener",
    "Gyro": "Gyro", "Generator": "Generator", "EnergyContainer": "Energy container",
    "Quarters": "Quarters", "CargoBay": "Cargo bay", "ShieldGenerator": "Shield generator",
    "IntegrityGenerator": "Integrity field", "ComputerCore": "Computer core",
    "HyperspaceCore": "Hyperspace core", "Torpedoes": "Torpedoes", "TorpedoStorage": "Torpedo storage",
    "TorpedoLauncher": "Torpedo launcher", "Hangar": "Hangar", "Academy": "Academy",
    "CloningPod": "Cloning pods", "Transporter": "Transporter", "Assembly": "Assembly block",
    "TurretBase": "Turret bases", "Armor": "Armor",
}


@dataclass(frozen=True)
class ShipClass:
    label: str
    armor: str
    reserve: float  # of the energy at full thrust
    # relative shares of the interior at "normal"; optional parts are off unless preset
    shares: dict
    preset: tuple[str, ...] = ()
    # a ship that needs longer for a full turn (seconds) gets more gyros, then this armour; it
    # keeps at least this share of its thrust and brakes
    turn: float = 12.0
    lively: float = 0.6
    thinner: str | None = None

    def defaults(self, *materials: int) -> tuple[str, ...]:
        """The optional components that are on: preset ones that one of the materials offers."""
        return tuple(n for n in self.preset if any(buildable(n, m) for m in materials))


def buildable(name: str, material: int) -> bool:
    component = "TorpedoStorage" if name == "Torpedoes" else name
    return material in load_data()["components"][component]["materials"]


# shares of parts that only come in when the user picks them
_PICKED = {
    "CargoBay": 15, "ShieldGenerator": 10, "IntegrityGenerator": 2, "ComputerCore": 5,
    "HyperspaceCore": 3, "Torpedoes": 8, "Hangar": 15,
}


def _shares(**own) -> dict:
    return {**_PICKED, **own}


CLASSES = {
    "fighter": ShipClass("Fighter", "low", 0.8, _shares(
        Engine=50, Thruster=28, Gyro=31, InertiaDampener=17, Generator=17, Quarters=6,
        EnergyContainer=7), turn=7.0, lively=1.0, thinner="none"),
    "freighter": ShipClass("Freighter", "low", 0.5, _shares(
        Engine=20, Thruster=9, Gyro=12, InertiaDampener=8, Generator=10, Quarters=5,
        EnergyContainer=3, CargoBay=70),
        ("CargoBay", "HyperspaceCore")),
    "warship": ShipClass("Warship", "medium", 0.8, _shares(
        Engine=42, Thruster=16, Gyro=40, InertiaDampener=21, Generator=19, Quarters=8,
        EnergyContainer=10),
        ("ShieldGenerator", "IntegrityGenerator", "ComputerCore", "HyperspaceCore", "Torpedoes"),
        thinner="low"),
    "miner": ShipClass("Miner", "medium", 0.6, _shares(
        Engine=28, Thruster=20, Gyro=26, InertiaDampener=13, Generator=12, Quarters=7,
        EnergyContainer=5, CargoBay=34),
        ("CargoBay", "ShieldGenerator", "HyperspaceCore"), thinner="low"),
}


@dataclass
class InteriorOptions:
    enabled: bool = True
    ship_class: str = "warship"
    material: int = 1  # what the ship is mostly made of
    others: tuple[int, ...] = ()  # further materials that may be used
    armor: str | None = None  # None: as the class has it
    amounts: dict[str, Amount] = field(default_factory=dict)
    extras: frozenset[str] = frozenset()
    # optional components the user switched on or off; the others follow the class
    select: dict[str, bool] = field(default_factory=dict)

    @property
    def materials(self) -> tuple[int, ...]:
        return self.material, *self.others

    @property
    def highest(self) -> int:
        return max(self.materials)

    def offers(self, name: str) -> bool:
        return any(buildable(name, m) for m in self.materials)

    def __post_init__(self):
        for name, amount in self.amounts.items():
            if amount not in AMOUNTS:
                raise ValueError(
                    f'Unknown amount "{amount}" for {LABELS.get(name, name)}: '
                    f"possible are {', '.join(AMOUNTS)}.")
