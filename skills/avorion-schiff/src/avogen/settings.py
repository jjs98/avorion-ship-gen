"""The settings of a ship as its script gives them (`schiff = {...}`)."""

from dataclasses import dataclass, field, fields

from avogen.build import turrets
from avogen.interior.options import (
    ALWAYS, AMOUNTS, ARMOR, CLASSES, EXTRAS, MATERIALS, OPTIONAL, InteriorOptions,
)
from avogen.interior.targets import Targets

MAX_LENGTH = 1000.0


@dataclass
class Settings:
    length: float = 30.0  # metres
    ship_class: str = "warship"
    material: int | str = 1  # number from 0 = Eisen, or its name
    armor: str | None = None  # None: as the class has it
    amounts: dict = field(default_factory=dict)  # part -> less, normal, more
    select: dict = field(default_factory=dict)  # optional part -> True, False
    extras: tuple = ()
    turret: str | None = None  # design; None: as the class has it; none: empty bases
    mounts: bool = True  # small turrets for point defence and lasers as well
    giant: bool = False  # meant to be so big that turrets look small on it
    targets: Targets = field(default_factory=Targets)

    def __post_init__(self):
        if isinstance(self.material, str):
            names = [name.casefold() for name in MATERIALS]
            _one_of("material", self.material.casefold(), names, MATERIALS)
            self.material = names.index(self.material.casefold())
        _one_of("material", self.material, range(len(MATERIALS)))
        if not isinstance(self.length, (int, float)) or not 1 <= self.length <= MAX_LENGTH:
            raise ValueError(f"length: möglich sind 1 bis {MAX_LENGTH:g} m, nicht {self.length!r}.")
        _one_of("ship_class", self.ship_class, CLASSES)
        if self.armor is not None:
            _one_of("armor", self.armor, ARMOR)
        if self.turret is not None:
            _one_of("turret", self.turret, ("none", *turrets.KINDS))
        for name, amount in self.amounts.items():
            _one_of("amounts", name, (*ALWAYS, *OPTIONAL, *EXTRAS))
            _one_of(f"amounts[{name}]", amount, AMOUNTS)
        for name in self.select:
            _one_of("select", name, OPTIONAL)
        for name in self.extras:
            _one_of("extras", name, EXTRAS)

    @classmethod
    def read(cls, given: dict) -> "Settings":
        given = dict(given)
        for name in given:
            _one_of("schiff", name, [f.name for f in fields(cls)])
        targets = given.pop("targets", {})
        for name in targets:
            _one_of("targets", name, [f.name for f in fields(Targets)])
        return cls(**given, targets=Targets(**targets))

    def options(self) -> InteriorOptions:
        return InteriorOptions(
            ship_class=self.ship_class, material=self.material, armor=self.armor,
            amounts=dict(self.amounts), extras=frozenset(self.extras), select=dict(self.select))

    def turret_kind(self) -> str:
        return self.turret or turrets.OF_CLASS[self.ship_class]


def _one_of(name: str, value, allowed, shown=None) -> None:
    if value not in allowed:
        raise ValueError(f"{name}: „{value}“ gibt es nicht, möglich sind "
                         f"{', '.join(map(str, shown or allowed))}.")
