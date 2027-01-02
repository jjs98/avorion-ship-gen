"""The settings of a ship as its script gives them (`ship = {...}`)."""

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
    # number from 0 = Iron, or its name; of a list the first is what the ship is mostly made of
    material: int | str | list = 1
    armor: str | None = None  # None: as the class has it
    amounts: dict = field(default_factory=dict)  # part -> less, normal, more
    select: dict = field(default_factory=dict)  # optional part -> True, False
    extras: tuple = ()
    turret: str | None = None  # design; None: as the class has it; none: empty bases
    mounts: bool = True  # small turrets for point defence and lasers as well
    giant: bool = False  # meant to be so big that turrets look small on it
    targets: Targets = field(default_factory=Targets)

    def __post_init__(self):
        given = self.material if isinstance(self.material, (list, tuple)) else [self.material]
        if not given:
            raise ValueError("material: the list is empty.")
        self.material, *others = map(_material, given)
        self.others = tuple(others)
        if not isinstance(self.length, (int, float)) or not 1 <= self.length <= MAX_LENGTH:
            raise ValueError(f"length: possible are 1 to {MAX_LENGTH:g} m, not {self.length!r}.")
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
            _one_of("ship", name, [f.name for f in fields(cls)])
        targets = given.pop("targets", {})
        for name in targets:
            _one_of("targets", name, [f.name for f in fields(Targets)])
        return cls(**given, targets=Targets(**targets))

    def options(self) -> InteriorOptions:
        return InteriorOptions(
            ship_class=self.ship_class, material=self.material, others=self.others,
            armor=self.armor,
            amounts=dict(self.amounts), extras=frozenset(self.extras), select=dict(self.select))

    def turret_kind(self) -> str:
        return self.turret or turrets.OF_CLASS[self.ship_class]


def _material(given: int | str) -> int:
    if isinstance(given, str):
        names = [name.casefold() for name in MATERIALS]
        _one_of("material", given.casefold(), names, MATERIALS)
        return names.index(given.casefold())
    _one_of("material", given, range(len(MATERIALS)))
    return given


def _one_of(name: str, value, allowed, shown=None) -> None:
    if value not in allowed:
        raise ValueError(f'{name}: there is no "{value}", possible are '
                         f"{', '.join(map(str, shown or allowed))}.")
