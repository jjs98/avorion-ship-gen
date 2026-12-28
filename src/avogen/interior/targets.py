"""Target values: the finished hull is scaled, and components adjusted, until the built ship
gives what the user asks for.

A scaled copy of a built ship is a good and cheap estimate of the ship built at that size, so
one build is followed by a search on copies and a build at the size found. The numbers in the
result are always those of a ship that was really built.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from avogen.interior.layout import InteriorResult, build_interior
from avogen.interior.options import MATERIALS, InteriorOptions, buildable
from avogen.interior.values import load_data, ship_values
from avogen.shipfile import Ship

# slots a player can use with the building knowledge of each material (buildingknowledgeutility.lua)
KNOWLEDGE = (4, 5, 6, 8, 10, 12, 15)
# hangar space of the smallest fighter (measured in the game: diameter cubed)
FIGHTER_SPACE = float(min(f["volume"] for f in load_data()["round_3"]["fighter_volume"]))
# rad/s about the slowest of the three axes
AGILITY = {"low": 0.2, "medium": 0.5, "high": 1.0}
AGILITY_WORDS = {"low": "träge", "medium": "mittel", "high": "wendig"}
MAX_BUILDS = 4
# the search does not go beyond this length, and not below this scale
MAX_LENGTH, MIN_SCALE = 1000.0, 0.1
# what the search aims for above a minimum and below a limit, as the estimate is not exact
_ABOVE = {"slots": 1.03, "fighters": 1.04, "torpedoes": 1.04, "speed": 1.005}
_BELOW = 0.98
# growth from which a note names the target that asks for it
_MUCH_LONGER = 5
# in this order: a later one never costs an earlier one
_ORDER = ("slots", "fighters", "torpedoes", "speed", "agility")
_FIELDS = {
    "credits": ("max_credits", "Kosten", 1e15), "material": ("max_material", "Materialmenge", 1e15),
    "slots": ("min_slots", "Systemslots", 1000), "fighters": ("min_fighters", "Fighter-Slots", 1e5),
    "torpedoes": ("min_torpedoes", "Torpedos", 1e7), "speed": ("min_speed", "Tempo", 1e5),
    "agility": ("min_agility", "Wendigkeit", 100),
}
_PARTS = {"fighters": "Hangar", "torpedoes": "Torpedoes"}


def _number(value, label: str, highest: float) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not 0 <= value <= highest):  # also false for NaN
        raise ValueError(
            f"Zielvorgabe {label}: erlaubt ist eine Zahl von 0 bis {highest:g}, nicht {value!r}.")


@dataclass(frozen=True)
class Targets:
    """What the ship should reach; None: does not matter."""

    max_credits: float | None = None
    max_material: float | None = None
    min_slots: int | None = None
    min_fighters: int | None = None  # small fighters
    min_torpedoes: float | None = None  # storage space
    min_speed: float | None = None  # m/s
    # a word of AGILITY, or rad/s for yaw, pitch and roll
    min_agility: str | tuple[float, float, float] | None = None

    def __post_init__(self):
        for name, (attribute, label, highest) in _FIELDS.items():
            value = getattr(self, attribute)
            if value is None or name == "agility":
                continue
            _number(value, label, highest)
            if name in ("slots", "fighters") and value != int(value):
                raise ValueError(f"Zielvorgabe {label}: erlaubt sind nur ganze Zahlen.")
        agility = self.min_agility
        if agility is None or isinstance(agility, str) and agility in AGILITY:
            return
        if not isinstance(agility, (tuple, list)) or len(agility) != 3:
            raise ValueError(
                f"Zielvorgabe Wendigkeit: möglich sind {', '.join(AGILITY)} oder drei Werte "
                "(Gieren, Nicken, Rollen).")
        for rate in agility:
            _number(rate, "Wendigkeit", _FIELDS["agility"][2])
        object.__setattr__(self, "min_agility", tuple(agility))

    def set(self) -> dict:
        """The targets that are set, by name."""
        return {name: getattr(self, attribute) for name, (attribute, _, _) in _FIELDS.items()
                if getattr(self, attribute) is not None}


@dataclass
class Check:
    name: str  # credits, material, slots, fighters, torpedoes, speed or agility
    wanted: object
    reached: object
    met: bool
    reason: str | None = None  # German, only if missed


@dataclass
class TargetResult:
    result: InteriorResult
    scale: float = 1.0
    checks: list[Check] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    builds: int = 1


def impossible(options: InteriorOptions, targets: Targets) -> list[str]:
    """What cannot be met whatever the hull looks like, known before building."""
    return list(_impossible(options, targets).values())


def _impossible(options: InteriorOptions, targets: Targets) -> dict[str, str]:
    wanted, found = targets.set(), {}
    material = MATERIALS[options.material]
    slots = KNOWLEDGE[options.material]
    if wanted.get("slots", 0) > slots:
        found["slots"] = f"Systemslots: mit Bauwissen {material} sind höchstens {slots} möglich."
    for name, part in _PARTS.items():
        if not wanted.get(name, 0):
            continue
        label = _FIELDS[name][1]
        if not options.enabled:
            found[name] = f"{label}: ohne Innenleben nicht möglich."
        elif options.select.get(part) is False:
            found[name] = f"{label}: {'der Hangar ist' if part == 'Hangar' else 'Torpedos sind'} abgewählt."
        elif part == "Hangar" and not options.select.get(part) and not buildable(part, options.material):
            lowest = MATERIALS[min(load_data()["components"][part]["materials"])]
            found[name] = f"{label}: Hangars sind erst ab {lowest} baubar, gewählt ist {material}."
    if not options.enabled:
        if wanted.get("speed", 0) > load_data()["formulas"]["speed"]["base"]:
            found["speed"] = "Tempo: ohne Innenleben hat das Schiff keine Triebwerke."
    if "agility" in wanted:
        turn = load_data()["formulas"]["turn"]
        lowest = max(_rates(wanted["agility"]))
        if lowest > turn["cap"]:
            found["agility"] = f"Wendigkeit: das Spiel dreht höchstens {turn['cap']:g} rad/s."
        elif not options.enabled and lowest > turn["floor"]:
            found["agility"] = "Wendigkeit: ohne Innenleben hat das Schiff keine Steuerdüsen."
    return found


def _rates(agility) -> tuple:
    return (AGILITY[agility],) * 3 if isinstance(agility, str) else agility


def _reached(name: str, wanted, values, material: int):
    if name == "credits":
        return values.money
    if name == "material":
        return values.resources
    if name == "slots":
        return min(values.sockets, KNOWLEDGE[material])
    if name == "fighters":
        return int(values.hangar / FIGHTER_SPACE + 1e-9)
    if name == "torpedoes":
        return values.torpedoes
    if name == "speed":
        return values.max_velocity
    rates = values.yaw, values.pitch, values.roll
    return min(rates) if isinstance(wanted, str) else rates


def _ratio(name: str, wanted, values, material: int, above: float = 1.0) -> float:
    """Share of a minimum that is reached; from 1 on it is met."""
    if name == "agility":
        rates = values.yaw, values.pitch, values.roll
        return min((r / w for r, w in zip(rates, _rates(wanted)) if w > 0), default=1.0)
    if not wanted:
        return 1.0
    if name == "slots":
        thresholds = load_data()["socket_thresholds"]
        if wanted <= 1:
            return 1.0
        return values.processing_power / (thresholds[int(wanted) - 2] * above)
    if name == "fighters":
        return values.hangar / (wanted * FIGHTER_SPACE * above)
    reached = values.torpedoes if name == "torpedoes" else values.max_velocity
    return reached / (wanted * above)


def _scaled(ship: Ship, factor: float) -> Ship:
    """The ship in another size, about its origin."""
    if factor == 1:
        return ship
    blocks = [replace(b, lower=tuple(v * factor for v in b.lower),
                      upper=tuple(v * factor for v in b.upper)) for b in ship.blocks]
    return replace(ship, blocks=blocks)


def _length(ship: Ship) -> float:
    return max(b.upper[2] for b in ship.blocks) - min(b.lower[2] for b in ship.blocks)


@dataclass
class _Build:
    scale: float
    options: InteriorOptions
    result: InteriorResult


class _Search:
    def __init__(self, ship: Ship, options: InteriorOptions, targets: Targets,
                 check: Callable[[], None] | None = None):
        self.ship, self.options, self.check = ship, options, check
        wanted = targets.set()
        self.limits = {n: wanted[n] for n in ("credits", "material") if n in wanted}
        self.blocked = _impossible(options, targets)
        self.goals = {n: wanted[n] for n in _ORDER if n in wanted and n not in self.blocked}
        self.largest = max(MAX_LENGTH / max(_length(ship), 1e-9), 1.0)
        self.builds: list[_Build] = []
        self._estimates: dict = {}
        self.tried: set[str] = set()  # adjustments of the components
        self.unreachable: dict[str, str] = {}  # reason of goals that no size gives

    def build(self, scale: float, options: InteriorOptions) -> _Build:
        if self.check:
            self.check()
        result = build_interior(_scaled(self.ship, scale), options)
        self.builds.append(_Build(scale, options, result))
        return self.builds[-1]

    def estimate(self, source: _Build, scale: float):
        key = id(source), scale
        if key not in self._estimates:
            self._estimates[key] = ship_values(_scaled(source.result.ship, scale / source.scale))
        return self._estimates[key]

    def drop_unreachable(self, source: _Build) -> None:
        """A goal that even the largest size misses must not make the ship grow."""
        if not source.result.placed:
            return
        for name in [n for n in self.goals if n != "agility"]:
            values = self.estimate(source, self.largest)
            if self.ratio(name, values) >= 1 or name in _PARTS and not self.ratio(name, values):
                continue  # reachable, or the part is not in the ship yet
            highest = _reached(name, self.goals[name], values, self.options.material)
            if highest >= 100:  # two leading digits are as exact as this is
                highest = round(highest, 1 - int(math.log10(highest)))
            unit = {"speed": " m/s", "torpedoes": " Lagerraum"}.get(name, "")
            self.unreachable[name] = (
                f"{_FIELDS[name][1]}: höchstens etwa {highest:.0f}{unit} bei Länge "
                f"{_length(self.ship) * self.largest:.0f}.")
            del self.goals[name]

    def cause(self, build: _Build) -> str | None:
        """The goal that asks for the largest ship."""
        needed = {}
        for name in (n for n in self.goals if n != "agility"):
            met = lambda s: self.ratio(name, self.estimate(build, s), above=True) >= 1
            needed[name] = 1.0 if met(1.0) else self.boundary(met, 1.0, self.largest)
        return max(needed, key=needed.get, default=None)

    def fits(self, values, below: float = 1.0) -> bool:
        return all(_reached(n, w, values, self.options.material) <= w * below
                   for n, w in self.limits.items())

    def ratio(self, name: str, values, above: bool = False) -> float:
        return _ratio(name, self.goals[name], values, self.options.material,
                      _ABOVE.get(name, 1.0) if above else 1.0)

    def share(self, name: str, values) -> float:
        """How much of a goal the user sees reached, in steps of 1 %; 1 only if it is met."""
        wanted = self.goals[name]
        if name == "agility" or not wanted:
            share = self.ratio(name, values)
        else:
            share = _reached(name, wanted, values, self.options.material) / wanted
        return 1.0 if share >= 1 else min(round(share, 2), 0.99)

    def rank(self, build: _Build) -> tuple:
        values = build.result.values
        if not self.fits(values):
            over = max(_reached(n, w, values, self.options.material) / max(w, 1e-9)
                       for n, w in self.limits.items())
            return (False, (-over,), 0.0)
        met = tuple(self.share(n, values) for n in self.goals)
        # of equally good ships the one nearest to the size of the hull
        return (True, met, -abs(math.log(build.scale)))

    def best(self) -> _Build:
        return max(self.builds, key=self.rank)

    def boundary(self, holds, low: float, high: float) -> float:
        """The scale in [low, high] from which on `holds` is true; high if it never is."""
        while high / low > 1.003:
            middle = math.sqrt(low * high)
            low, high = (low, middle) if holds(middle) else (middle, high)
        return high

    def cap(self, source: _Build, below: float) -> float:
        """The largest scale that keeps the limits."""
        over = lambda s: not self.fits(self.estimate(source, s), below)
        if not self.limits or not over(self.largest):
            return self.largest
        if over(MIN_SCALE):
            return MIN_SCALE
        return self.boundary(over, MIN_SCALE, self.largest) / 1.003

    def propose(self, source: _Build, below: float) -> float:
        """The scale that the estimate from this build asks for."""
        scale = 1.0
        for name in self.goals:
            if name == "agility":  # a ship is never shrunk for it
                continue
            met = lambda s: self.ratio(name, self.estimate(source, s), above=True) >= 1
            if met(1.0):
                continue
            if name in _PARTS and not self.ratio(name, self.estimate(source, self.largest)):
                # the part is not in the ship at all: a larger one may have room for it
                if source.scale < 2:
                    scale = max(scale, 2.0)
            elif source.result.placed or name == "slots":
                scale = max(scale, self.boundary(met, 1.0, self.largest))
        return min(scale, self.cap(source, below), self.largest)

    def adjustments(self, source: _Build, scale: float) -> dict:
        """Changes to the components that may help what the size alone does not give."""
        if not source.result.placed:
            return {}
        options, found = source.options, {}
        values = self.estimate(source, scale)
        missed = [n for n in self.goals if self.ratio(n, values) < 1]
        if ("slots" in self.goals and self.ratio("slots", source.result.values) < 1
                and "ComputerCore" not in options.select
                and buildable("ComputerCore", options.material)
                and "ComputerCore" not in source.result.placed):
            found["core"] = {"select": {"ComputerCore": True}}
        if "speed" in missed and "Engine" not in options.amounts:
            found["engines"] = {"amounts": {"Engine": "more"}}
        if "agility" in missed:
            turning = {n: "more" for n in ("Gyro", "Thruster") if n not in options.amounts}
            if turning:
                found["turning"] = {"amounts": turning}
        return {k: v for k, v in found.items() if k not in self.tried}

    def run(self) -> _Build:
        switched = {part: True for name, part in _PARTS.items()
                    if self.goals.get(name, 0) > 0 and part not in self.options.select}
        options = self.options
        if switched:
            options = replace(options, select={**options.select, **switched})
        self.build(1.0, options)
        while len(self.builds) < MAX_BUILDS:
            self.drop_unreachable(self.best())
            source = self.best()
            # the last attempt keeps further away from a limit that was not kept yet
            last = len(self.builds) == MAX_BUILDS - 1
            below = 0.93 if last and not self.fits(source.result.values) else _BELOW
            scale = self.propose(source, below)
            # a build of the same components nearer to that size estimates it better
            nearer = min((b for b in self.builds if b.options == source.options),
                         key=lambda b: abs(math.log(b.scale / scale)))
            if nearer is not source:
                source = nearer
                scale = self.propose(source, below)
            changes = self.adjustments(source, scale)
            options = source.options
            for change in changes.values():
                options = replace(options, **{
                    key: {**getattr(options, key), **value} for key, value in change.items()})
            done = self.fits(source.result.values) and all(
                self.ratio(n, source.result.values) >= 1 for n in self.goals)
            built = any(b.options == options and abs(b.scale / scale - 1) < 0.01
                        for b in self.builds)
            # all met: only a clearly smaller ship is worth another build
            if not changes and (built or done and scale >= source.scale * 0.95):
                break
            self.tried |= set(changes)
            self.build(scale, options)
        self.drop_unreachable(self.best())
        return self.best()

    def reason(self, name: str, build: _Build) -> str:
        label = _FIELDS[name][1]
        if name in self.blocked:
            return self.blocked[name]
        if name in self.unreachable:
            return self.unreachable[name]
        if name in self.limits:
            return f"{label}: auch die kleinste mögliche Größe dieser Hülle liegt darüber."
        if self.options.enabled and not build.result.placed and name != "slots":
            return f"{label}: die Hülle hat zu viele Blöcke, für ein Innenleben ist kein Platz."
        if name == "agility":
            first = self.builds[0].result.values
            if self.ratio(name, first) >= 1 or build.scale > 1.01:
                return f"{label}: die für die höheren Vorgaben nötige Größe macht das Schiff träger."
            more = "auch mit mehr Gyroskopen und Steuerdüsen " if "turning" in self.tried else ""
            return (f"{label}: {more}dreht diese Form nicht schnell genug, "
                    "und verkleinert wird dafür nicht.")
        if self.limits and self.cap(build, _BELOW) < min(self.largest, build.scale * 1.05):
            limit = " und ".join(
                {"credits": "das Kostenlimit", "material": "die Materialgrenze"}[n]
                for n in self.limits)
            return f"{label}: {limit} lässt das Schiff dafür nicht groß genug werden."
        if name in _PARTS and not _reached(name, self.goals[name], build.result.values, 0):
            part = "einen nutzbaren Hangar" if name == "fighters" else "nutzbare Torpedoräume"
            return f"{label}: in dieser Form ist kein Platz für {part}."
        return f"{label}: beim Bauen knapp verfehlt."


def build_with_targets(ship: Ship, options: InteriorOptions, targets: Targets,
                       check: Callable[[], None] | None = None) -> TargetResult:
    """The hull with armour and functional blocks in the size that meets the targets best.

    Material and the cost limits are fixed; then slots, fighters, torpedoes, speed and agility
    count in this order. Without targets this is `build_interior`.
    `check` is called before every build and raises to stop.
    """
    wanted = targets.set()
    if not wanted:
        if check:
            check()
        return TargetResult(build_interior(ship, options))
    if not ship.blocks:
        raise ValueError("Das Schiff hat keine Blöcke, Zielvorgaben sind nicht möglich.")
    search = _Search(ship, options, targets, check)
    build = search.run()
    result, scale = build.result, build.scale
    if not search.fits(result.values):
        # no attempt kept the limit: shrink the built ship itself
        smaller = search.cap(build, _BELOW)
        if smaller < scale:
            shrunk = _scaled(result.ship, smaller / scale)
            result = replace(result, ship=shrunk, values=ship_values(shrunk))
            build, scale = _Build(smaller, build.options, result), smaller

    checks = []
    for name, value in wanted.items():
        reached = _reached(name, value, result.values, options.material)
        if name in search.limits:
            met = reached <= value
        elif name == "agility":
            met = _ratio(name, value, result.values, options.material) >= 1
        else:
            met = reached >= value
        checks.append(Check(
            name, value, reached, met, None if met else search.reason(name, build)))

    notes = []
    cause = search.cause(build) if scale > _MUCH_LONGER else None
    if cause:
        notes.append(
            f"Die Vorgabe {_FIELDS[cause][1]} macht das Schiff mehr als {_MUCH_LONGER}-mal so "
            f"lang: {_length(result.ship):.0f} statt {_length(ship):.0f}.")
    elif abs(scale - 1) > 0.005:
        notes.append(
            f"Die Länge ändert sich durch die Zielvorgaben von {_length(ship):.0f} auf "
            f"{_length(result.ship):.0f}.")
    if "core" in search.tried and build.options.select.get("ComputerCore"):
        notes.append("Für die Systemslots ist ein Computerkern eingebaut.")
    if any(build.options.amounts.get(n) != options.amounts.get(n)
           for n in ("Engine", "Gyro", "Thruster")):
        notes.append("Für Tempo oder Wendigkeit sind mehr Antriebsteile eingebaut.")
    if wanted.get("fighters"):
        largest = max(f["volume"] for f in load_data()["round_3"]["fighter_volume"])
        notes.append(
            f"Fighter-Slots zählen kleine Jäger mit {FIGHTER_SPACE:g} Hangarraum, große brauchen "
            f"bis zu {largest:g}.")
    return TargetResult(result, scale, checks, notes, len(search.builds))
