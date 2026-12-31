"""Target values: the finished hull is scaled, and components adjusted, until the built ship
gives what the user asks for.

A scaled copy of a built ship is a good and cheap estimate of the ship built at that size, so
one build is followed by a search on copies and a build at the size found. The numbers in the
result are always those of a ship that was really built.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from avogen.interior.layout import Analysis, InteriorResult, build_interior
from avogen.interior.options import MATERIALS, InteriorOptions, buildable
from avogen.interior.values import Resized, load_data, ship_values
from avogen.shipfile import Ship

# slots a player can use with the building knowledge of each material (buildingknowledgeutility.lua)
KNOWLEDGE = (4, 5, 6, 8, 10, 12, 15)
# hangar space of the smallest fighter (measured in the game: diameter cubed)
FIGHTER_SPACE = float(min(f["volume"] for f in load_data()["round_3"]["fighter_volume"]))
# rad/s about the slowest of the three axes
AGILITY = {"low": 0.2, "medium": 0.5, "high": 1.0}
AGILITY_WORDS = {"low": "träge", "medium": "mittel", "high": "wendig"}
MAX_BUILDS = 4
# the search stays between these lengths, or at the chosen one if that is outside
MIN_LENGTH, MAX_LENGTH = 5.0, 1000.0
# what the search aims for above a minimum and below a limit, as the estimate is not exact
_ABOVE = {"slots": 1.03, "fighters": 1.04, "torpedoes": 1.04, "speed": 1.005}
_BELOW = 0.98
# growth from which a note names the target that asks for it
_MUCH_LONGER = 5
# sizes to try for the ship with fitted turret bases, which weighs a little more or less
_REFITS = (1.0, 0.985, 1.015)
# in this order: a later one never costs an earlier one
_ORDER = ("slots", "fighters", "torpedoes", "speed", "agility")
_FIELDS = {
    "credits": ("max_credits", "Kosten", 1e15), "material": ("max_material", "Materialmenge", 1e15),
    "slots": ("min_slots", "Systemslots", 1000), "fighters": ("min_fighters", "Fighter-Slots", 1e5),
    "torpedoes": ("min_torpedoes", "Torpedos", 1e7), "speed": ("min_speed", "Tempo", 1e5),
    "agility": ("min_agility", "Wendigkeit", 100),
}
# one limit per resource, in the order of the material numbers
RESOURCES = ("iron", "titanium", "naonite", "trinium", "xanion", "ogonite", "avorion")
_FIELDS |= {name: (f"max_{name}", f"Menge {label}", 1e15)
            for name, label in zip(RESOURCES, MATERIALS)}
_LIMITS = {
    "credits": "das Kostenlimit", "material": "die Materialgrenze",
    **{name: f"die Grenze für {label}" for name, label in zip(RESOURCES, MATERIALS)},
}
# changes to the components that help with a goal
_ADJUST = {"slots": ("ComputerCore",), "speed": ("Engine",), "agility": ("Gyro", "Thruster")}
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
    max_material: float | None = None  # all resources together
    max_iron: float | None = None
    max_titanium: float | None = None
    max_naonite: float | None = None
    max_trinium: float | None = None
    max_xanion: float | None = None
    max_ogonite: float | None = None
    max_avorion: float | None = None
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
    name: str  # credits, material, one of RESOURCES, slots, fighters, torpedoes, speed or agility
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
    if name in RESOURCES:
        return values.by_material[RESOURCES.index(name)]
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


def _dots(number: float) -> str:
    return f"{number:,.0f}".replace(",", ".")


@dataclass
class _Build:
    scale: float
    options: InteriorOptions
    result: InteriorResult
    probe: str | None = None  # built at the end of the range to test this target
    resized: Resized | None = None

    def at(self, scale: float):
        """Estimate of the ship built in another size."""
        if scale == self.scale:
            return self.result.values
        self.resized = self.resized or Resized(self.result.ship)
        return self.resized.at(scale / self.scale)


class _Search:
    def __init__(self, ship: Ship, options: InteriorOptions, targets: Targets,
                 check: Callable[[], None] | None = None):
        self.ship, self.options, self.check = ship, options, check
        wanted = targets.set()
        self.limits = {n: wanted[n] for n in _LIMITS if n in wanted}
        self.blocked = _impossible(options, targets)
        self.goals = {n: wanted[n] for n in _ORDER if n in wanted and n not in self.blocked}
        length = max(_length(ship), 1e-9)
        self.smallest = min(MIN_LENGTH / length, 1.0)
        self.largest = max(MAX_LENGTH / length, 1.0)
        self.analysis = Analysis()
        self.builds: list[_Build] = []
        self.count = 0
        self.tried: set[str] = set()  # goals that components were adjusted for
        self.unreachable: dict[str, str] = {}  # reason of targets that no size gives
        self.broken: list[str] = []  # limits that no size keeps: the ship does not grow

    def build(self, scale: float, options: InteriorOptions, probe: str | None = None) -> _Build:
        if self.check:
            self.check()
        result = build_interior(_scaled(self.ship, scale), options, self.analysis)
        self.count += 1
        self.builds.append(_Build(scale, options, result, probe))
        return self.builds[-1]

    def nearest(self, scale: float, options: InteriorOptions) -> _Build | None:
        """The build of these components that is nearest to the size."""
        return min((b for b in self.builds if b.options == options),
                   key=lambda b: abs(math.log(b.scale / scale)), default=None)

    def variants(self) -> list[InteriorOptions]:
        """The sets of components built so far."""
        found = []
        for build in self.builds:
            if build.options not in found:
                found.append(build.options)
        return found

    def adjusted(self, options: InteriorOptions, goal: str) -> InteriorOptions:
        """The components with more of what helps the goal, unless the user has decided."""
        parts = _ADJUST.get(goal, ())
        if goal == "slots":
            parts = [n for n in parts if n not in options.select and buildable(n, options.material)]
            return replace(options, select={**options.select, **dict.fromkeys(parts, True)})
        parts = [n for n in parts if n not in options.amounts]
        return replace(options, amounts={**options.amounts, **dict.fromkeys(parts, "more")})

    def drop(self, name: str) -> None:
        self.goals.pop(name, None)
        self.limits.pop(name, None)
        self.builds = [b for b in self.builds if b.probe != name]

    def test_limits(self, final: bool = False) -> tuple | None:
        """Give up limits that not even the smallest ship keeps. Returns (scale, options,
        target) of a build that is needed to know, unless `final`."""
        for name, limit in list(self.limits.items()):
            source = self.nearest(self.smallest, self.start)
            reached = _reached(name, limit, source.at(self.smallest), self.options.material)
            if reached <= limit:
                continue
            if source.scale != self.smallest and not final:
                return self.smallest, self.start, name
            length = f"{_length(self.ship) * self.smallest:.3g}".replace(".", ",")
            self.unreachable[name] = (
                f"{_FIELDS[name][1]}: auch bei Länge {length} "
                f"sind es noch {_dots(reached)}, das Schiff wird dafür nicht verkleinert.")
            self.broken.append(name)
            self.drop(name)
        return None

    def test_goals(self) -> tuple | None:
        """Give up goals that even the largest size misses, they must not make the ship grow.
        Returns like `test_limits`."""
        for name in [n for n in self.goals if n != "agility"]:
            sources = [b for b in (self.nearest(self.largest, o) for o in self.variants())
                       if b.result.placed]
            values = [b.at(self.largest) for b in sources]
            ratios = [self.ratio(name, v) for v in values]
            if not ratios or max(ratios) >= 1 or name in _PARTS and not max(ratios):
                continue  # reachable, or the part is not in the ship yet
            options = self.adjusted(self.start, name)
            if options not in self.variants():
                return self.largest, options, name
            highest = max(_reached(name, self.goals[name], v, self.options.material)
                          for v in values)
            if highest >= 1000:  # three leading digits are as exact as this is
                step = 10 ** (int(math.log10(highest)) - 2)
                highest = highest // step * step
            unit = {"speed": " m/s", "torpedoes": " Lagerraum"}.get(name, "")
            self.unreachable[name] = (
                f"{_FIELDS[name][1]}: höchstens etwa {int(highest)}{unit} bei Länge "
                f"{_length(self.ship) * self.largest:.0f}.")
            self.drop(name)
        return None

    def needed(self, name: str, source: _Build) -> float:
        """The scale from 1 on that a goal asks for."""
        met = lambda s: self.ratio(name, source.at(s), above=True) >= 1
        return 1.0 if met(1.0) else self.boundary(met, 1.0, self.largest)

    def cause(self, build: _Build) -> str | None:
        """The goal that asks for the largest ship."""
        needed = {n: self.needed(n, build) for n in self.goals if n != "agility"}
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

    def rank(self, values, scale: float) -> tuple:
        if not self.fits(values):
            over = max(_reached(n, w, values, self.options.material) / max(w, 1e-9)
                       for n, w in self.limits.items())
            return (False, (-over,), 0.0)
        met = tuple(self.share(n, values) for n in self.goals)
        # of equally good ships the one nearest to the size of the hull
        return (True, met, -abs(math.log(scale)))

    def best(self) -> _Build:
        # the smallest ship was only built to test a limit
        return max(self.builds, key=lambda b: (
            self.fits(b.result.values), b.probe not in _LIMITS,
            self.rank(b.result.values, b.scale)))

    def boundary(self, holds, low: float, high: float) -> float:
        """The scale in [low, high] from which on `holds` is true; high if it never is."""
        while high / low > 1.003:
            middle = math.sqrt(low * high)
            low, high = (low, middle) if holds(middle) else (middle, high)
        return high

    def cap(self, source: _Build, below: float, limits=None) -> float:
        """The largest scale that keeps the limits."""
        limits = self.limits if limits is None else limits
        over = lambda s: any(
            _reached(n, self.limits[n], source.at(s), self.options.material)
            > self.limits[n] * below for n in limits)
        if not limits or not over(self.largest):
            return self.largest
        if over(self.smallest):
            return self.smallest
        return max(self.boundary(over, self.smallest, self.largest) / 1.003, self.smallest)

    def propose(self, source: _Build, below: float) -> float:
        """The scale that the estimate from this build asks for."""
        scale = 1.0
        for name in self.goals if not self.broken else ():
            if name == "agility":  # a ship is never shrunk for it
                continue
            if name in _PARTS and not self.ratio(name, source.at(self.largest)):
                # the part is not in the ship at all: a larger one may have room for it
                if source.scale < 2:
                    scale = max(scale, 2.0)
            elif source.result.placed or name == "slots":
                scale = max(scale, self.needed(name, source))
        return min(scale, self.cap(source, below), self.largest)

    def plan(self) -> tuple[_Build, float]:
        """The most promising components built so far: (build to estimate from, scale)."""
        plans = []
        # the last attempt keeps further away from a limit that was not kept yet
        last = self.count == MAX_BUILDS - 1
        for options in self.variants():
            source = max((b for b in self.builds if b.options == options),
                         key=lambda b: self.rank(b.result.values, b.scale))
            below = 0.93 if last and not self.fits(source.result.values) else _BELOW
            scale = self.propose(source, below)
            # a build nearer to that size estimates it better
            nearer = self.nearest(scale, options)
            if nearer is not source:
                source = nearer
                scale = self.propose(source, below)
            plans.append((source, scale))
        return max(plans, key=lambda p: self.rank(p[0].at(p[1]), p[1]))

    def adjustments(self, source: _Build, scale: float) -> list[str]:
        """Goals that other components may help where the size alone does not."""
        if not source.result.placed or self.broken:
            return []
        values = source.at(scale)
        # the core is small: it helps before the ship has to grow
        missed = [n for n in self.goals if n in _ADJUST and n not in self.tried
                  and self.ratio(n, source.result.values if n == "slots" else values) < 1]
        return [n for n in missed if self.adjusted(source.options, n) != source.options
                and not (n == "slots" and "ComputerCore" in source.result.placed)]

    def run(self) -> _Build:
        switched = {part: True for name, part in _PARTS.items()
                    if self.goals.get(name, 0) > 0 and part not in self.options.select}
        self.start = self.options
        if switched:
            self.start = replace(self.options, select={**self.options.select, **switched})
        first = self.build(1.0, self.start)
        while self.count < MAX_BUILDS:
            probe = self.test_limits() or not self.broken and self.test_goals()
            if probe:
                self.build(*probe)
                continue
            if self.broken and not self.limits:
                return first
            source, scale = self.plan()
            changes = self.adjustments(source, scale)
            options = source.options
            for goal in changes:
                options = self.adjusted(options, goal)
            done = self.fits(source.result.values) and all(
                self.ratio(n, source.result.values) >= 1 for n in self.goals)
            built = any(b.options == options and abs(b.scale / scale - 1) < 0.01
                        for b in self.builds)
            # all met: only a clearly smaller ship is worth another build
            if built or not changes and done and scale >= source.scale * 0.95:
                break
            self.tried |= set(changes)
            self.build(scale, options)
        self.test_limits(final=True)
        if self.broken and not self.limits:
            return first
        if not self.broken:
            self.test_goals()
        build = self.best()
        if self.fits(build.result.values):
            return build
        # no attempt kept the limits: shrink a built ship itself
        build, scale = self.plan()
        shrunk = _scaled(build.result.ship, scale / build.scale)
        return _Build(scale, build.options,
                      replace(build.result, ship=shrunk, values=ship_values(shrunk)))

    def binding(self, name: str, build: _Build) -> str:
        """The limits that keep the ship from the size for a goal, with their verb; empty if
        none does."""
        caps = {n: self.cap(build, _BELOW, [n]) for n in self.limits}
        lowest = min(caps.values(), default=math.inf)
        wanted = max(self.needed(name, build), build.scale * 1.05)
        if lowest >= min(self.largest, wanted):
            return ""
        names = [_LIMITS[n] for n, cap in caps.items() if cap <= lowest * 1.01]
        return f"{' und '.join(names)} {'lassen' if len(names) > 1 else 'lässt'}"

    def reason(self, name: str, build: _Build) -> str:
        label = _FIELDS[name][1]
        if name in self.blocked:
            return self.blocked[name]
        if name in self.unreachable:
            return self.unreachable[name]
        if name in self.limits:
            return f"{label}: die kleinste mögliche Größe dieser Hülle liegt knapp darüber."
        if self.options.enabled and not build.result.placed and name != "slots":
            return f"{label}: die Hülle hat zu viele Blöcke, für ein Innenleben ist kein Platz."
        if self.broken:
            limit = _LIMITS[self.broken[0]]
            return (f"{label}: {limit} ist nicht einzuhalten, "
                    "das Schiff wird deshalb nicht vergrößert.")
        if name == "agility":
            met = lambda scale: any(self.ratio(name, b.at(scale)) >= 1 for b in self.builds
                                    if b.probe is None)
            if met(build.scale):
                return (f"{label}: die nötigen Gyroskope und Steuerdüsen nehmen den höheren "
                        "Vorgaben den Platz.")
            if met(1.0):
                return f"{label}: die für die höheren Vorgaben nötige Größe macht das Schiff träger."
            more = "auch mit mehr Gyroskopen und Steuerdüsen " if name in self.tried else ""
            return (f"{label}: {more}dreht diese Form schon in der gewählten Größe nicht schnell "
                    "genug, und verkleinert wird dafür nicht.")
        limit = self.binding(name, build)
        if limit:
            return f"{label}: {limit} das Schiff dafür nicht groß genug werden."
        if name in _PARTS and not _reached(name, self.goals[name], build.result.values, 0):
            part = "einen nutzbaren Hangar" if name == "fighters" else "nutzbare Torpedoräume"
            return f"{label}: in dieser Form ist kein Platz für {part}."
        return f"{label}: beim Bauen knapp verfehlt."


def build_with_targets(ship: Ship, options: InteriorOptions, targets: Targets,
                       check: Callable[[], None] | None = None,
                       fitted: Callable[[Ship], Ship] = lambda ship: ship) -> TargetResult:
    """The hull with armour and functional blocks in the size that meets the targets best.

    Material and the cost limits are fixed; then slots, fighters, torpedoes, speed and agility
    count in this order. Without targets this is `build_interior`.
    `check` is called before every build and raises to stop. `fitted` gives a hull what does not
    grow with it; the ship is built with that once its size is found.
    """
    wanted = targets.set()
    if not wanted:
        if check:
            check()
        return TargetResult(build_interior(fitted(ship), options))
    if not ship.blocks:
        raise ValueError("Das Schiff hat keine Blöcke, Zielvorgaben sind nicht möglich.")
    search = _Search(ship, options, targets, check)
    build = search.run()

    def meets(name: str, value, values) -> bool:
        reached = _reached(name, value, values, options.material)
        if name in _LIMITS:
            return reached <= value
        if name == "agility":
            return _ratio(name, value, values, options.material) >= 1
        return reached >= value

    met = {n for n, value in wanted.items() if meets(n, value, build.result.values)}
    notes = []
    for factor in _REFITS:
        hull = _scaled(ship, build.scale * factor)
        final = fitted(hull)
        if final is hull:
            break
        if check:
            check()
        other = build_interior(final, build.options)
        if all(meets(n, wanted[n], other.values) for n in met):
            build = _Build(build.scale * factor, build.options, other)
            break
    else:
        notes.append("Wegen der Zielvorgaben passen die Turmbasen nicht genau auf Geschützgrößen.")
    result, scale = build.result, build.scale

    checks = [
        Check(name, value, _reached(name, value, result.values, options.material), name in met,
              None if name in met else search.reason(name, build))
        for name, value in wanted.items()]

    cause = search.cause(build) if scale > _MUCH_LONGER else None
    if cause:
        notes.append(
            f"Die Vorgabe {_FIELDS[cause][1]} macht das Schiff mehr als {_MUCH_LONGER}-mal so "
            f"lang: {_length(result.ship):.0f} statt {_length(ship):.0f}.")
    elif abs(scale - 1) > 0.005:
        notes.append(
            f"Die Länge ändert sich durch die Zielvorgaben von {_length(ship):.0f} auf "
            f"{_length(result.ship):.0f}.")
    if (build.options.select.get("ComputerCore") and not options.select.get("ComputerCore")):
        notes.append("Für die Systemslots ist ein Computerkern eingebaut.")
    if any(build.options.amounts.get(n) != options.amounts.get(n)
           for n in ("Engine", "Gyro", "Thruster")):
        notes.append("Für Tempo oder Wendigkeit sind mehr Antriebsteile eingebaut.")
    if wanted.get("fighters"):
        largest = max(f["volume"] for f in load_data()["round_3"]["fighter_volume"])
        notes.append(
            f"Fighter-Slots zählen kleine Jäger mit {FIGHTER_SPACE:g} Hangarraum, große brauchen "
            f"bis zu {largest:g}.")
    return TargetResult(result, scale, checks, notes, search.count)
