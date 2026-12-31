# Measurements for the interior

As of 28 December 2026, Avorion 2.6, no mods, difficulty Veteran, ships of an AI faction with an ideal crew.
Data: `data/components.json`. Measure again: `mise exec -- uv run python -m avogen.calibration.components` (about 50 s), then `... -m avogen.calibration.component_checks` (about 25 s). The first removes `round_2`, the second adds it again.

All values are those of the ship overview of the game (`CraftStatsOverview`). That settles the units: m/s, m/s², rad/s. The script values `Engine.maxVelocity` and `acceleration` in `measurements.json` are a tenth of them.

## Accuracy

- Round 1: three test ships made of boxes (25 to 70 lengths), largest deviation 0.9 %; slots, crew and places equal.
- Round 2 (`round_2` in the file): a ship with six slanted armor shapes and a ship of 155 lengths with all components. Crew, quarters, academy and cloning places and slots equal; the other values within 0.5 % or the rounding of the display.
- The values of round 2 hold with the rules below (`component_checks.game_values`). `components.predict_ship` and the value model (`interior/values.py`) use the same rules.
- Turn rates of large ships are close to the lower limit of 0.2; there the ships hardly check the formula.

## Formulas

Measured range: thrust 2·10⁶ to 5·10¹¹ (engine cubes with edge 1 to 64); turning with hull cubes of edge 8 and 16 and the test ships up to 155 lengths; block values with cubes of edge 4 to 32; integrity field edge 2 to 16; jump cooldown only below the limit of 90 s.

| Value | Formula | largest error |
|---|---|---|
| Top speed (m/s) | 75 + 100 · ln(1 + thrust / 10⁷), thrust = sum of `thrust` of the engines | 0.23 % |
| Acceleration (m/s²) | thrust / (100 · mass) | 0.04 % |
| Braking (m/s²) | 1 + max(100, dampening / (100 · mass)) + z thrust of all thrusters / (100 · mass) | below the rounding of the display |
| Moment of inertia | I_x = Σ m · (6.25 · (w² + h²) + 100 · (dy² + dz²)), d = distance to the centre of mass | 2·10⁻⁷ (fit to two boxes) |
| Yaw/pitch/roll (rad/s) | min(4, max(0.2; 0.15 · M_a / I_a) + 0.001 · G_a / I_a); M_z = Σ (Fx·\|dy\| + Fy·\|dx\|), the others cyclic; pitch = x, yaw = y, roll = z | 0.03 % (rounding of the display removed) |
| Jump range (sectors) | 1.5 · ln(Σ volume · e^(a(material)/1.5)), for one material a + 1.5 · ln(volume); without a core 4.1 | 0.1 % (also mixed materials) |
| Jump cooldown (s) | min(90; 20.2 + 0.105 · √mass) | 2.4 % |
| Jump energy (J) | 10⁶ · mass | |
| Integrity field | box around the generator, half length per axis = 4.6875 · its edge; every block that reaches into it is protected | all 23 protected blocks of the large ship matched |

**Thrust per axis**
- Thruster: k·V in total, shared in the ratio 1/edge per axis. `look`/`up` do not matter. A flat plate mostly pushes across its face.
- Directional thruster: everything on the axis of `look` (`look // 2`: 0 x, 1 y, 2 z), in both directions.
- Gyro: only turns around the axis of `look` (x pitch, y yaw, z roll). Its position does not matter.
- Engine and thruster: all 24 orientations measured, no value changes. In which direction they visibly push cannot be read on the server.

**Slanted blocks** (armor and hull): The game treats every shape as a box with volume · volume factor in the middle of the block, for mass, centre of mass and inertia. The main evidence is a roll value (measured 0.22; as a box 0.2197, with the true shape 0.2147); the centre of mass cannot be read directly. So the true geometry does not count.

**Hangar:** values, costs and crew belong to the full volume of the box, not to the volume factor 0.2.

## Crew, places, energy

- Need per profession = max(1, Σ volume / value rounded up). Independent of the material.
- Engineers: engine 90, thruster 150, shield 75 volume per person; nobody else.
- Mechanics: hull, quarters, cargo 600; armor 1800; hangar 1500; turret base 900; assembly 225; everything else 300.
- Places in quarters: 4 + volume / 1.9 rounded down. Academy: volume / 9.5 places. Cloning pods: volume / 1.9 places. Rounding down happens once over the total volume, not per block (five quarters of 8: 25 places, not 24).
- Base values per ship: 4 places, 5·10⁸ W, 2·10¹⁰ J.
- Idle use per volume is `energy_required` in the file; academy 5·10⁶ W and cloning pod 1.5·10⁷ W per place. Engines only use energy when they push (`energy_drain`).

## Energy

**Rule: production must at least cover the sum of `energy_required` of all blocks** (thrusters included, engines 0). `energy_drain` of the engines does not have to be covered for thrust, speed and turning.

Share of the value at full supply, by production / idle use (storage empty):

| Ship | Production | Yaw | Thrust and speed |
|---|---|---|---|
| only thrusters | 0.1 / 0.5 / 0.9 | 8 % / 49 % / 90 % | no engine |
| mixed | 0.25 / 0.5 | 5 % / 86 % | 0 (top speed 0) |
| mixed | 0.75 | 100 % | 44 % |
| mixed | 0.9 | 100 % | 100 % |
| all three | from 1.02 | 100 % | 100 % |

- Engines lose their power before thrusters. At 0.9 neither lacks anything, so other consumers are probably hit first; which ones is not measured. The order only holds for these mixtures.
- Braking, shield capacity, jump range, slots and integrity field stayed the same. Recharging of the shield could not be measured.
- Boosting: could not be measured. The AI ships never drew more than when idle.

## Materials that can be built

Measured with `BlockPlan:forceMaterial` (the game replaces blocks that cannot be built).

| Block | Materials (0 iron … 6 avorion) |
|---|---|
| Hull, engine, thrusters, gyro, quarters, cargo, torpedo storage/launcher, assembly, turret base | all |
| Armor | iron, titanium, trinium, ogonite |
| Inertia dampener | iron, avorion |
| Generator, energy container | from titanium on |
| Integrity field | titanium, naonite, trinium, xanion, avorion |
| Shield generator, hyperspace core | naonite, trinium, xanion, avorion |
| Computer core | trinium, xanion, avorion |
| Hangar, academy | from trinium on |
| Cloning pod | from xanion on |
| Transporter | xanion, avorion |

So ogonite (5) offers neither shield, integrity field, hyperspace core, computer core nor transporter.

## Free faces

| Block | Result |
|---|---|
| Engine, thrusters | Values stay even when completely covered (cube of edge 8) |
| Hangar | With plates on whole faces: a starting point only if the front or back (axis `look × up`) is free. With the back covered, a 2×2 plate in front of the 8×8 gate or a wall 40 away was enough to prevent any starting point. A plate beside the gate gave a starting point on a side face (unexplained). So: leave everything free in front of a gate up to the edge of the ship |
| Torpedo launcher | unknown. The script API shows no difference; the text in the game asks for "accessible" ramps |

## Unknown

See `unknown` and `round_2.unknown` in `data/components.json`: range of the transporter (needs the subsystem), active torpedo tubes, turret slots (come from systems), how covered engines look in the client, energy when boosting, player ships, slot limit per material, duration of training and cloning.

## Fighters and torpedoes (`round_3`)

- A fighter takes diameter³ of hangar space; diameter 1 to 2, so 1 to 8 (1.5: 3.375). Confirmed at the hangar.
- A torpedo takes body size × warhead size; one sample at the storage confirms it (25).
- Bodies: Orca 1; Hammerhead, Ocelot 1.5; Stingray, Lynx, Osprey 2.5; Panther, Eagle 3.5; Hawk 5.
- Warheads: Nuclear, Neutron, Fusion 1; Tandem, Kinetic 1.5; Ion, Plasma 2; Sabot, EMP 3; Anti-Matter 5.

Measure again: `mise exec -- uv run python -m avogen.calibration.stores`.
