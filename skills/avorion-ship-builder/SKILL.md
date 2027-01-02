---
name: avorion-ship-builder
description: Builds a ship for the game Avorion in conversation - asks what is wanted, models the hull from basic shapes, adds interior and turrets, tests it on the game's server, shows pictures and a 3D view, and saves the XML for the game. Use when someone wants an Avorion ship from pictures or a description, or wants to change a ship built this way.
license: MIT
compatibility: Needs uv and an AI tool that can look at pictures and run commands. The test in the game needs an installed Avorion.
metadata:
  version: "2.1.0"
---

# Build an Avorion ship

You model the hull as a Python script made of basic shapes; the code that comes with this skill turns
it into a playable ship. Keep answers short and **reply in the language of the user**; the commands
print English, so translate what you pass on.

**Commands:** `<SKILL>` is the folder of this file (absolute path).

```
uv run --locked --project "<SKILL>" avorion-ship-builder <command> ...
```

If `uv` is missing, ask the user to install it (https://docs.astral.sh/uv/). `avorion-ship-builder check`
says whether the game is found (otherwise set the environment variable `AVORION_DIR`). You do not need to
read the source code; all you need is here and in [settings.md](references/settings.md).

## 1. Ask

Only ask what the picture or text does not already say, all in one round, each with a suggestion:

- Class: fighter, freighter, warship, miner
- Length (fighters 20–30 m, large ships 60–120 m) and material (default titanium). If several are
  available, give them all as a list, the one for most of the ship first: `["Trinium", "Xanion"]`.
  Turret bases are always made of the highest one.
- **First ship of a game** (starter ship, little money, only iron and titanium): titanium is scarce, so
  take `"material": ["Iron", "Titanium"]`, 15–25 m and `"targets": {"max_titanium": 2500}` (2000–3000 is
  fine) unless the user names other limits. Tell the user the amounts from the line "Material".
- Wishes: maximum cost, system slots, speed, agility, torpedoes, fighter slots, weapons

Without a picture, suggest shape and colours in two or three sentences. If your tool has a function for
questions, use it. If there is nobody to ask, take your suggestions and name them at the end.

## 2. Model

`avorion-ship-builder new ships/<name>` creates `ships/<name>/ship.py`; copy the template pictures next
to it. With templates, read off the measurements first: 10 pixels = 1 unit is handy, the scale is free.
Axes: **bow +z, up +y, left (port) +x**, middle x = 0.

```python
from avogen.model.parts import Model, circle, rounded

m = Model("c0c4c8", raster=.05)                # base colour; raster in model units, about length/450
m.tube("z", [(-10, 0, 0, 1), (-4, 0, 0, 2), (5, 0, 0, 2)])  # round: (z, centre x, y, radius[, radius y])
m.ball((0, 0, 5), 2, "3080ff", "glass", keep="+z")   # sphere or (rx, ry, rz); keep: only that half
m.prism("y", circle(0, -4, 6, sides=24), 1.8, 2.4)   # outline along an axis, from, to
m.prism("y", [(1.8, -6), (1.8, 0), (7, -5), (7, -7)], -.3, .3, mirror=True)   # wings (x, z)
m.box((-.9, .9), (2, 2.6), (-3, 2), round=(.6, .5, 2), flat="-y")   # box with rounded edges
m.box((-.5, .5), (-.5, .5), (-10.4, -10), "20a0ff", "glow")   # glow at the stern -> engine
m.paint((-9, 9), (-9, 9), (-3, -2.6), "aa2020")      # colour (kind=: also the kind) in a region
m.cut((-.5, .5), (1.5, 3), (0, 1))             # cut out; cut_prism works like prism
m.box((-.8, .8), (1.9, 2.6), (-4.8, -3.2))     # flat base for the turret
m.turret(0, 2.6, -4, 1)                        # centre of the top face, size; side="-y" faces down

ship = {"length": 30, "ship_class": "fighter", "material": "Titanium"}
templates = {"front": "front.png", "top": "top.png"}   # view -> picture
```

- Corners of an outline are given in the order of the other axes: along y (x, z), along x (y, z), along
  z (x, y). Concave outlines are allowed. `mirror=True` builds the other side as well.
- After the measurements all shapes take `color`, `kind` (`hull`, `glow`, `glass`) and `mirror=True`;
  `tube` also takes `sides=`, `step=`. At most 8 colours.
- `box(..., round=r)` rounds all edges and corners; `round=(rx, ry, rz)` sets how far the curve reaches
  along each axis: a large `rz` gives a long, curved bow. `flat="-z -y"` keeps these sides whole, for
  engines or where the part stands on something. `rounded(outline, radius, steps=2)` rounds the corners
  of an outline for `prism`; radius is one number or one per corner (0 stays sharp).
- Views: front, back, left, right, top, bottom; angled: front left, back left, bottom left.
  Only list an angled picture where the direction fits, otherwise leave it out.
- `length` is only the length from bow to stern.

**Your own designs: curved, not blocky.** Without a template, and unless the user wants something else
(angular, brick-like, stealth):

- No bare box for anything large. Main body: `box(round=...)` with a long curve to the bow, `tube`, or
  `prism` with a `rounded` outline. Superstructures, nacelles and bridges get rounded edges as well.
- Let the outline change along the ship: narrow bow, widest behind the middle, drawn in at the stern.
  No hull that is one straight-sided wedge.
- No staircase of equal terraces: two levels at most, each clearly shorter and narrower than the one
  below and with a long slope to the bow (`rz` a third of its length).
- Put rounded parts on a flat side with their own side `flat`, so that whole faces touch. Pushed into a
  curve they splinter; "Blocks overlap" when building comes from that.

**To make it good:**

- What comes first stays; later parts only fill free space. Main body first.
- Attach parts to **flat sides** instead of pushing round ones into each other; that saves hundreds of
  blocks. A tube (12 corners) is flat within ±0.268 r on each side, a sphere on a square of ±0.268 r.
  Domes on domes: radius at most 0.266 × that of the one below. Keep the radius of a tube constant where
  a pylon is attached.
- **Do not put slanted edges next to or through each other** (frames of slanted bars, slanted parts
  across curves): that breaks into thousands of splinters and takes long. Instead use one common outline
  per layer, layers on top of each other on a full plate, or a little distance.
- `paint` cuts blocks apart, so use it sparingly.
- Tapered tubes have fine steps; a larger `step=` means fewer blocks.
- **Detail by material.** Iron and titanium have no shield, so blocks get hit and small ones break off:
  few large blocks, no thin fins, antennas or rings, hull up to about 800 blocks; `build` also divides
  the interior more coarsely there. With a shield (naonite, trinium, xanion, avorion) the ship has to be
  clearly more detailed: hull at least 1000 blocks, better 1500 to 2000, 2600 at most; under 30 m length
  at least 600. `preview` and `build` say when details are missing.
- **Free line of fire.** Turrets fire to the bow: never put one right behind a wall, bridge, fin or
  another turret. Put them ahead of superstructures, at the edge of a level, higher than what lies ahead
  or side by side. `preview` and `build` name turrets with hull or another turret ahead of them; move
  these. Keep the base clear of walls beside it, too.
- Put turrets on a flat box a little larger than the turret. Size in model units, about 1 to 3 m in the
  finished ship. Small turrets for point defence and lasers are added by `build` on their own.
- One thick body in the middle beats several thin ones: cargo becomes one large block, as every block
  loses room to its walls. Freighters need a long, wide, high middle part without cuts.
- Thick, solid bodies inside: engines, gyros and quarters need room. Leave a free, flat face at the stern
  for the engines. Glow only counts as an engine close to the rearmost point of the ship; if wings reach
  further back, the hull needs a large flat stern plate.
- With a shield, add details that can be seen, made with loops: panel seams, stepped rings around
  engines and turret bases, rows of inlets and vents, rows of windows, stripes, hatches, sensors and
  antennas, pipes along the hull. Let them sit with full faces on flat sides, spread them over top,
  sides, bottom and stern, and keep them out of the line of fire. Never split blocks just to raise the
  number.

`avorion-ship-builder preview ships/<name>/ship.py` makes `hull.png` in seconds, with the templates next
to the views. Open the picture, compare outline, proportions and colours, and improve, usually in two or
three rounds; collect several changes per round. Detail: `--views "front left" --center x y z --width 20`,
in metres of the finished ship centred on 0. "A part is loose" names the place in model units: it touches
nothing.

## 3. Build

`avorion-ship-builder build ships/<name>/ship.py` takes about a minute and writes `ship.xml`, `ship.png`
and the values. If it takes minutes, the raster is too fine. Check:

- Turning time: fighters about 7 s, others about 12 s, very large ships longer. Agility comes before armor
  and speed. Too sluggish: `"amounts": {"Gyro": "more", "Thruster": "more"}`, `"armor": "low"`, or model
  outer parts thinner.
- Too expensive: `max_credits` makes the ship smaller. If the length should stay, model the hull slimmer
  or flatter; do not try out many variants of the settings.
- Material: does the line "Material" fit what the user has? For one that is scarce set `max_titanium` and
  so on, or put a cheaper one first in `material`.
- Energy below 100 %, the crew fits into the quarters, targets met, notes read.

## 4. Test

`avorion-ship-builder test ships/<name>/ship.xml` loads the ship on a separate server of the game and
compares it with the calculation. Turn rates there are those of AI ships and higher; tell the user the
ones from `build`. Never stop a running Avorion or a server of the user. This is not a test flight: say
honestly that nobody has seen the ship in the game. Without the game, skip this step and say so.

## 5. Show and save

`avorion-ship-builder show ships/<name>/ship.xml` writes `view.html` next to it, a 3D view with the
textures of the installed game, and opens it in the browser. Always do this at the end, also after
changes. If your tool has its own browser window, open it there and call the command with `--no-browser`.
Also show `ship.png` in the conversation; without a screen only that. The textures belong to the makers
of the game: never commit, upload or publish `view.html`.

Add the most important values and which wishes are not fulfilled. Make changes in the script and repeat
from step 2. When the user is happy:

`avorion-ship-builder save ships/<name>/ship.xml "<Name>"` puts it into the ship folder of the game;
nothing there is ever overwritten (it becomes "Name (2)" instead).
