# Generated ships checked in the game (28 December 2026)

Twelve ships: from the hulls "Neu6 Falke" (6) and "Neu7 Falke" (7) one fighter, freighter, warship and miner each in titanium, a warship in trinium with everything, and a freighter in avorion. Loaded and flown briefly on the calibration server.

## Result

- **Loading:** Every ship has all its blocks, with the same type, material, colour, size and orientation. For boxes without a direction (hull, engine and so on) the game sets the default orientation; slopes, gyro, hangar and torpedo launcher keep theirs (all 24 orientations checked for slope and gyro).
- **Pairs of slopes with overlapping bounding boxes** (94 and 29): they stay. The server API offers no validity check; even two blocks in the same place load without complaint. Whether build mode accepts the pairs is therefore open.
- **Connection:** The game's own check (`reassignParents`) finds no loose parts in any ship (a control plan with a gap is reported). After the flight the number of blocks is the same, no debris. The ships were invulnerable and did not hit anything.
- **Flight:** Top speed is reached with an ideal crew. Turn rates are the values of the ship overview (the server does not physically carry out a turn).
- **Values:** Slots, engineers, mechanics and crew places are exact. Everything except the material is within 4 % (material: see below, fixed since). Energy is positive everywhere.

| Ship | Blocks (sent = loaded) | Largest deviation | Without material | Slots | Crew / places | Energy produced / idle | Speed m/s |
|---|---|---|---|---|---|---|---|
| Neu6/fighter-titan | 1978 | resources 4.9 % (19575 instead of 20593) | money 1.1 % | 5 | 8 / 26 | 7.57 / 2.88 GW | 459 |
| Neu6/freighter-titan | 1929 | resources 5.2 % (18278 instead of 19272) | money 1.3 % | 5 | 5 / 26 | 5.29 / 1.92 GW | 379 |
| Neu6/warship-titan | 1934 | resources 5.3 % (17964 instead of 18971) | money 1.4 % | 4 | 5 / 24 | 6.03 / 1.59 GW | 365 |
| Neu6/miner-titan | 1867 | resources 5.0 % (17783 instead of 18729) | money 1.4 % | 5 | 5 / 28 | 5.33 / 2.16 GW | 377 |
| Neu6/warship-trinium-all | 1948 | resources 4.0 % (24042 instead of 25054) | torpedoes 2.2 % | 4 | 5 / 14 | 4.78 / 2.38 GW | 316 |
| Neu6/freighter-avorion | 1951 | resources 4.1 % (23768 instead of 24780) | money 0.3 % | 5 | 5 / 24 | 10.32 / 2.90 GW | 376 |
| Neu7/fighter-titan | 1887 | resources 5.2 % (19075 instead of 20123) | money 1.1 % | 5 | 9 / 28 | 8.00 / 2.80 GW | 467 |
| Neu7/freighter-titan | 1850 | resources 5.3 % (18359 instead of 19394) | money 1.3 % | 5 | 5 / 27 | 5.72 / 2.06 GW | 387 |
| Neu7/warship-titan | 1766 | resources 5.9 % (16275 instead of 17291) | money 1.5 % | 5 | 5 / 23 | 5.57 / 1.49 GW | 360 |
| Neu7/miner-titan | 1730 | resources 6.5 % (14140 instead of 15119) | money 1.7 % | 5 | 5 / 22 | 4.07 / 1.48 GW | 357 |
| Neu7/warship-trinium-all | 1959 | resources 4.5 % (23396 instead of 24506) | torpedoes 3.8 % | 5 | 5 / 15 | 4.49 / 2.33 GW | 320 |
| Neu7/freighter-avorion | 1876 | resources 4.2 % (23911 instead of 24949) | money 0.3 % | 5 | 5 / 24 | 10.36 / 2.98 GW | 375 |

"Without material": largest deviation of the other values.

## Hangar and torpedoes

- Hangar (only in the two trinium ships): starting point 0.75 in front of the +z face of the hangar block, everything in front of it is free.
- Torpedo storage: the space is right (deviation up to 3.8 %, the game shows whole numbers).
- Torpedo launchers: per launcher block one tube has a different capacity (8 or 14 instead of 15). What the number means is not known.

## Left and right

In its matrices the game calls **+x "right"** (right = +x, up = +y, look = +z; `MatrixLookUp` as well). In the view of that time (three.js, right-handed) +x is on the **left** when looking from stern to bow. If the game also shows +x on the right of the screen, that view is mirrored. The server draws nothing, so this is **a hint, not proof**.

## Fixed deviation

**Material and price** (`src/avogen/interior/values.py`, `compute`): The game rounds `money` and `resources` **up per block**. The sum of `ceil(k · volume)` is exact to the unit (four ships recalculated); the earlier sum without rounding was about 1000 too low per ship (about 0.5 per block), 4 to 6.5 % for the material and up to 1.7 % for the price. Since b6919b8 the value model rounds the same way; material and price of all twelve ships are exact with it.

## Unknown

- Acceptance in build mode (especially the overlapping bounding boxes).
- Left and right on the screen.
- Behaviour under fire, in collisions and when boosting.
- Launching fighters and torpedoes itself.

Check again: `mise exec -- uv run python -m avogen.calibration.ship_checks <hull.xml> ...` (about 1 min, result in `~/.cache/avorion-ship-builder/server/ship-checks.json`).
