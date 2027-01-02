# Settings in `ship = {...}`

| Field | Values | Default |
|---|---|---|
| `length` | 1 to 1000 m | 30 |
| `ship_class` | `fighter`, `freighter`, `warship`, `miner` | `warship` |
| `material` | `Iron`, `Titanium`, `Naonite`, `Trinium`, `Xanion`, `Ogonite`, `Avorion`; or a list, see below | `Titanium` |
| `armor` | `none`, `low`, `medium`, `high` | by class |
| `amounts` | part → `less`, `normal`, `more` | `normal` |
| `select` | optional part → `True`, `False` | by class |
| `extras` | list: `Academy`, `CloningPod`, `Transporter`, `Assembly`, `TurretBase` | empty |
| `turret` | `twin`, `quad`, `cannon`, `gatling`, `missile`, `mining`, `laser`, `none` | by class |
| `mounts` | additional small turrets for point defence and lasers | `True` |
| `giant` | meant as a giant ship: turrets stay small | `False` |
| `targets` | see below | empty |

**Several materials:** `"material": ["Iron", "Titanium"]`. The first one is what the ship is mostly made of.
Turret bases are always made of the highest one. Parts that do not exist in the first one come from the
highest other one of the list that has them. Generators and energy containers need titanium or higher,
so a ship of iron always needs a little of it.

**Without a shield** (no naonite, trinium, xanion or avorion in `material`) the interior is divided into
fewer, larger blocks, which last longer.

**Parts that are always there:** `Engine`, `Generator`, `Quarters`, `Thruster`, `Gyro`, `EnergyContainer`,
`InertiaDampener`.

**Optional:** `CargoBay`, `ShieldGenerator`, `IntegrityGenerator`, `ComputerCore` (more system slots),
`HyperspaceCore`, `Torpedoes`, `Hangar` (fighters). Not every part exists in every material: hyperspace
core and shield from naonite on, hangar and computer core from trinium on, integrity field from titanium
on; of these, ogonite only has the hangar. What `select` explicitly asks for is built in the nearest other
material, which is then needed as well. The notes after building say so.

**Targets** (`targets`), all optional. The ship is scaled up or down evenly for them, so the length can
change:

- At most: `max_credits`, `max_material` (everything together), `max_iron`, `max_titanium`,
  `max_naonite`, `max_trinium`, `max_xanion`, `max_ogonite`, `max_avorion`
- At least: `min_slots`, `min_fighters`, `min_torpedoes` (storage), `min_speed` (m/s),
  `min_agility` (`low`, `medium`, `high`)

```python
ship = {
    "length": 90, "ship_class": "warship", "material": "Trinium", "turret": "cannon",
    "select": {"Hangar": True}, "amounts": {"Gyro": "more"},
    "targets": {"max_credits": 2_000_000, "min_slots": 6},
}
```
