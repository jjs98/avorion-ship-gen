# Einstellungen in `schiff = {...}`

| Feld | Werte | Vorgabe |
|---|---|---|
| `length` | 1 bis 1000 m | 30 |
| `ship_class` | `fighter`, `freighter`, `warship`, `miner` | `warship` |
| `material` | `Eisen`, `Titan`, `Naonit`, `Trinium`, `Xanion`, `Ogonit`, `Avorion` | `Titan` |
| `armor` | `none`, `low`, `medium`, `high` | nach Klasse |
| `amounts` | Bauteil → `less`, `normal`, `more` | `normal` |
| `select` | wählbares Bauteil → `True`, `False` | nach Klasse |
| `extras` | Liste: `Academy`, `CloningPod`, `Transporter`, `Assembly`, `TurretBase` | leer |
| `turret` | `twin`, `quad`, `cannon`, `gatling`, `missile`, `mining`, `laser`, `none` | nach Klasse |
| `mounts` | zusätzliche kleine Türme für Point Defense und Laser | `True` |
| `giant` | gedacht als Riesenschiff: Türme bleiben klein | `False` |
| `targets` | siehe unten | leer |

**Bauteile, immer dabei:** `Engine`, `Generator`, `Quarters`, `Thruster`, `Gyro`, `EnergyContainer`,
`InertiaDampener`.

**Wählbar:** `CargoBay`, `ShieldGenerator`, `IntegrityGenerator`, `ComputerCore` (mehr
Systemplätze), `HyperspaceCore`, `Torpedoes`, `Hangar` (Jäger). Nicht jedes
gibt es in jedem Material: Hyperraumkern und Schild ab Naonit, Hangar und Computerkern ab Trinium,
Integritätsfeld ab Titan; in Ogonit von diesen nur den Hangar. Was `select` ausdrücklich verlangt, wird
im nächstmöglichen anderen Material gebaut, das man dann auch braucht. Das steht nach dem Bauen in den
Hinweisen.

**Ziele** (`targets`), alle freiwillig. Das Schiff wird dafür gleichmäßig größer oder kleiner, die
Länge kann sich also ändern:

- Höchstens: `max_credits`, `max_material` (alles zusammen), `max_iron`, `max_titanium`,
  `max_naonite`, `max_trinium`, `max_xanion`, `max_ogonite`, `max_avorion`
- Mindestens: `min_slots`, `min_fighters`, `min_torpedoes` (Lagerplatz), `min_speed` (m/s),
  `min_agility` (`low`, `medium`, `high`)

```python
schiff = {
    "length": 90, "ship_class": "warship", "material": "Trinium", "turret": "cannon",
    "select": {"Hangar": True}, "amounts": {"Gyro": "more"},
    "targets": {"max_credits": 2_000_000, "min_slots": 6},
}
```
