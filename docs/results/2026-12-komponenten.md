# Messwerte für das Innenleben

Stand: 28.12.2026, Avorion 2.6, ohne Mods, Schwierigkeit Veteran, Schiffe einer KI-Fraktion mit idealer Crew.
Daten: `data/components.json`. Neu messen: `mise exec -- uv run python -m avogen.calibration.components` (rund 50 s), danach `... -m avogen.calibration.component_checks` (rund 25 s). Das erste entfernt `round_2`, das zweite fügt es wieder an.

Alle Werte sind die der Schiffsübersicht des Spiels (`CraftStatsOverview`). Damit sind die Einheiten geklärt: m/s, m/s², rad/s. Die Skriptwerte `Engine.maxVelocity` und `acceleration` aus `measurements.json` sind ein Zehntel davon.

## Genauigkeit

- Runde 1: drei Prüfschiffe aus Quadern (25 bis 70 Längen), größte Abweichung 0,9 %; Slots, Crew und Plätze gleich.
- Runde 2 (`round_2` in der Datei): ein Schiff mit sechs schrägen Panzerformen und ein 155 Längen langes Schiff mit allen Komponenten. Crew, Quartiere, Akademie-, Klonplätze und Slots gleich; die übrigen Werte innerhalb 0,5 % oder der Anzeigerundung.
- Die Runde-2-Werte gelten mit den Regeln unten (`component_checks.game_values`). `components.predict_ship` und das Wertemodell (`interior/values.py`) rechnen nach denselben Regeln.
- Drehraten großer Schiffe liegen nahe der Untergrenze 0,2; dort prüfen die Schiffe die Formel kaum.

## Formeln

Gemessener Bereich: Schub 2·10⁶ bis 5·10¹¹ (Triebwerkswürfel Kante 1 bis 64); Drehen an Hüllwürfeln mit Kante 8 und 16 und den Prüfschiffen bis 155 Längen; Blockwerte an Würfeln mit Kante 4 bis 32; Integritätsfeld Kante 2 bis 16; Sprungpause nur unterhalb der Grenze von 90 s.

| Wert | Formel | größter Fehler |
|---|---|---|
| Höchsttempo (m/s) | 75 + 100 · ln(1 + Schub / 10⁷), Schub = Summe des Werts `thrust` der Triebwerke | 0,23 % |
| Beschleunigung (m/s²) | Schub / (100 · Masse) | 0,04 % |
| Bremsen (m/s²) | 1 + max(100, Dämpfung / (100 · Masse)) + z-Schub aller Düsen / (100 · Masse) | unter Anzeigerundung |
| Trägheitsmoment | I_x = Σ m · (6,25 · (b² + h²) + 100 · (dy² + dz²)), d = Abstand zum Schwerpunkt | 2·10⁻⁷ (Anpassung an zwei Quader) |
| Gieren/Nicken/Rollen (rad/s) | min(4, max(0,2; 0,15 · M_a / I_a) + 0,001 · G_a / I_a); M_z = Σ (Fx·\|dy\| + Fy·\|dx\|), andere zyklisch; Nicken = x, Gieren = y, Rollen = z | 0,03 % (Anzeigerundung abgezogen) |
| Sprungreichweite (Sektoren) | 1,5 · ln(Σ Volumen · e^(a(Material)/1,5)), bei einem Material a + 1,5 · ln(Volumen); ohne Kern 4,1 | 0,1 % (auch gemischte Materialien) |
| Sprungpause (s) | min(90; 20,2 + 0,105 · √Masse) | 2,4 % |
| Sprungenergie (J) | 10⁶ · Masse | |
| Integritätsfeld | Quader um den Generator, halbe Länge je Achse = 4,6875 · seine Kante; geschützt ist jeder Block, der hineinragt | alle 23 geschützten Blöcke des großen Schiffs getroffen |

**Schub je Achse**
- Steuerdüse: k·V insgesamt, verteilt im Verhältnis 1/Kante je Achse. `look`/`up` egal. Eine flache Platte schiebt vor allem quer zu ihrer Fläche.
- Richtungsdüse: alles auf der Achse von `look` (`look // 2`: 0 x, 1 y, 2 z), in beide Richtungen.
- Gyroskop: dreht nur um die Achse von `look` (x Nicken, y Gieren, z Rollen). Die Lage ist egal.
- Triebwerk und Steuerdüse: alle 24 Ausrichtungen gemessen, kein Wert ändert sich. In welche Richtung sie optisch schieben, ist am Server nicht lesbar.

**Schräge Blöcke** (Panzerung und Hülle): Das Spiel rechnet jede Form als Quader mit Volumen · Volumenfaktor in der Mitte des Blocks, für Masse, Schwerpunkt und Trägheit. Beleg ist vor allem ein Rollwert (gemessen 0,22; als Quader 0,2197, mit wahrer Form 0,2147), der Schwerpunkt ist nicht direkt lesbar. Die wahre Geometrie zählt demnach nicht.

**Hangar:** Werte, Kosten und Crew gehören zum vollen Quadervolumen, nicht zum Volumenfaktor 0,2.

## Crew, Plätze, Energie

- Bedarf je Beruf = max(1, aufgerundet Σ Volumen / Wert). Unabhängig vom Material.
- Ingenieure: Triebwerk 90, Düse 150, Schild 75 Volumen je Person; sonst niemand.
- Mechaniker: Hülle, Quartiere, Fracht 600; Panzerung 1800; Hangar 1500; Turmbasis 900; Montage 225; alles andere 300.
- Quartierplätze: 4 + abgerundet Volumen / 1,9. Akademie: Volumen / 9,5 Plätze. Klonkapseln: Volumen / 1,9 Plätze. Abgerundet wird einmal über das Gesamtvolumen, nicht je Block (fünf Quartiere zu 8: 25 Plätze, nicht 24).
- Grundwerte je Schiff: 4 Plätze, 5·10⁸ W, 2·10¹⁰ J.
- Ruheverbrauch je Volumen steht als `energy_required` in der Datei; Akademie 5·10⁶ W und Klonkapsel 1,5·10⁷ W je Platz. Triebwerke verbrauchen nur beim Schieben (`energy_drain`).

## Energie

**Regel: Die Erzeugung muss mindestens die Summe `energy_required` aller Blöcke decken** (Düsen eingerechnet, Triebwerke 0). `energy_drain` der Triebwerke muss für Schub, Tempo und Drehen nicht gedeckt sein.

Anteil des Werts bei voller Versorgung, je nach Erzeugung / Ruheverbrauch (Speicher leer):

| Schiff | Erzeugung | Gieren | Schub und Tempo |
|---|---|---|---|
| nur Düsen | 0,1 / 0,5 / 0,9 | 8 % / 49 % / 90 % | ohne Triebwerk |
| gemischt | 0,25 / 0,5 | 5 % / 86 % | 0 (Höchsttempo 0) |
| gemischt | 0,75 | 100 % | 44 % |
| gemischt | 0,9 | 100 % | 100 % |
| alle drei | ab 1,02 | 100 % | 100 % |

- Triebwerke verlieren ihre Leistung vor den Düsen. Bei 0,9 fehlt beiden noch nichts, also trifft es vermutlich zuerst andere Verbraucher; welche, ist nicht gemessen. Die Reihenfolge gilt nur für diese Mischungen.
- Bremsen, Schildkapazität, Sprungreichweite, Slots und Integritätsfeld blieben gleich. Das Nachladen des Schilds war nicht messbar.
- Boosten: nicht messbar. Die KI-Schiffe zogen nie mehr als im Ruhezustand.

## Baubare Materialien

Gemessen mit `BlockPlan:forceMaterial` (das Spiel ersetzt nicht baubare Blöcke).

| Block | Materialien (0 Eisen … 6 Avorion) |
|---|---|
| Hülle, Triebwerk, Düsen, Gyroskop, Quartiere, Fracht, Torpedolager/-schacht, Montage, Turmbasis | alle |
| Panzerung | Eisen, Titan, Trinium, Ogonit |
| Trägheitsdämpfer | Eisen, Avorion |
| Generator, Energiespeicher | ab Titan |
| Integritätsfeld | Titan, Naonit, Trinium, Xanion, Avorion |
| Schildgenerator, Hyperraumkern | Naonit, Trinium, Xanion, Avorion |
| Computerkern | Trinium, Xanion, Avorion |
| Hangar, Akademie | ab Trinium |
| Klonkapsel | ab Xanion |
| Transporter | Xanion, Avorion |

Ogonit (5) kann also weder Schild, Integritätsfeld, Hyperraumkern, Computerkern noch Transporter.

## Freie Flächen

| Block | Ergebnis |
|---|---|
| Triebwerk, Düsen | Werte bleiben auch vollständig verdeckt (Würfel Kante 8) |
| Hangar | Mit Platten auf ganzen Flächen: Startpunkt nur, wenn vorn oder hinten (Achse `look × up`) frei ist. Bei verdecktem Rücken reichte vorn schon eine 2×2-Platte vor dem 8×8-Tor oder eine Wand in 40 Abstand, um jeden Startpunkt zu verhindern. Eine Platte neben dem Tor ergab einen Startpunkt an einer Seitenfläche (unerklärt). Also: vor einem Tor bis zum Schiffsrand alles frei lassen |
| Torpedoschacht | unbekannt. Die Skript-API zeigt keinen Unterschied; der Spieltext verlangt „zugängliche“ Rampen |

## Unbekannt

Siehe `unknown` und `round_2.unknown` in `data/components.json`: Transporter-Reichweite (braucht das Subsystem), aktive Torpedorohre, Turmplätze (kommen aus Systemen), Darstellung verdeckter Triebwerke im Client, Energie beim Boosten, Spielerschiffe, Slot-Grenze je Material, Dauer von Ausbildung und Klonen.

## Jäger und Torpedos (`round_3`)

- Jäger belegt Durchmesser³ Hangarraum; Durchmesser 1 bis 2, also 1 bis 8 (1,5: 3,375). Am Hangar bestätigt.
- Torpedo belegt Rumpfgröße × Sprengkopfgröße; eine Probe am Lager bestätigt (25).
- Rümpfe: Orca 1; Hammerhead, Ocelot 1,5; Stingray, Lynx, Osprey 2,5; Panther, Eagle 3,5; Hawk 5.
- Sprengköpfe: Nuclear, Neutron, Fusion 1; Tandem, Kinetic 1,5; Ion, Plasma 2; Sabot, EMP 3; Anti-Matter 5.

Neu messen: `mise exec -- uv run python -m avogen.calibration.stores`.
