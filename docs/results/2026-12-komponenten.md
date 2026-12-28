# Messwerte für das Innenleben

Stand: 28.12.2026, Avorion 2.6, ohne Mods, Schwierigkeit Veteran, Schiffe einer KI-Fraktion mit idealer Crew.
Daten: `data/components.json`. Neu messen: `mise exec -- uv run python -m avogen.calibration.components` (rund 50 s, vier Serverläufe).

Alle Werte sind die der Schiffsübersicht des Spiels (`CraftStatsOverview`). Damit sind die Einheiten geklärt: m/s, m/s², rad/s. Die Skriptwerte `Engine.maxVelocity` und `acceleration` aus `measurements.json` sind ein Zehntel davon.

## Genauigkeit

Drei zusammengesetzte Prüfschiffe (Jäger, Frachter, Kriegsschiff; zu keiner Anpassung benutzt), Vorhersage nur aus `components.json` (`components.predict_ship`): größte Abweichung 0,9 %, Slots exakt, Crew exakt. Die Schiffe bestehen aus Quadern; schräge Panzerung ist nur einzeln geprüft (höchstens 0,6 %).

## Formeln

| Wert | Formel | größter Fehler |
|---|---|---|
| Höchsttempo (m/s) | 75 + 100 · ln(1 + Schub / 10⁷), Schub = Summe des Werts `thrust` der Triebwerke | 0,23 % |
| Beschleunigung (m/s²) | Schub / (100 · Masse) | 0,04 % |
| Bremsen (m/s²) | 1 + max(100, Dämpfung / (100 · Masse)) + z-Schub aller Düsen / (100 · Masse) | unter Anzeigerundung |
| Trägheitsmoment | I_x = Σ m · (6,25 · (b² + h²) + 100 · (dy² + dz²)), d = Abstand zum Schwerpunkt | 2·10⁻⁷ (zwei Quader) |
| Gieren/Nicken/Rollen (rad/s) | min(4, max(0,2; 0,15 · M_a / I_a) + 0,001 · G_a / I_a); M_z = Σ (Fx·\|dy\| + Fy·\|dx\|), andere zyklisch; Nicken = x, Gieren = y, Rollen = z | 0,03 % (Anzeigerundung abgezogen) |
| Sprungreichweite (Sektoren) | a(Material) + 1,5 · ln(Volumen aller Hyperraumkerne); ohne Kern 4,1 | 0,03 % |
| Sprungpause (s) | min(90; 20,2 + 0,105 · √Masse) | 2,4 % |
| Sprungenergie (J) | 10⁶ · Masse | |
| Integritätsfeld | Quader um den Generator, halbe Länge je Achse = 4,6875 · seine Kante (gemessen 4,6875 bis 4,70) | |

**Schub je Achse**
- Steuerdüse: k·V insgesamt, verteilt im Verhältnis 1/Kante je Achse. `look`/`up` egal. Eine flache Platte schiebt vor allem quer zu ihrer Fläche.
- Richtungsdüse: alles auf der Achse von `look` (`look // 2`: 0 x, 1 y, 2 z), in beide Richtungen.
- Gyroskop: dreht nur um die Achse von `look` (x Nicken, y Gieren, z Rollen). Die Lage ist egal.
- Triebwerk: `look`/`up` ändern nichts.

## Crew, Plätze, Energie

- Bedarf je Beruf = max(1, aufgerundet Σ Volumen / Wert). Unabhängig vom Material.
- Ingenieure: Triebwerk 90, Düse 150, Schild 75 Volumen je Person; sonst niemand.
- Mechaniker: Hülle, Quartiere, Fracht 600; Panzerung 1800; Hangar 1500; Turmbasis 900; Montage 225; alles andere 300.
- Quartierplätze: 4 + abgerundet Volumen / 1,9. Akademie: Volumen / 9,5 Plätze. Klonkapseln: Volumen / 1,9 Plätze.
- Grundwerte je Schiff: 4 Plätze, 5·10⁸ W, 2·10¹⁰ J.
- Ruheverbrauch je Volumen steht als `energy_required` in der Datei; Akademie 5·10⁶ W und Klonkapsel 1,5·10⁷ W je Platz. Triebwerke verbrauchen nur beim Schieben (`energy_drain`).
- **Energiemangel:** Liegt der Verbrauch weit über der Erzeugung, fallen die Drehraten weg (0,02 statt 2,8 rad/s). Eine Schwelle ist nicht gemessen; das Innenleben muss Verbrauch ≤ Erzeugung einhalten.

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
| Triebwerk, Düsen | Werte bleiben auch vollständig verdeckt |
| Hangar | Ausgänge nur auf den zwei Flächen der Achse `look × up` (Vorgabe: vorn und hinten). Sind beide verdeckt, startet kein Jäger; eine freie genügt |
| Torpedoschacht | unbekannt. Die Skript-API zeigt keinen Unterschied; der Spieltext verlangt „zugängliche“ Rampen |

## Unbekannt

Siehe `unknown` in `data/components.json`: Transporter-Reichweite (braucht das Subsystem), aktive Torpedorohre, Turmplätze (kommen aus Systemen), Darstellung verdeckter Triebwerke im Client, Schwelle beim Energiemangel, Spielerschiffe, Slot-Grenze je Material, Dauer von Ausbildung und Klonen.
