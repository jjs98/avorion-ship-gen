# Ergebnis der Machbarkeit

Stand: 27.12.2026. Vorläufig: Das Urteil des Nutzers zu eigenen Bildern steht noch aus.

## Kurzfassung

- **Eichung am Spiel: funktioniert.** Das Spiel liefert Blockwerte, Kosten, Slots und Fahrwerte automatisch, wiederholbar, in rund 40 Sekunden (`mise run calibrate`).
- **Bild zu 3D: läuft unter Windows** und trifft kantige Avorion-Schiffe gut. Concept-Art ist noch nicht getestet.

## Bild zu 3D (TripoSG, RTX 4070 Ti SUPER)

| Bild | Dauer | Grafikspeicher | Flächen | Form (Urteil Claude) | Urteil Nutzer |
|---|---|---|---|---|---|
| Inspiration-3, gerendert | 37,4 s | 5,2 GB | 383.178 | Rumpf und Aufbauten klar erkennbar | offen |
| Inspiration-4, gerendert | 27,0 s | 5,2 GB | 383.428 | lange Form und Hecktürme sitzen | offen |
| Beispiel Dinosaurier | 48 s | 5,3 GB | 1,32 Mio. | sehr nah am Bild | – |
| Beispiel Haus | 55 s | 5,8 GB | 2,60 Mio. | nicht im Detail beurteilt | – |
| Bilder des Nutzers | – | – | – | – | offen |

**Einschränkungen**
- Die beiden Schiffsbilder sind vereinfachte Renderings (Keile als Quader, weißer Hintergrund), also ein leichter Fall.
- Dünne Antennen werden dicker und verschmelzen.
- Meshes sind groß und haben keine Farbe. Vor dem Blockbau sollten sie vereinfacht werden.

## Eichung (Avorion 2.6, ohne Mods)

Daten: `data/block_types.json` (170 Typen), `data/measurements.json`.

**Formel:** Schiffswert = Grundwert (einmal je Schiff) + Summe je Block aus k · (x−t)(y−t)(z−t). Größte Abweichung bei Quadern und Zwei-Block-Schiff: 2,5·10⁻⁸.

| Wert | Grundwert | t | k |
|---|---|---|---|
| Energieerzeugung (Generator) | 5·10⁸ | 0 | 7,5·10⁷ bis 1,76·10⁸, je Material |
| Energiespeicher | 2·10¹⁰ | 0 | 1,88·10⁹ bis 4,41·10⁹, je Material |
| Frachtraum | 0 | 0,5 | 3,5 |
| Hangar | 0 | 0,5 | 0,5 |
| Torpedolager | 0 | 0,25 | 1,75 |
| Rechenleistung | 0 | 0 | Hülle 1, Computerkern 7,5 |

Folge: Lager als wenige große Blöcke bauen. Panzerung und Gerüst liefern keine Rechenleistung.

**Slots nach Rechenleistung**

| Slots | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ab | 51 | 128 | 320 | 800 | 2000 | 3162 | 5004 | 7911 | 12506 | 19772 | 31259 | 43095 | 59366 | 78131 |

Die Grenzen 4 bis 15 aus der Spec sind das Bauwissen des Spielers, keine Eigenschaft des Materials. Die Spec ist korrigiert.

**Fahrwerte (Tutorialschiff in vier Größen, volle Crew):** Höchsttempo ist bei allen Materialien gleich. Wendigkeit und Beschleunigung hängen vom Material ab, Trinium liegt vorn. Ohne Crew ist das Schiff viel langsamer (7,5 statt 33,2).

## Offene Punkte

| Punkt | Wichtig für |
|---|---|
| Messschiffe gehörten einer KI-Fraktion. Ein exportiertes Schiff im Spiel vergleichen | Plan 3, 4 |
| Einheiten von Tempo und Drehraten sind im Spiel nicht geprüft | Plan 4 |
| Beschleunigung wich zwischen Vorversuch (9,62) und Messreihe (8,94) ab, Ursache unbekannt | Plan 4 |
| Blocktyp 0 hat keinen Namen, kommt aber in vier von fünf Schiffen vor | Plan 2 |
| Preis von Gerüstblöcken folgt keiner geklärten Regel; Generator verzichtet darauf | Plan 4 |

**Version und Mods:** Gemessen wurde mit 2.6. Die Galaxie „Galaxyyy" lief zuletzt mit 2.5.11 und hat 29 aktive Mods. Eine Stichwortsuche fand keinen, der offensichtlich Blockwerte ändert; geprüft ist das nicht.

## Entscheidung

Offen. Sind die Formen aus den eigenen Bildern brauchbar, folgen Plan 2 (Visualizer) und Plan 3 (Mesh zu Blöcken). Sonst wird ein anderes Modell vorgeschlagen.
