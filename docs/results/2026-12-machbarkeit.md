# Ergebnis der Machbarkeit

Stand: 27.12.2026. Vorläufig: Das Urteil des Nutzers zu eigenen Bildern steht noch aus.

## Kurzfassung

- **Eichung am Spiel: funktioniert.** Das Spiel liefert Blockwerte, Kosten, Slots und Fahrwerte automatisch, wiederholbar, in rund 40 Sekunden (`mise run calibrate`).
- **Bild zu 3D: läuft unter Windows.** Bei zwei vereinfachten Renderings eigener Schiffe traf die Form nach Sichtprüfung durch Claude gut. Echte Vorlagenbilder und Concept-Art sind ungetestet.

## Bild zu 3D (TripoSG, RTX 4070 Ti SUPER)

| Bild | Dauer | Grafikspeicher | Flächen | Form (Urteil Claude) | Urteil Nutzer |
|---|---|---|---|---|---|
| Inspiration-3, gerendert | 37,4 s | 5,2 GB | 383.178 | Rumpf und Aufbauten klar erkennbar | offen |
| Inspiration-4, gerendert | 27,0 s | 5,2 GB | 383.428 | lange Form und Hecktürme sitzen | offen |
| Beispiel Dinosaurier | 48 s | 5,3 GB | 1,32 Mio. | sehr nah am Bild | – |
| Beispiel Haus | 55 s | 5,8 GB | 2,60 Mio. | nicht im Detail beurteilt | – |
| Bilder des Nutzers | – | – | – | – | offen |

**Selbst ansehen:** `mise run gallery -- .work/shapes-eigene`, dann http://127.0.0.1:8765/. Eigene Bilder nach `.work/images` legen und `mise run shapes` starten.

**Einschränkungen**
- Die beiden Schiffsbilder sind vereinfachte Renderings (Keile als Quader, weißer Hintergrund), also ein leichter Fall.
- Dünne Antennen werden dicker und verschmelzen.
- Die beiden Schiffs-Meshes sind geschlossen, die beiden Beispiel-Meshes nicht. Der Blockbau muss mit beidem umgehen.
- Meshes sind groß und haben keine Farbe. Vor dem Blockbau sollten sie vereinfacht werden.

## Eichung (Avorion 2.6, ohne Mods)

Daten: `data/block_types.json` (170 Typen), `data/measurements.json`.

**Formel** für die angepassten Werte (`fits` in `measurements.json`, ohne Kosten): Schiffswert = Grundwert (einmal je Schiff) + Summe je Block aus k · (x−t)(y−t)(z−t). Größte relative Abweichung bei Quadern und Zwei-Block-Schiff: 2,5·10⁻⁸.

| Wert | Grundwert | t | k |
|---|---|---|---|
| Energieerzeugung (Generator) | 5·10⁸ | 0 | 7,5·10⁷ bis 1,76·10⁸, je Material |
| Energiespeicher | 2·10¹⁰ | 0 | 1,88·10⁹ bis 4,41·10⁹, je Material |
| Frachtraum | 0 | 0,5 | 3,5 |
| Hangar | 0 | 0,5 | 0,5 |
| Torpedolager | 0 | 0,25 | 1,75 |
| Rechenleistung | 0 | 0 | Hülle 1, Computerkern 7,5, Hangar 0,2 |

Auch Schub, Thruster-, Gyro- und Dämpferleistung sowie Schild wachsen linear mit dem Volumen.

**Beim Verwenden beachten** (steht auch in `conditions.notes`):
- Thruster- und Gyroleistung: `fits` gilt für die Summe über x/y/z, nicht je Achse.
- Die Aufteilung des Thrusterschubs hängt von der Blockform ab, die Gyro-Achse von der Ausrichtung.
- Drehraten haben eine Untergrenze von 0,2, das Höchsttempo von 7,5. Solche Punkte nicht anpassen.
- Gerüst kostet je Block floor(0,75·V)+1 Material.

**Kosten:** Preis und Material werden je Schiff gemessen. Bei Quadern wachsen sie fast linear mit dem Volumen (Exponent des Preises 0,996 bis 1,000, Gerüst ausgenommen). Eine Kostenformel ist noch nicht angepasst und geprüft; das gehört in Plan 4.

Folge: Lager als wenige große Blöcke bauen. Panzerung und Gerüst liefern keine Rechenleistung.

**Slots nach Rechenleistung**

| Slots | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ab | 51 | 128 | 320 | 800 | 2000 | 3162 | 5004 | 7911 | 12506 | 19772 | 31259 | 43095 | 59366 | 78131 |

Gemessen mit Computerkernen aus Eisen. Genannt ist der kleinste gemessene Wert mit dieser Slotzahl; die echte Schwelle liegt höchstens 0,1 % darunter.

Die Grenzen 4 bis 15 aus der Spec sind das Bauwissen des Spielers, keine Eigenschaft des Materials. Die Spec ist korrigiert.

**Fahrwerte (Tutorialschiff in vier Größen, volle Crew):** Höchsttempo ist bei allen Materialien gleich. Wendigkeit und Beschleunigung hängen vom Material ab, Trinium liegt vorn. Größere Schiffe sind schneller, drehen aber langsamer. Ohne Crew war das kleinste Eisenschiff viel langsamer (7,5 statt 33,2; Einzelmessung).

## Offene Punkte

| Punkt | Wichtig für |
|---|---|
| Messschiffe gehörten einer KI-Fraktion, Schwierigkeit Veteran. Ein exportiertes Schiff im Spiel vergleichen | Plan 3, 4 |
| Einheiten von Tempo und Drehraten sind im Spiel nicht geprüft | Plan 4 |
| Beschleunigung wich zwischen Vorversuch (9,62) und Messreihe (8,94) ab, Ursache unbekannt | Plan 4 |
| Blocktyp 0 hat keinen Namen, kommt aber in vier von fünf Schiffen vor. Form gemessen: Quader. Masse und Preis über den Volumenfaktor sind nur an Hull geprüft | Plan 4 |
| Preis von Gerüstblöcken folgt keiner geklärten Regel; Generator verzichtet darauf | Plan 4 |
| Schrägen und Ecken: Form und Ausrichtung (`look`/`up`) sind gemessen (`data/block_shapes.json`, `mise run calibrate-shapes`). Masse und Preis über den Volumenfaktor sind nur an Hull geprüft | Plan 3, 4 |
| Holo-Blöcke und Portal lassen sich nicht abtasten. Schräge Holo-Formen sind nach dem Namen angenommen (`assumed` in `data/block_shapes.json`), Holo und Portal gelten als Quader | Plan 3 |
| Links/rechts und Bugrichtung (+z) im Visualizer sind angenommen, nicht mit dem Spiel verglichen | vor dem Export (Plan 3) |

**Version und Mods:** Gemessen wurde mit 2.6. Die Galaxie „Galaxyyy" lief zuletzt mit 2.5.11 und hat 29 aktive Mods. Eine Stichwortsuche fand keinen, der offensichtlich Blockwerte ändert; geprüft ist das nicht.

Mod-IDs (Stand 27.12.2026, `active_mods()`): 1691539727, 1691591293, 1692998037, 1695671502, 1722261398, 1722652757, 1741735681, 1741744976, 1751636748, 1765619430, 1769379152, 1924641337, 1983292357, 1984246343, 2005602096, 2022427999, 2053583501, 2087266240, 2156560487, 2328171251, 2565262170, 2615031730, 2794468392, 2843935966, 2994506144, 3254833644, 3284247087, 3410416463, 3435411775.

## Entscheidung

Offen. Sind die Formen aus den eigenen Bildern brauchbar, folgen Plan 2 (Visualizer) und Plan 3 (Mesh zu Blöcken). Sonst wird ein anderes Modell vorgeschlagen.
