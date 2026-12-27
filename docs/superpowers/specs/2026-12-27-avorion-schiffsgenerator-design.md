# Avorion-Schiffsgenerator: Design

Status: freigegeben am 27.12.2026. „(Vorschlag)" = Entscheidung von Claude, mit dem Design freigegeben.

## Ziel und Warum

Aus einem Bild oder einer Beschreibung entsteht ein flugfähiges Avorion-Schiff, das Vorgaben zu Klasse, Material, Kosten, Systemslots, Wendigkeit, Tempo, Torpedos und Fighter-Slots einhält. Ein Visualizer zeigt es vor dem Export.
Vermuteter Zweck: gut aussehende Schiffe selbst fliegen, ohne sie Block für Block zu bauen.

**Erfolg:** Das Schiff ist als Umsetzung des Bildes erkennbar, lädt ohne Fehler in Avorion, und die Werte im Spiel liegen nah an den angezeigten.

**Nicht-Ziele:** Türme und Bewaffnung setzen, Stationen, Hangar-Jäger, Block-Editor, mehrere Bilder pro Schiff, Mods mit eigenen Blöcken, Mehrbenutzer- oder Internetbetrieb.

**Darf nicht passieren:**
- Klötzchenhaufen, der dem Bild nicht ähnelt.
- Angezeigte Werte, die im Spiel nicht stimmen, ohne Hinweis auf Schätzung.
- Überschreiben vorhandener Schiffe, Spielstände oder Spieldateien.

## Vom Nutzer entschieden

- Haupteingang: schräge Einzelbilder (Concept-Art, Screenshots).
- Zusätzlich Beschreibung: Text → lokal erzeugte Bilder → Nutzer wählt eins → gleicher Weg wie Bild.
- Klassen: Fighter, Frachter, Kampfschiff, Miner.
- Vorgaben: Material, Kosten, Anzahl Systemupdates, Wendigkeit, Geschwindigkeit, Torpedos, Fighter-Slots.
- Tool-Versionen und Projektbefehle über mise (`mise.toml`).

## Betrachtete Wege für die Beschreibung

1. **Über ein Bild (gewählt):** eine Technik für beide Eingänge, freie Formen, lokal. Nachteil: zwei KI-Schritte.
2. Über einen Baukasten: saubere Kanten, aber ähnliche Schiffe und ein zweiter Generator.
3. Über Claude: versteht komplexe Wünsche, braucht aber API-Schlüssel, kostet pro Schiff und braucht einen zweiten Generator.

Bild zu Schiff läuft über eine 3D-KI. Umrisse aus Seiten- und Draufsichten passen nicht zu schrägen Einzelbildern.

## Fakten

- PC: Windows 11, RTX 4070 Ti SUPER (16 GB), Python 3.14 global, Node 26, mise. Frei: C: 459 GB, D: 171 GB.
- Schiffe: `%APPDATA%\Avorion\ships\*.xml`. Spiel: `D:\Steam\steamapps\common\Avorion`. API-Doku dort unter `Documentation\*.html`.
- Format: `<ship_design><plan accumulateHealth convex>` oder direkt `<plan>`; darin `<item parent index><block lx ly lz ux uy uz index material look up color secondaryColor/></item>`. Der Wurzelblock hat `parent="-1"`. `item/@index` ist die Block-ID, `block/@index` der Blocktyp. `look`/`up` geben die Ausrichtung als Richtungscode an.
- Material: 0 Eisen, 1 Titan, 2 Naonit, 3 Trinium, 4 Xanion, 5 Ogonit, 6 Avorion.
- Systemslots hängen von der Rechenleistung des Schiffs ab, nicht vom Material (gemessen, Schwellen in `data/measurements.json`). Zusätzlich begrenzt das Bauwissen des Spielers die Slots: 4, 5, 6, 8, 10, 12, 15 für Eisen bis Avorion (`buildingknowledgeutility.lua`).
- Beispiele: Inspiration-1 bis -4 haben 495–1002 Blöcke, überwiegend Hülle (Typ 1) und Schrägen (100, 101), meist Eisen, 3–5 Farben. Explorer0 hat 55 Blöcke.
- Die Enum-Doku nennt Blocktyp-Namen, aber keine Zahlen.
- Statistikformeln wurden in den Lua-Skripten nicht gefunden. Laut Doku liefert `BlockPlan:getStats()` u. a. Masse, Schub, Thrusterleistung, yaw/pitch/roll, Hangar-, Torpedo- und Frachtraum, Energie, Schild und `processingPower`; `getMoneyValue()` und `getResourceValue()` liefern Kosten; `LoadPlanFromFile`/`LoadPlanFromString` laden Pläne. Ob das im eigenen Server ohne Client funktioniert, ist ungetestet.

## Ablauf für den Nutzer

Lokale Web-App im Browser, nur an `127.0.0.1` gebunden, deutsche Oberfläche.

```
+----------------+-----------------------------+------------------+
| EINGABE        |                             | WERTE  Soll  Ist |
| [Bild|Text]    |      drehbares 3D-Schiff    | Tempo   ..    .. |
| Bildvorschläge |                             | Slots   ..    .. |
| Klasse         |                             | Kosten  ..    .. |
| Material       | [Hülle|Innen|Typen|Schnitt] | Hinweise         |
| Vorgaben       |                             | [Export]         |
| [Erzeugen]     |                             |                  |
+----------------+-----------------------------+------------------+
```

1. Bild ablegen, oder Text eingeben und eins von vier Bildern wählen.
2. Klasse wählen. Sie füllt alle Vorgaben vor, jede ist änderbar oder auf „egal" stellbar.
3. Erzeugen, mit Fortschritt und Abbrechen.
4. Ansehen. Eine geänderte Vorgabe berechnet nur Blöcke und Innenleben neu, nicht die KI-Form.
5. Exportieren. Vorhandene Schiffe lassen sich auch nur ansehen.

## Bausteine

1. **Schiffsformat:** liest beide XML-Varianten und schreibt `<ship_design>`. Lesen und Schreiben erhält alle Blöcke.
2. **Text zu Bild:** Z-Image-Turbo. Ergänzt den Text um festen Stil: ein ganzes Raumschiff, schräg von vorn, neutraler Hintergrund.
3. **Bild zu 3D:** Hintergrund entfernen, dann TripoSG → Mesh. Die Modelle liegen nacheinander im Grafikspeicher, nicht gleichzeitig.
4. **Ausrichten:** Längsachse finden, auf Avorion-Achsen drehen, links/rechts spiegeln. Bug/Heck und oben/unten lassen sich in der App per Knopf umdrehen; Symmetrie ist abschaltbar.
5. **Mesh zu Blöcken:** Voxel → möglichst große Quader → Schrägen und Ecken an der Oberfläche. Regler für Detailgrad, Standard rund 800 Blöcke, höchstens 2000 (Vorschlag, abgeleitet aus den 495–1002 Blöcken der Beispiele). Der Algorithmus darf nicht von dieser Grenze abhängen. Ergebnis ist ein zusammenhängender Baum ohne Überlappungen.
6. **Farben:** höchstens fünf Farben aus dem Bild. Sichtbare Seite nach Bild, der Rest gespiegelt oder in der Hauptfarbe. Leuchtblöcke für helle Akzente.
7. **Innenleben:** ersetzt innere Volumen durch Funktionsblöcke. Triebwerke brauchen freie Fläche nach hinten, Hangar und Torpedoschacht eine passende freie Außenfläche.
8. **Werte und Eichung:** Python-Schätzmodell, geeicht am Spiel.
9. **Visualizer:** three.js. Ansichten für Hülle, Innenleben (Hülle durchsichtig), Farbe nach Blocktyp und Schnittebene. Klick zeigt Typ, Material und Größe.

## Vorgaben

| Vorgabe | Eingabe | Bedeutung |
|---|---|---|
| Material | eins von sieben | Hauptmaterial. Ein anderes nur, wenn ein nötiger Block darin nicht baubar ist; die App nennt es |
| Kosten | Credits, optional Materialmenge | Obergrenze |
| Systemupdates | Zahl | Mindestens so viele Slots; bestimmt vor allem die Schiffsgröße; Computerkerne helfen mit. Das Bauwissen ist wählbar, Vorgabe passend zum Material (Vorschlag, nachträglich ergänzt) |
| Geschwindigkeit | m/s | Mindestens, ohne Upgrades |
| Wendigkeit | träge / mittel / wendig, Details als Gieren/Nicken/Rollen | Mindestens |
| Torpedos | Lagerplatz und Schächte | Mindestens |
| Fighter-Slots | Anzahl kleiner Fighter | Mindestens |

**Klassen (Vorschlag):**

| Klasse | Schwerpunkt |
|---|---|
| Fighter | kleines, selbst geflogenes Schiff: schnell, sehr wendig, wenig Fracht, kein Hangar |
| Frachter | viel Frachtraum, träge, moderates Tempo |
| Kampfschiff | Panzerung, Schild wenn verfügbar, Energiereserve, Torpedos, optional Hangar |
| Miner | mittlerer Frachtraum, gute Wendigkeit, Energie für Bergbaulaser |

**Reihenfolge bei Konflikten (Vorschlag):** Material und Kosten sind fest. Danach zählen Systemslots, Fighter-Slots, Torpedos, Tempo, Wendigkeit. Die App liefert die nächstbeste Lösung und nennt jede verfehlte Vorgabe mit Grund. Unmögliches meldet sie schon vor dem Start, z. B. 10 Slots bei Bauwissen Eisen (höchstens 4).

Das Schiff wird gleichmäßig skaliert, bis Slots und Räume passen. Proportionen ändern sich nicht: Die Form aus dem Bild hat Vorrang. Reicht sie nicht, wird die Vorgabe als verfehlt gemeldet; Rumpf verbreitern oder Triebwerke anbauen macht der Generator nicht (Vorschlag).

**Türme und Crew (Vorschlag):** Tempo, Wendigkeit und Slots gelten ohne Türme und Upgrades, aber mit voller nötiger Crew. Energie und Crewquartiere bekommen eine Reserve für später gesetzte Türme: 30 % bei Kampfschiff und Fighter, 20 % bei Miner, 10 % bei Frachter.

**Kosten (Vorschlag):** voller Neubaupreis des Schiffs, nicht die Differenz zu einem Umbau. Ob der Spieler ein Material oder einen Block schon freigeschaltet hat, prüft die App nicht; sie listet die benötigten Materialien und besonderen Blöcke auf.

Es muss genug Energie, Crewquartiere und Antrieb in alle Richtungen haben, auch wenn der Nutzer das nicht vorgibt.

## Eichung am Spiel

- Eigener `AvorionServer` mit eigenem Datenordner und eigener Test-Galaxie. Spielordner und vorhandene Galaxien bleiben unverändert.
- Ein eigenes Skript lädt Testpläne und schreibt Blocktyp-Zahlen, Statistik und Kosten heraus.
- Daraus entstehen eine Blocktyp-Tabelle und Koeffizienten je Material. Slots und Höchsttempo stehen nicht direkt in `BlockStatistics`; sie werden über ein erzeugtes Testschiff ermittelt.
- Zielabweichung höchstens 5 % je Wert, Slots exakt (Vorschlag).
- **Fallback:** Lässt sich das Spiel so nicht abfragen, ermittelt der Nutzer Werte weniger Testschiffe im Baumodus. Bis dahin markiert die App alle Werte als Schätzung.

## Export und Fehler

- Ziel `%APPDATA%\Avorion\ships`, Name wählbar. Bei gleichem Namen wird eine Nummer angehängt, nie überschrieben.
- Vor dem Export geprüft: zusammenhängend, keine Überlappung, keine Nullgrößen, gültige Typen und Materialien, erneut lesbar.
- Verständliche Meldungen bei zu wenig Grafikspeicher, fehlendem Modell oder unbrauchbarem Mesh. Bild und Mesh bleiben erhalten, damit nicht alles neu gerechnet wird.

## Reihenfolge und Abbruchpunkte

1. **Machbarkeit, vor der App:**
   a. TripoSG unter Windows mit 3–5 Bildern. Bestanden, wenn der Nutzer die Formen als brauchbar beurteilt.
   b. Eichskript auf dem Testserver.
   Scheitert a, wird ein anderes Modell vorgeschlagen und neu entschieden. Scheitert b, gilt der Fallback.
2. Schiffsformat und Visualizer, geprüft an den fünf vorhandenen Schiffen.
3. Mesh → Blöcke → Farben → Export. Ein erstes Schiff wird vom Nutzer im Spiel geladen.
4. Innenleben, Vorgaben, Klassen.
5. Text zu Bild.

Vor jedem Modell-Download: Lizenz auf der Originalseite prüfen, Name, Quelle und Größe nennen und Zustimmung einholen.

## Technik (Vorschlag)

Python-Backend (FastAPI, trimesh, PyTorch/CUDA) mit einer von mise gepinnten, zu TripoSG passenden Python-Version; Frontend TypeScript, Vite, three.js. Python, weil die KI-Modelle dort laufen.

## Tests

- Format: Lesen/Schreiben aller fünf Schiffe ohne Verlust.
- Blöcke: Zusammenhang, Überlappung, Symmetrie und Blockzahl an einfachen Testkörpern und echten Meshes.
- Vorgaben: je Klasse ein erfüllbarer und ein unerfüllbarer Fall.
- Werte: Schätzung gegen Spielwerte.
- Abnahme: je Klasse ein Schiff aus Bild und eins aus Text, vom Nutzer im Spiel geladen.

## Dem Umsetzer überlassen

Algorithmen für Quaderbildung, Schrägen und Platzierung; genaue Klassen-Startwerte nach der Eichung; Gestaltung im Detail; Zwischenspeicher und Modulzuschnitt.
