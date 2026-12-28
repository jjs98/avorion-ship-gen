# Avorion-Schiffsgenerator

Ziel: aus einem Bild oder einer Beschreibung ein flugfähiges Avorion-Schiff erzeugen.

## Stand

- **Geht:** gespeicherte Schiffe im Browser ansehen.
- **Geht:** Blockwerte, Kosten, Slots und Blockformen im Spiel messen.
- **Geht:** aus einem oder mehreren Bildern ein farbiges Blockschiff erzeugen und nach Avorion exportieren (nur die Hülle, noch ohne Antrieb).
- **Geplant:** Innenleben, Vorgaben und Klassen; Text zu Bild.

Vorhandene Schiffe werden nie verändert oder überschrieben.

## Voraussetzungen

- [mise](https://mise.jdx.dev)
- Avorion (ein anderer Spielordner als der voreingestellte: Umgebungsvariable `AVORION_DIR`)
- Zum Erzeugen: NVIDIA-Grafikkarte, git und rund 15 GB Platz

## Einrichten

```
mise install
mise run setup
mise run setup-ai   # nur zum Erzeugen
```

## Befehle

| Befehl | Zweck |
|---|---|
| `mise run app` | Schiffe auf http://127.0.0.1:8770/ erzeugen und ansehen |
| `mise run ship -- <Bild> [weitere …]` | Schiff ohne Oberfläche erzeugen, Ergebnis in `.work/ships` |
| `mise run web-build` | Oberfläche neu bauen (nach Änderungen nötig) |
| `mise run calibrate` | Blockwerte, Kosten und Slots messen, schreibt nach `data/` |
| `mise run calibrate-shapes` | Blockformen und Ausrichtung messen, schreibt nach `data/` |
| `mise run setup-ai` | KI-Pakete, TripoSG und Modelle laden |
| `mise run shapes` | 3D-Formen aus den Bildern in `.work/images` erzeugen |
| `mise run gallery` | Formen auf http://127.0.0.1:8765/ ansehen |
| `mise run test`, `mise run web-test` | Tests (Python, Oberfläche) |
| `mise run test-game`, `mise run test-ai` | Tests mit Avorion-Server bzw. GPU |

## Schiffe erzeugen

`mise run app` starten, im Reiter **Erzeugen** ein bis sechs Bilder desselben Schiffs wählen oder hineinziehen (auch nacheinander; je 20 MB, zusammen 60 MB). Nach etwa einer Minute, plus etwa 35 Sekunden je weiteres Bild, steht das Schiff. Für ein anderes Schiff vorher **Alle entfernen**.

- **Mehrere Bilder:** Ein Bild genügt; Ansichten von oben, unten, von der Seite und von hinten machen Form und Farben genauer. Aus jedem Bild entsteht eine eigene 3D-Form, gebaut wird die, deren Umrisse zu allen Bildern am besten passen („Form aus Bild 4“, unter **Form aus** änderbar, ohne neuen KI-Lauf, beim ersten Wechsel in bis zu etwa 20 Sekunden). Die Farben kommen aus allen passenden Bildern: die Helligkeit wird angeglichen, jede Stelle nimmt das Bild mit der besten Sicht. Alle Bilder sollten dasselbe Schiff vollständig zeigen.
- **Liegen statt stehen:** Ein Bild genau von oben ergibt eine stehende Form. Mit mehreren Bildern zeigt der Vergleich, ob sie liegen muss. Mit einem Bild wird nur hingelegt, wenn es eindeutig ist (Blick von vorn, Form viel flacher als breit und hoch); sonst steht ein Hinweis da. Unter **Lage** lässt sich das ändern: **Automatisch**, **Hingelegt**, **Wie von der KI**.

- **Gute Bilder:** ein einzelnes Schiff, schräg von vorn oben, ganz im Bild, ruhiger Hintergrund.
- **Einstellen:** Detailgrad (ungefähre Blockzahl), Bauweise (**Glatte Platten**: große ebene Flächen und lange Kanten, Voreinstellung; **Feine Keile**: Zellraster mit allen Keilformen), bei Platten die Plattenrichtung (automatisch, waagerecht, senkrecht, quer), Ausrichtung (**Automatisch gerade**: das Schiff wird an seiner Spiegelebene gerade gedreht, das schlankere Ende kommt nach vorn; **Wie von der KI**: unverändert), Symmetrie (an der gefundenen Ebene; bei **Automatisch** bleiben deutliche Teile, die es nur auf einer Seite gibt, etwa ein seitliches Cockpit, auf ihrer Seite, der Rest ist spiegelgleich; **Ein** spiegelt alles), Länge, Leuchtblöcke, längs/quer (wenn das Schiff quer liegt), Bug/Heck und oben/unten tauschen. Jede Änderung baut das Schiff in wenigen Sekunden neu.
- **Exportieren:** speichert nach `%APPDATA%\Avorion\ships`. Gibt es den Namen schon, wird „(2)“ angehängt.
- **Grenzen:** Dünne Teile wie Antennen gehen oft verloren (glatte Platten lassen Rippen und Spitzen absichtlich weg). Bei glatten Platten werden sanfte Schrägen quer zur Platte zu Stufen, und einfache Formen erreichen den gewählten Detailgrad nicht (mehr Blöcke bringen dort nichts). Eine Farbe, die so dunkel ist wie die Schattenseite, kann verschwinden. Die im Bild unsichtbare Seite ist geraten (mit Spiegelebene: von der Gegenseite übernommen, die Unterseite bleibt meist in der Hauptfarbe). Höchstens fünf Farben; große Flächen färben die Platten, kleine werden dünne aufgesetzte Blöcke (nur bei **Glatte Platten**, nicht auf Schrägen und schmalen Teilen). Vorn und hinten werden nicht immer richtig erkannt (etwa 9 von 10); dann **Bug/Heck tauschen**.

Ohne Oberfläche: `mise run ship -- [--lage auto|liegend|ki] [--farben aus|normal|fein] <Bild> [weitere Bilder]` (`--lage` entspricht der Einstellung **Lage**; `--farben` setzt dünne Farbfelder auf die Platten: `aus` keine, `normal` höchstens 40 % zusätzliche Blöcke, `fein` höchstens 100 %, zusammen nie mehr als 2000); die Datei heißt wie das erste Bild, die Pfade relativ zum Projektordner oder absolut angeben.

## Schiffe ansehen

`mise run app` starten und im Reiter **Meine Schiffe** ein Schiff wählen.

- **Texturen** (Schalter neben **Kantenlinien**, im Browser gemerkt): Die Ansicht nutzt die Blocktexturen des installierten Spiels (`AVORION_DIR`, sonst Suche in den Steam-Bibliotheken). Sie werden nur gelesen, verkleinert unter `.work/textures` zwischengespeichert und lokal ausgeliefert; sie gehören dem Spiel und kommen nicht ins Projekt. Ohne Spiel bleibt die Ansicht einfarbig. Die Darstellung ist eine Annäherung an das Spiel.
- **Ansichten:** Hülle, Innenleben (Hülle durchsichtig), Blocktypen, Schnitt (Achse und Regler).
- **Maus:** Ziehen dreht, rechte Taste verschiebt, Mausrad zoomt, Klick zeigt Angaben zum Block.
- **Tastatur** (3D-Ansicht im Fokus): Pfeiltasten drehen, `+`/`-` zoomen, Eingabe wählt den Block in der Mitte, Escape hebt die Wahl auf.
- **Blockgruppen:** rechts anklicken zum Aus- und Einblenden (nicht in der Ansicht „Hülle“).
