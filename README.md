# Avorion-Schiffsgenerator

Ziel: aus einem Bild oder einer Beschreibung ein flugfähiges Avorion-Schiff erzeugen.

## Stand

- **Geht:** gespeicherte Schiffe im Browser ansehen.
- **Geht:** Blockwerte, Kosten, Slots und Blockformen im Spiel messen.
- **Geht:** aus einem Bild ein farbiges Blockschiff erzeugen und nach Avorion exportieren (nur die Hülle, noch ohne Antrieb).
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
| `mise run ship -- <Bild>` | Schiff ohne Oberfläche erzeugen, Ergebnis in `.work/ships` |
| `mise run web-build` | Oberfläche neu bauen (nach Änderungen nötig) |
| `mise run calibrate` | Blockwerte, Kosten und Slots messen, schreibt nach `data/` |
| `mise run calibrate-shapes` | Blockformen und Ausrichtung messen, schreibt nach `data/` |
| `mise run setup-ai` | KI-Pakete, TripoSG und Modelle laden |
| `mise run shapes` | 3D-Formen aus den Bildern in `.work/images` erzeugen |
| `mise run gallery` | Formen auf http://127.0.0.1:8765/ ansehen |
| `mise run test`, `mise run web-test` | Tests (Python, Oberfläche) |
| `mise run test-game`, `mise run test-ai` | Tests mit Avorion-Server bzw. GPU |

## Schiffe erzeugen

`mise run app` starten, im Reiter **Erzeugen** ein Bild wählen oder hineinziehen. Nach etwa einer Minute steht das Schiff.

- **Gute Bilder:** ein einzelnes Schiff, schräg von vorn oben, ganz im Bild, ruhiger Hintergrund.
- **Einstellen:** Detailgrad (ungefähre Blockzahl), Bauweise (**Glatte Platten**: große ebene Flächen und lange Kanten, Voreinstellung; **Feine Keile**: Zellraster mit allen Keilformen), bei Platten die Plattenrichtung (automatisch, waagerecht, senkrecht, quer), Ausrichtung (**Automatisch gerade**: das Schiff wird an seiner Spiegelebene gerade gedreht, das schlankere Ende kommt nach vorn; **Wie von der KI**: unverändert), Symmetrie (an der gefundenen Ebene), Länge, Leuchtblöcke, längs/quer (wenn das Schiff quer liegt), Bug/Heck und oben/unten tauschen. Jede Änderung baut das Schiff in wenigen Sekunden neu.
- **Exportieren:** speichert nach `%APPDATA%\Avorion\ships`. Gibt es den Namen schon, wird „(2)“ angehängt.
- **Grenzen:** Dünne Teile wie Antennen gehen oft verloren (glatte Platten lassen Rippen und Spitzen absichtlich weg). Bei glatten Platten werden sanfte Schrägen quer zur Platte zu Stufen, und einfache Formen erreichen den gewählten Detailgrad nicht (mehr Blöcke bringen dort nichts). Eine Farbe, die so dunkel ist wie die Schattenseite, kann verschwinden. Die im Bild unsichtbare Seite ist geraten (mit Spiegelebene: von der Gegenseite übernommen, die Unterseite bleibt meist in der Hauptfarbe). Höchstens fünf Farben; große Flächen färben die Platten, kleine werden dünne aufgesetzte Blöcke (nur bei **Glatte Platten**, nicht auf Schrägen und schmalen Teilen). Vorn und hinten werden nicht immer richtig erkannt (etwa 9 von 10); dann **Bug/Heck tauschen**.

Ohne Oberfläche: `mise run ship -- <Bild>`; den Pfad zum Bild relativ zum Projektordner oder absolut angeben.

## Schiffe ansehen

`mise run app` starten und im Reiter **Meine Schiffe** ein Schiff wählen.

- **Ansichten:** Hülle, Innenleben (Hülle durchsichtig), Blocktypen, Schnitt (Achse und Regler).
- **Maus:** Ziehen dreht, rechte Taste verschiebt, Mausrad zoomt, Klick zeigt Angaben zum Block.
- **Tastatur** (3D-Ansicht im Fokus): Pfeiltasten drehen, `+`/`-` zoomen, Eingabe wählt den Block in der Mitte, Escape hebt die Wahl auf.
- **Blockgruppen:** rechts anklicken zum Aus- und Einblenden (nicht in der Ansicht „Hülle“).
