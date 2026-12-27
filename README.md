# Avorion-Schiffsgenerator

Ziel: aus einem Bild oder einer Beschreibung ein flugfähiges Avorion-Schiff erzeugen.

## Stand

- **Geht:** gespeicherte Schiffe im Browser ansehen.
- **Geht:** Blockwerte, Kosten, Slots und Blockformen im Spiel messen.
- **Versuch:** aus einem Bild eine 3D-Form erzeugen (noch kein Schiff).
- **Geplant:** Form in Blöcke, Farben und Export; Innenleben, Vorgaben und Klassen; Text zu Bild.

Schiffe werden nur gelesen, nie verändert.

## Voraussetzungen

- [mise](https://mise.jdx.dev)
- Avorion (ein anderer Spielordner als der voreingestellte: Umgebungsvariable `AVORION_DIR`)
- Nur für die 3D-Formen: NVIDIA-Grafikkarte, git und rund 15 GB Platz

## Einrichten

```
mise install
mise run setup
```

## Befehle

| Befehl | Zweck |
|---|---|
| `mise run app` | Schiffe auf http://127.0.0.1:8770/ ansehen |
| `mise run web-build` | Oberfläche neu bauen (nach Änderungen nötig) |
| `mise run calibrate` | Blockwerte, Kosten und Slots messen, schreibt nach `data/` |
| `mise run calibrate-shapes` | Blockformen und Ausrichtung messen, schreibt nach `data/` |
| `mise run setup-ai` | KI-Pakete, TripoSG und Modelle laden |
| `mise run shapes` | 3D-Formen aus den Bildern in `.work/images` erzeugen |
| `mise run gallery` | Formen auf http://127.0.0.1:8765/ ansehen |
| `mise run test`, `mise run web-test` | Tests (Python, Oberfläche) |
| `mise run test-game`, `mise run test-ai` | Tests mit Avorion-Server bzw. GPU |

## Schiffe ansehen

`mise run app` starten und die Seite im Browser öffnen. Links ein Schiff wählen.

- **Ansichten:** Hülle, Innenleben (Hülle durchsichtig), Blocktypen, Schnitt (Achse und Regler).
- **Maus:** Ziehen dreht, rechte Taste verschiebt, Mausrad zoomt, Klick zeigt Angaben zum Block.
- **Tastatur** (3D-Ansicht im Fokus): Pfeiltasten drehen, `+`/`-` zoomen, Eingabe wählt den Block in der Mitte, Escape hebt die Wahl auf.
- **Blockgruppen:** rechts anklicken zum Aus- und Einblenden (nicht in der Ansicht „Hülle“).
