# Avorion-Schiffsgenerator

Ziel: aus einem Bild oder einer Beschreibung ein flugfähiges Avorion-Schiff erzeugen.

## Stand

- **Geht:** gespeicherte Schiffe im Browser ansehen.
- **Geht:** Blockwerte, Kosten, Slots und Blockformen im Spiel messen.
- **Geht:** aus einem oder mehreren Bildern ein farbiges Blockschiff erzeugen und nach Avorion exportieren.
- **Geht:** Panzerung und Innenleben (Antrieb, Strom, Crew, Schild, Fracht und mehr) nach Klasse und Auswahl; noch nicht im Spiel geprüft.
- **Geht:** Geschütze auf den Bildern erkennen ([OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble), Apache-2.0): Dort sitzen Turmbasen statt Hüllenblöcken. Aufträge von früher haben keine; dafür das Schiff neu erzeugen.
- **Geht:** Geschützdesigns auf den Turmbasen, in den Farben des Schiffs und in derselben Schiffsdatei: Zwilling, Vierling, schwere Kanone, Gatling, Raketenwerfer, Bergbaulaser, Laser, Point Defense. Die Bauart kommt von der Klasse oder aus der Auswahl „Geschütze“. Im Spiel sind sie zu sehen, sobald ein Geschütz auf der Basis steht.
- **Geht:** Turmbasen genau in Geschützgröße (0,5 bis 4 in halben Schritten), auch nach einer Längenänderung. Gegenüberliegende Basen oben und unten sind gleich groß. Dazu kommen auf ebenen Flächen Plätze für Point Defense (Größe 0,5) und Laser (1, ab 45 m Länge 2; beim Miner Bergbaulaser), abschaltbar im Innenleben. Auf Riesenschiffen bleiben alle Geschütze unter 2 % der Länge (mindestens Größe 0,5). Ob ein Schiff eins ist, sagt die Größe des Cockpits auf den Bildern oder die Auswahl „Gedachte Größe“.
- **Geht:** Träge Schiffe bekommen von selbst mehr Gyroskope und, wenn das nicht reicht, dünnere Panzerung. Ziel ist eine volle Drehung in 12 Sekunden, solange Schub und Bremse brauchbar bleiben. Wer weniger Gyroskope, mehr Triebwerk oder eine feste Panzerung einstellt, behält das.
- **Geht:** Schlanke runde Teile wie Gondeln werden als Zwölfeck gebaut, nicht aus Platten.
- **Geht:** Die App misst beim Erzeugen, wie lange eine 3D-Form braucht, und zeigt die Restzeit. Sind weniger als 7 GB Grafikspeicher frei, warnt sie vor dem Start.
- **Geht:** Bei mehreren Bildern lässt sich zu jedem Bild wählen, welche Seite es zeigt (Vorn, Hinten, Links, Rechts, Oben, Unten), auch nach dem Erzeugen. Das hilft, wenn sich die Umrisse gleichen, wie bei einem TIE Fighter.
- **Geht:** Höchstkosten, Größe, Klasse und Zielwerte werden schon vor dem Erzeugen eingestellt und gelten gleich für das erste Schiff.
- **Geht:** Bei Zeichnungen von allen Seiten bleiben Röhren rund, auch wo die Umrisse allein nur einen Kasten ergeben. Wie rund sie sind, sagen die 3D-Formen der einzelnen Bilder.
- **Geht:** Zielvorgaben für Kosten, Slots, Jäger, Torpedos, Tempo und Wendigkeit.
- **Geht:** vier Bilder aus einer Beschreibung erzeugen, eins wählen und daraus das Schiff bauen.

Vorhandene Schiffe werden nie verändert oder überschrieben.

## Voraussetzungen

- [mise](https://mise.jdx.dev)
- Avorion (ein anderer Spielordner als der voreingestellte: Umgebungsvariable `AVORION_DIR`)
- Zum Erzeugen: NVIDIA-Grafikkarte, git und rund 15 GB Platz
- Für Bilder aus einer Beschreibung: rund 10 GB freier Grafikspeicher und weitere rund 40 GB Platz

## Einrichten

```
mise install
mise run setup
mise run setup-ai   # nur zum Erzeugen
mise run setup-bilder   # nur für Bilder aus einer Beschreibung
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
| `mise run setup-bilder` | Umgebung `imagegen/` und Bildmodell (33 GB) laden |
| `mise run shapes` | 3D-Formen aus den Bildern in `.work/images` erzeugen |
| `mise run gallery` | Formen auf http://127.0.0.1:8765/ ansehen |
| `mise run test`, `mise run web-test` | Tests (Python, Oberfläche) |
| `mise run test-game`, `mise run test-ai` | Tests mit Avorion-Server bzw. GPU |

## Schiffe erzeugen

`mise run app` starten, im Reiter **Erzeugen** ein bis sechs Bilder desselben Schiffs wählen oder hineinziehen (auch nacheinander; je 20 MB, zusammen 60 MB). Nach etwa einer Minute, plus etwa 35 Sekunden je weiteres Bild, steht das Schiff. Für ein anderes Schiff vorher **Alle entfernen**.

- **Mehrere Bilder:** Ein Bild genügt; Ansichten von oben, unten, von der Seite und von hinten machen Form und Farben genauer. Aus jedem Bild entsteht eine eigene 3D-Form, gebaut wird die, deren Umrisse zu allen Bildern am besten passen („Form aus Bild 4“, unter **Form aus** änderbar, ohne neuen KI-Lauf, beim ersten Wechsel in bis zu etwa 20 Sekunden). Sind es gerade Ansichten, die zueinander passen (Zeichnungen: von der Seite, von oben oder unten und von vorn oder hinten, bestätigt von der Form aus einem der Bilder), entsteht zusätzlich eine Form **aus allen Ansichten** aus dem, was in allen Umrissen liegt; gebaut wird sie nur, wenn sie zu den Bildern deutlich besser passt. Ist vorn und hinten dabei nicht erkennbar, gilt: Bug nach rechts wie in den meisten Zeichnungen. Die Farben kommen aus allen passenden Bildern: die Helligkeit wird angeglichen, jede Stelle nimmt das Bild mit der besten Sicht. Alle Bilder sollten dasselbe Schiff vollständig zeigen.
- **Liegen statt stehen:** Ein Bild genau von oben ergibt eine stehende Form. Mit mehreren Bildern zeigt der Vergleich, ob sie liegen muss. Mit einem Bild wird nur hingelegt, wenn es eindeutig ist (Blick von vorn, Form viel flacher als breit und hoch); sonst steht ein Hinweis da. Unter **Lage** lässt sich das ändern: **Automatisch**, **Hingelegt**, **Wie von der KI**.

- **Gute Bilder:** ein einzelnes Schiff, schräg von vorn oben, ganz im Bild, ruhiger Hintergrund.
- **Einstellen:** Detailgrad (ungefähre Blockzahl, Schrägen und Farbfelder kommen dazu), Plattenrichtung (automatisch, waagerecht, senkrecht, quer), Ausrichtung (**Automatisch gerade**: das Schiff wird an seiner Spiegelebene gerade gedreht, das schlankere Ende kommt nach vorn; **Wie von der KI**: unverändert), Symmetrie (an der gefundenen Ebene; bei **Automatisch** bleiben deutliche Teile, die es nur auf einer Seite gibt, etwa ein seitliches Cockpit, auf ihrer Seite, der Rest ist spiegelgleich; **Ein** spiegelt alles), Länge, Leuchtblöcke, längs/quer (wenn das Schiff quer liegt), Bug/Heck und oben/unten tauschen. Jede Änderung baut das Schiff in wenigen Sekunden neu.
- **Exportieren:** speichert nach `%APPDATA%\Avorion\ships`. Gibt es den Namen schon, wird „(2)“ angehängt.
- **Grenzen:** Dünne Teile wie Antennen gehen oft verloren (die Platten lassen Rippen und Spitzen absichtlich weg). Sanfte Schrägen quer zur Platte werden aus Keilen und spitz zulaufenden Eckblöcken über den Stufen gebaut; an schmalen Stellen bleiben Stufen. Einfache Formen erreichen den gewählten Detailgrad nicht (mehr Blöcke bringen dort nichts). Eine Farbe, die so dunkel ist wie die Schattenseite, kann verschwinden. Die im Bild unsichtbare Seite ist geraten (mit Spiegelebene: von der Gegenseite übernommen, die Unterseite bleibt meist in der Hauptfarbe). Höchstens fünf Farben; große Flächen färben die Platten, kleine werden dünne aufgesetzte Blöcke (nicht auf Schrägen und schmalen Teilen). Vorn und hinten werden nicht immer richtig erkannt (etwa 9 von 10); dann **Bug/Heck tauschen**.

Ohne Oberfläche: `mise run ship -- [--lage auto|liegend|ki] [--farben aus|normal|fein] <Bild> [weitere Bilder]` (`--lage` entspricht der Einstellung **Lage**; `--farben` setzt dünne Farbfelder auf die Platten: `aus` keine, `normal` höchstens 40 % zusätzliche Blöcke, `fein` höchstens 100 %, zusammen nie mehr als 4000); die Datei heißt wie das erste Bild, die Pfade relativ zum Projektordner oder absolut angeben.

## Bilder aus einer Beschreibung

Ohne eigenes Bild: im Reiter **Erzeugen** unter **Beschreibung** das Schiff beschreiben (bis 500 Zeichen) und **4 Bilder erzeugen**. Die Bilder erscheinen nacheinander; ein Klick übernimmt eines (es ersetzt die gewählten Bilder), **Erzeugen** baut daraus das Schiff. Ein anderes Bild kann danach immer noch gewählt werden.

- Einmalig `mise run setup-bilder` (Modell [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), Apache-2.0, nach `.work/models`). Ohne das läuft alles andere weiter.
- Alles läuft auf dem eigenen Rechner; die Beschreibung verlässt ihn nie. Die Läufe liegen in `.work/pictures` (die letzten zehn davor bleiben erhalten).
- Es läuft höchstens eine KI zur Zeit: Während Bilder entstehen, kann kein Schiff erzeugt werden und umgekehrt.

## Innenleben

Nach dem Erzeugen steht im Reiter **Erzeugen** der Abschnitt **Innenleben** (Vorgabe: an). Er füllt die fertige Hülle mit Panzerung und Funktionsblöcken, ohne neuen KI-Lauf; die Form bleibt gleich.

- **Klasse** (Jäger „Fighter“, Frachter, Kampfschiff, Miner), **Material** (Vorgabe Titan) und **Panzerung** (Keine, Wenig, Mittel, Viel oder nach Klasse).
- **Komponenten:** Was immer dabei ist, bekommt eine Menge (weniger, normal, mehr). Wählbare Teile und Extras wie Akademie oder Klonkapseln haben zusätzlich einen Haken. Klasse und Material setzen die Haken; eigene Änderungen bleiben, bis **Vorgaben der Klasse** gedrückt wird. Gibt es ein Teil im gewählten Material nicht, steht am Eintrag, welches genommen wird.
- **Werte** (rechts): Tempo, Drehen, Slots, Strom, Crew, Schild, Fracht, Kosten und Hinweise. Sie sind aus Messungen berechnet, nicht im Spiel geprüft.
- Mit Innenleben hat die Hülle samt Farbfeldern höchstens 2600 Blöcke, damit alles in die 4000 Blöcke eines Schiffs passt.
- Die Ansicht **Innenleben** zeigt die Blöcke. Der Export speichert das Schiff mit Innenleben.

**Höchstkosten** (eigener Abschnitt): Credits, Material gesamt und jeder Rohstoff einzeln. **Zielvorgaben** (unter der Klasse): Mindestwerte für Slots, kleine Jäger, Torpedo-Lagerplatz, Tempo und Wendigkeit; leer heißt egal. Mit einer Vorgabe wird das Schiff gleichmäßig größer oder kleiner, die **Länge** kann sich also ändern. Neben den Werten steht je Vorgabe, ob sie erfüllt ist, und sonst der Grund. Was gar nicht geht (etwa ein Hangar unter Trinium), steht schon am Feld. Ohne Innenleben wirken die Vorgaben nicht. Auf der Kommandozeile: `--kosten`, `--materialmenge`, `--max-eisen` bis `--max-avorion`, `--slots`, `--jaeger`, `--torpedos`, `--tempo`, `--wendigkeit`.

Ohne Oberfläche baut `mise run ship` ebenfalls ein Innenleben: `--innen aus` schaltet es ab, `--klasse`, `--material`, `--panzerung`, `--geschuetz`, `--nebengeschuetze`, `--riesenschiff`, `--mit` und `--ohne` stellen es ein. `mise run ship -- --help` listet alles auf.

## Schiffe ansehen

`mise run app` starten und im Reiter **Meine Schiffe** ein Schiff wählen.

- **Texturen** (Schalter neben **Kantenlinien**, im Browser gemerkt): Die Ansicht nutzt die Blocktexturen des installierten Spiels (`AVORION_DIR`, sonst Suche in den Steam-Bibliotheken). Sie werden nur gelesen, verkleinert unter `.work/textures` zwischengespeichert und lokal ausgeliefert; sie gehören dem Spiel und kommen nicht ins Projekt. Ohne Spiel bleibt die Ansicht einfarbig. Die Darstellung ist eine Annäherung an das Spiel.
- **Ansichten:** Hülle, Innenleben (Hülle durchsichtig), Blocktypen, Schnitt (Achse und Regler).
- **Maus:** Ziehen dreht, rechte Taste verschiebt, Mausrad zoomt, Klick zeigt Angaben zum Block.
- **Tastatur** (3D-Ansicht im Fokus): Pfeiltasten drehen, `+`/`-` zoomen, Eingabe wählt den Block in der Mitte, Escape hebt die Wahl auf.
- **Blöcke filtern:** rechts jede Blockart einzeln aus- und einblenden, oder alle auf einmal (nicht in der Ansicht „Hülle“).

## Schiffe im Gespräch bauen

In Claude Code baut der Skill `/avorion-schiff` ein Schiff aus Bildern oder einer Beschreibung: Er
fragt nach den Wünschen, modelliert die Form aus Grundformen (`src/avogen/model`), testet das
Schiff auf dem Server des Spiels und zeigt Bilder davon.
