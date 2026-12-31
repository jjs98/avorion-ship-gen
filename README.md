# Avorion-Schiff

Ein Skill für KI-Werkzeuge: Du zeigst Bilder oder beschreibst ein Schiff, die KI modelliert es, baut
es für [Avorion](https://store.steampowered.com/app/445220/Avorion/) fertig aus und legt es in deinen
Schiffsordner.

- **Form** aus Kugeln, Röhren, Platten und Schrägen, nach deinen Vorlagen oder frei
- **Innenausbau** nach Klasse: Triebwerke, Gyroskope, Strom, Quartiere, Schild, Fracht, Panzerung
- **Geschütztürme** mit eigenen Designs in den Farben des Schiffs
- **Ziele** für Kosten, Systemplätze, Tempo, Wendigkeit, Torpedos und Jäger
- **Test** auf einem eigenen Server des Spiels, ohne deine Spielstände zu berühren

## Voraussetzungen

- [uv](https://docs.astral.sh/uv/) (auch über [mise](https://mise.jdx.dev)); uv richtet den Rest beim ersten Start ein
- ein KI-Werkzeug, das Bilder ansehen und Befehle ausführen kann
- Avorion, nur für den Test und zum Fliegen. Es wird über Steam gefunden, sonst `AVORION_DIR` setzen.

Eine Grafikkarte oder lokale KI-Modelle braucht es nicht.

## Installieren

Repo holen und den Skill für alle Projekte einrichten:

```
git clone https://github.com/jjs98/avorion-ship-gen
cd avorion-ship-gen
uv run --project skills/avorion-schiff avorion-schiff installieren
```

| Werkzeug | Ordner | nur dieses |
|---|---|---|
| Claude Code | `~/.claude/skills` | `--fuer claude` |
| Codex, Gemini CLI, Cursor, GitHub Copilot und andere | `~/.agents/skills` | `--fuer andere` |

`--projekt <Ordner>` richtet ihn nur für ein Projekt ein. Nach einem Update den Befehl wiederholen.

Claude Code kann ihn auch als Plugin laden:

```
/plugin marketplace add jjs98/avorion-ship-gen
/plugin install avorion-schiff@avorion-schiff
```

Werkzeuge ohne Skills: der KI sagen, sie soll `skills/avorion-schiff/SKILL.md` lesen und befolgen.
Wer direkt in diesem Repo arbeitet, muss nichts installieren.

## Benutzen

In Claude Code `/avorion-schiff`, sonst einfach sagen, was du willst:

> Bau mir ein Avorion-Schiff nach diesen Bildern: Frachter, 80 m, höchstens 500.000 Credits.

Die KI fragt, was fehlt, zeigt dir Bilder und ändert, was dir nicht gefällt. Am besten sind gerade
Ansichten von vorn, von der Seite und von oben. Am Ende
öffnet sich eine 3D-Ansicht zum Drehen, mit den Texturen aus deinem Spiel und einem Schnitt durchs
Innere. Die Arbeitsdateien liegen in `schiffe/<name>/`; mit
`schiff.py` lässt sich ein Schiff später weiter ändern.

## Was ein Schiff kostet

Drei Probeläufe (31.12.2026), je von der ersten Frage bis zum Servertest, ohne spätere Änderungswünsche:

| Schiff | Modell | neu gelesen | Ausgabe | aus dem Cache | Dauer |
|---|---|---|---|---|---|
| TIE-Fighter nach 5 Bildern | Claude Opus 5.6 | 126.000 | 22.000 | 1,7 Mio. | 15 min |
| Falke nach 5 Bildern | Claude Opus 5.6 | 120.000 | 25.000 | 1,6 Mio. | 12 min |
| Bergbau-Kahn nach Beschreibung | Claude Sonnet 5.6 | 82.000 | 10.000 | 1,3 Mio. | 9 min |

In „neu gelesen“ stecken rund 48.000 Tokens, die das Werkzeug selbst beim Start braucht. „Aus dem Cache“
ist derselbe Verlauf, der bei jedem der rund 20 Schritte erneut gelesen wird, und zählt nur zu einem
Bruchteil. Der Rechner baut und testet selbst; das kostet keine Tokens.

## Befehle

Die KI ruft sie selbst auf, sie gehen aber auch von Hand (`uv run --project skills/avorion-schiff
avorion-schiff …` oder in diesem Repo `mise run schiff -- …`):

| Befehl | Zweck |
|---|---|
| `neu <Ordner>` | leeres Skript anlegen |
| `ansehen <schiff.py>` | Bild der Hülle neben den Vorlagen |
| `bauen <schiff.py>` | Innenausbau und Türme, schreibt `schiff.xml` und `schiff.png` |
| `testen <schiff.xml>` | auf dem Spielserver laden und Werte vergleichen |
| `zeigen <schiff.xml>` | 3D-Ansicht mit den Texturen des Spiels im Browser, schreibt `ansicht.html` |
| `uebernehmen <schiff.xml> <Name>` | in den Schiffsordner legen, überschreibt nie |
| `umgebung` | zeigt, ob Spiel und Schiffsordner gefunden werden |
| `installieren` | Skill für KI-Werkzeuge einrichten |

Alle Einstellungen eines Schiffs: [einstellungen.md](skills/avorion-schiff/references/einstellungen.md).

## Texturen

Dieses Repo enthält keine Dateien aus Avorion. Die 3D-Ansicht liest die Texturen aus deinem installierten
Spiel und packt sie in `ansicht.html`. Diese Datei ist nur für dich: bitte nicht veröffentlichen.

## Grenzen

- Der Test prüft Laden, Systemplätze, Preis und Drehraten. Er ist kein Probeflug.
- Mit dem Spiel geprüft ist alles nur unter Windows; unter Linux laufen die Tests ohne Spiel.
- Schräge Flächen in alle Richtungen gibt es nur bei Kugeln; verjüngte Röhren haben feine Stufen.
- Beschriftungen und sehr feine Muster gehen nicht. Höchstens 8 Farben und 4000 Blöcke.
- Die Blockwerte sind im Spiel gemessen (Dezember 2026). Nach einem Spielupdate können sie abweichen.

## Entwickeln

```
mise install
mise run setup
mise run test        # ohne Spiel
mise run test-game   # mit dem Server des Spiels
```

Aufbau und Regeln stehen in [AGENTS.md](AGENTS.md), die Messungen in [docs/messungen](docs/messungen),
Änderungen in [CHANGELOG.md](CHANGELOG.md). Lizenz: [MIT](LICENSE).

Kein offizielles Projekt von Boxelware. Avorion gehört seinen Rechteinhabern.
