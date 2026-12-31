# Hinweise für KI-Werkzeuge

Dieses Repo ist ein Skill, der Schiffe für das Spiel Avorion baut.

- **Ein Schiff bauen oder ändern:** `skills/avorion-schiff/SKILL.md` lesen und befolgen.
- **Am Skill selbst arbeiten:** weiterlesen.

## Aufbau

| Ort | Inhalt |
|---|---|
| `skills/avorion-schiff/` | der ganze Skill, für sich lauffähig: Anleitung, Python-Code, Messdaten |
| `…/src/avogen/model/` | Grundformen (`parts.py`) und Bilder (`picture.py`) |
| `…/src/avogen/build/` | Blocktypen, Prüfung, Turmsockel, Turmdesigns |
| `…/src/avogen/interior/` | Panzerung, Innenausbau, Werte, Ziele |
| `…/src/avogen/calibration/` | Messungen und Test auf dem Spielserver |
| `.claude/skills/`, `.agents/skills/` | nur Verweise auf den Skill, für die Arbeit in diesem Repo |
| `tests/` | Tests |

## Regeln

- Werkzeuge über mise: `mise run setup`, `mise run test`, `mise run test-game` (braucht Avorion).
- Alle Blöcke berühren sich genau und überlappen nie; `check_ship` muss leer bleiben.
- Neue Schiffe bekommen fensterlose Hülle, keine Smart-Hülle.
- Den Spielordner und vorhandene Schiffe nie verändern. Nur selbst gestartete Server beenden.
- Gebaute Schiffe und Vorlagenbilder (`schiffe/`) nicht committen.
- Keine Texturen, Bilder oder andere Dateien des Spiels committen, auch keine `ansicht.html`: Dafür gibt es
  keine Lizenz. `tests/test_viewer.py` prüft das.
- Texte für Nutzer auf Deutsch, Code und Kommentare auf Englisch.
- Ändert sich ein Befehl oder eine Einstellung, auch `SKILL.md` und `references/` anpassen.
