# Text zu Bild Implementation Plan (Plan 5)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Der Nutzer beschreibt ein Schiff, bekommt vier Bilder, wählt eins, und daraus entsteht das Schiff wie aus einem eigenen Bild.

**Architecture:** Ein eigener Prozess (`imagegen/worker.py`) mit eigener Python-Umgebung erzeugt die Bilder mit Z-Image-Turbo. `src/avogen/app/pictures.py` startet und überwacht ihn, mit derselben KI-Sperre wie die 3D-Erzeugung. Das gewählte Bild geht im Browser in die vorhandene Bilderliste, ab da läuft alles wie bisher.

**Tech Stack:** diffusers (Umgebung `imagegen/`), FastAPI, TypeScript.

**Spec:** `docs/superpowers/specs/2026-12-27-avorion-schiffsgenerator-design.md` (Ablauf Schritt 1, Baustein 2, Reihenfolge Schritt 5)

## Global Constraints

- Modell: `Tongyi-MAI/Z-Image-Turbo`, Revision `f332072aa78be7aecdf3ee76d5c247082da564a6`, Apache-2.0, 32,9 GB, nach `.work/models/Z-Image-Turbo`. Nur lokal: `local_files_only`, die Beschreibung verlässt den Rechner nie.
- Höchstens ein KI-Lauf zur Zeit (Bilder oder Formen), auch über Prozesse hinweg (`ai.lock`); nach dem Ende ist der Grafikspeicher frei.
- Paketversionen von TripoSG in `pyproject.toml` und `uv.lock` bleiben unverändert.
- Texte der Oberfläche deutsch, Kommentare englisch und sparsam. Keine Bilder, Modelle oder Aufträge in git.
- Ohne geladenes Modell läuft alles andere weiter; die App sagt, was fehlt: `mise run setup-bilder`.

## Review Focus

- Modell oder Umgebung fehlt oder ist unvollständig: klare Meldung, keine halbe Anzeige.
- Abbrechen während der Bilder: Prozess weg, Grafikspeicher frei, ein neuer Auftrag startet sofort.
- Während der Bilder wird ein Schiff gestartet (auch per `mise run ship`): verständliches 409.
- Leere, sehr lange oder mehrzeilige Beschreibung, Umlaute und Anführungszeichen.
- Neu laden der Seite, während Bilder entstehen: der Lauf ist wieder da.

---

### Task 1: Bilder erzeugen (Koordinator)

**Files:** Create `imagegen/{pyproject.toml,uv.lock,worker.py}`

**Interfaces:** Produces: `python imagegen/worker.py <Auftragsordner> <Modellordner>`; liest `prompt.json` `{"prompt": str, "seeds": [int], "size": int}`, schreibt `image<n>.png` (erst vollständig, dann sichtbar); JSON-Zeilen auf stdout: `{"step": str}`, `{"image": n}`, `{"error": str}`, `{"done": true}`; Exit 0/1.

- [ ] Speicher, Dauer und Bildstil mit echten Beschreibungen messen, deutsch und englisch; Grafikspeicher muss auf 16 GB reichen.
- [ ] Ein Bild durch die 3D-Erzeugung schicken. Commit.

### Task 2: Einrichten und Server

**Files:** Create `src/avogen/app/pictures.py`, `tests/test_pictures.py`; Modify `src/avogen/shape/setup.py`, `src/avogen/app/server.py`, `src/avogen/app/jobs.py` (nur was geteilt wird), `mise.toml`, `README.md`

**Interfaces:**
- Consumes: Task 1; `_AiLock`, `_Process` aus `jobs.py`.
- Produces:
  - `mise run setup-bilder`: `uv sync --project imagegen` und Modell-Download mit fester Revision und `MARKER`; nicht Teil von `setup-ai`.
  - `GET /api/pictures/available` → `{"available": bool, "reason": str | null}`
  - `POST /api/pictures` `{"prompt": str}` (1 bis 500 Zeichen nach Trimmen, Zeilenumbrüche werden Leerzeichen) → `{"id": str}`; 422 bei ungültiger Beschreibung, 409 wenn die KI belegt ist, 503 wenn nicht eingerichtet
  - `GET /api/pictures/{id}` → `{"state": "running"|"done"|"failed"|"cancelled", "step", "message", "prompt", "images": [n, …]}`; Bilder erscheinen einzeln, sobald sie fertig sind
  - `GET /api/pictures/{id}/{n}` → PNG; `DELETE /api/pictures/{id}` bricht ab und kehrt zurück, wenn der Prozess weg ist
- [ ] Vier zufällige Startwerte je Lauf, in `prompt.json` gespeichert. Höchstens 10 alte Läufe in `.work/pictures`.
- [ ] Zeitgrenze je Schritt und Prozessbaum wie bei Schiffen; Serverende beendet den Lauf.
- [ ] Tests mit einem Ersatzprozess, ohne KI. Commit.

### Task 3: Oberfläche

**Files:** Create `web/src/pictures.ts`, `web/src/picturesPanel.ts`, Tests; Modify `web/index.html`, `web/src/{api,main,generate}.ts`, CSS

- [ ] Über den Bildern: „Beschreibung“ (Textfeld, höchstens 500 Zeichen) und „4 Bilder erzeugen“; Fortschritt, Abbrechen, vier Vorschauen, die nacheinander erscheinen.
- [ ] Klick auf eine Vorschau übernimmt das Bild: Es ersetzt die gewählten Bilder (mehrere Vorschauen sind verschiedene Schiffe, nicht Ansichten), der Dateiname kommt aus der Beschreibung. „Erzeugen“ startet das Schiff wie bisher. Andere Vorschau wählen bleibt möglich.
- [ ] Nicht eingerichtet: Bereich zeigt den Grund, ohne zu stören. Bei einem alten Server ohne diese API bleibt der Bereich weg.
- [ ] Während Bilder entstehen, ist „Erzeugen“ gesperrt und umgekehrt. Nach dem Neuladen ist der Lauf wieder da.
- [ ] Tastatur und Vorlesen: Vorschauen sind Knöpfe mit Text („Bild 2 von 4 übernehmen“), der gewählte ist markiert. Commit.

### Task 4: Abnahme (Koordinator)

- [ ] Volle Testläufe, Review, dann in der App: Beschreibung → vier Bilder → Auswahl → Schiff mit Innenleben.
