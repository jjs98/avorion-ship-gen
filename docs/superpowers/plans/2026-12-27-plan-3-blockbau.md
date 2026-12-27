# Plan 3: Blockbau, Farben, Export Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Aus einem Bild entsteht in der App ein farbiges Hüllenschiff aus Avorion-Blöcken, das sich ansehen und exportieren lässt.

**Architecture:** Bild → Freistellen und TripoSG (vorhanden) → Mesh → Raster, das an ebenen Flächen einrastet → Blockform je Zelle durch Minimieren von Formfehler plus Oberfläche → Farben über die geschätzte Kameraposition → Zusammenfassen zu großen Blöcken → Baum → Schiff. Die KI-Schritte laufen in einem eigenen Prozess, damit der Grafikspeicher danach frei ist.

**Tech Stack:** numpy, scipy, trimesh, Pillow (neue Gruppe `build`), FastAPI, TypeScript/three.js.

**Spec:** `docs/superpowers/specs/2026-12-27-avorion-schiffsgenerator-design.md` (Bausteine 3–6, „Export und Fehler", Reihenfolge Punkt 3)

## Global Constraints

- Export nur nach `%APPDATA%\Avorion\ships`, nur auf Knopfdruck des Nutzers. Nie überschreiben: bei gleichem Namen wird eine Nummer angehängt. Tests und Agenten schreiben nie dorthin.
- Standard rund 800 Blöcke, höchstens 2000. Der Algorithmus hängt nicht von dieser Grenze ab.
- Ergebnis: zusammenhängender Baum, keine Überlappungen, keine Nullgrößen, `look` und `up` auf verschiedenen Achsen, höchstens fünf Farben.
- Server nur an `127.0.0.1`. Bilder verlassen den PC nicht. Keine neuen Downloads von Modellen.
- Oberfläche und Fehlermeldungen deutsch. Python über mise/uv, Node über mise.
- Kein Innenleben, keine Vorgaben, keine Klassen (Plan 4). Die App sagt klar, dass das Schiff noch keinen Antrieb hat.
- Ein ganzer Lauf auf dem PC des Nutzers dauert höchstens zwei Minuten, der Blockbau allein höchstens 15 Sekunden.

## Review Focus

- Form aus mehreren Teilen (z. B. zwei Rümpfe): Teile werden mit Blöcken verbunden, nicht verworfen; Krümel unter 0,2 % Volumen entfallen.
- Nicht geschlossenes Mesh: ergibt ein gefülltes Schiff oder eine klare Meldung, keinen Absturz.
- Unsymmetrisches Motiv: Symmetrie wird nicht erzwungen (Automatik), ist aber an- und abschaltbar.
- Kameraposition nicht sicher bestimmbar (Umriss passt zu weniger als 60 %): Schiff entsteht trotzdem, einfarbig in der Hauptfarbe des Bildes, mit Hinweis.
- Zweiter Auftrag während eines laufenden, Abbruch, Schließen der Seite: nie zwei KI-Läufe zugleich, keine verwaisten Prozesse.

## Ergebnisse des Vorversuchs

Skripte und Schiffe: `.superpowers/spike3/` (`build.py`, `build2.py`, `build3.py`; nicht im Git). An den Testformen Inspiration-3 und -4:

| Versuch | Blöcke | Überdeckung mit der Form (IoU) | Eindruck |
|---|---|---|---|
| gleichmäßiges Raster, beste Schräge je Zelle | 1139 | – | Zacken auf glatten Wänden, unbrauchbar |
| eingerastetes Raster + Oberfläche als Kosten, Abstand 5–14 | 480–630 | 0,91–0,92 | glatt, klar erkennbar |
| wie zuvor, Abstand 4–12 | 690–810 | 0,92–0,93 | gut, Standard |
| Abstand 3–12 | 920–1480 | 0,94 | mehr Details |

- TripoSG liefert Schiffe achsparallel: z ist die Längsachse, y oben. Inspiration-4 ist zu 98 % spiegelsymmetrisch, Inspiration-3 zu 32 % (Heck einseitig). Schwelle für die Automatik: 80 %.
- Die geschätzte Kamera (39° seitlich, 23–27° von oben) trifft die echte (40°/25°).
- Schatten müssen vor der Farbwahl herausgerechnet werden: log-Helligkeit als Funktion der sechs Achsrichtungen, angepasst innerhalb gleicher Farbtöne (Chromatizität, nicht Lab), robust gegen Ausreißer.

---

### Task 1: Mesh zu Blöcken

**Files:**
- Create: `src/avogen/build/{__init__,occupancy,grid,solver,merge}.py`, `src/avogen/build/hull.py`
- Modify: `pyproject.toml` (Gruppe `build`: `numpy>=1.26,<2`, `scipy`, `trimesh`, `pillow`; `dev` und `app` schließen sie ein), `uv.lock`
- Test: `tests/test_build.py`, gemeinsame Formdatei `tests/fixtures/block_vertices.json` mit `web/src/geometry.test.ts`

**Interfaces:**
- Produces:
  - `hull.HullOptions(detail: int = 800, symmetry: Literal["auto","on","off"] = "auto", length: float = 30.0)`
  - `hull.build_cells(mesh, options) -> Cells` mit `labels` (Index in `templates`, −1 leer), `cuts` (Schnittpositionen je Achse), `templates`, `symmetric: bool`, `iou: float`
  - `hull.cells_to_ship(cells, colors: np.ndarray | None, palette: list[str], options) -> Ship`; `colors` je Zelle, −1 = beliebig (innen)
  - `hull.check_ship(ship: Ship) -> list[str]`: deutsche Fehlermeldungen, leer = gültig
  - `hull.BuildError(RuntimeError)`

- [ ] **Step 1: Gemeinsame Formdatei.** `block_vertices` für 8 Formen × 24 Ausrichtungen als JSON; Python- und Vitest-Test prüfen dieselbe Datei.
- [ ] **Step 2: Failing tests** mit einfachen Testkörpern (trimesh):

```python
def test_box_becomes_one_block(): ...            # Quader 2x1x4 → 1 Block (symmetrisch: 1), IoU > 0.98
def test_ramp_becomes_wedges_not_stairs(): ...   # Keil mit 45° → mindestens 1 Edge, IoU > 0.95
def test_flat_wall_has_no_wedges(): ...          # Quader mit Kanten zwischen Rasterlinien → nur Box
def test_two_separate_hulls_are_connected(): ... # beide Rümpfe da, ein Baum
def test_crumbs_are_dropped(): ...
def test_open_mesh_still_gives_a_solid(): ...    # Kugel mit entferntem Dreieck
def test_symmetry_auto_on_off(): ...             # auto: symmetrisch → Blöcke exakt gespiegelt
def test_detail_controls_block_count(): ...      # Icosphere: detail 300 < 800 < 1500, je ±25 %; nie > 2000
def test_ship_is_valid(): ...                    # check_ship == []; Überlappung über exakte Form, nicht nur Quader
def test_empty_mesh_is_an_error(): ...           # BuildError mit deutscher Meldung
```

- [ ] **Step 3: Umsetzen** nach `build2.py`/`build3.py`. Gewicht der Oberfläche 3; Abstand der Schnitte so wählen, dass die Blockzahl `detail` trifft (Start 4–12, wenige Schritte). Zusammenfassen: Quader in alle Richtungen, Schrägen (`Edge`) entlang ihrer Längsachse.
- [ ] **Step 4:** `mise run test`, `mise run web-test` → PASS. Beide echten Testformen (`.work/shapes-eigene/meshes`, Test wird übersprungen, wenn sie fehlen): IoU ≥ 0,90, ≤ 15 s, `check_ship` leer.
- [ ] **Step 5: Commit** `feat: 3D-Formen in Blöcke zerlegen`

### Task 2: Farben aus dem Bild

**Files:**
- Create: `src/avogen/build/{camera,colors}.py`
- Test: `tests/test_colors.py`

**Interfaces:**
- Consumes: `Cells`
- Produces:
  - `camera.find_camera(mesh, mask: np.ndarray) -> Camera(yaw, pitch, perspective, score)`
  - `colors.color_cells(mesh, cells, image_rgba: Image.Image, max_colors: int = 5) -> ColorResult(colors, palette: list[str], camera, note: str | None)`; Farben als `"ffRRGGBB"`

- [ ] **Step 1: Failing tests**: gerendertes Testobjekt mit bekannter Kamera wird auf ±5° gefunden; zwei Farben (Rumpf grau, Aufbau rot) landen auf den richtigen Zellen; ein einfarbiges, schattiertes Objekt ergibt genau eine Farbe; unsichtbare Seite bekommt die gespiegelte Farbe, sonst die Hauptfarbe; Maske, die nicht zum Mesh passt (Score < 0,6) → eine Farbe und `note`; nie mehr als fünf Farben.
- [ ] **Step 2: Umsetzen** nach `build3.py`. Leuchtblöcke: Farben, die deutlich heller und satter als der Rest sind, werden zu `Glow`-Typen gleicher Form (nur wenn die Formfamilie es gibt), abschaltbar.
- [ ] **Step 3:** Tests PASS; an beiden Testbildern liegen die Farbflächen richtig (Sichtprüfung durch den Controller).
- [ ] **Step 4: Commit** `feat: Schiffsfarben aus dem Bild übernehmen`

### Task 3: Ablauf, Aufträge, Export

**Files:**
- Create: `src/avogen/app/{jobs,export}.py`, `src/avogen/build/worker.py`
- Modify: `src/avogen/app/server.py`, `mise.toml` (Task `ship`: Bild → XML unter `.work/ships`)
- Test: `tests/test_jobs.py`, `tests/test_export.py`

**Interfaces:**
- `POST /api/jobs` (Bild als Upload, höchstens 20 MB, PNG/JPG/WEBP/BMP) → `{"id"}`; 409, wenn schon einer läuft
- `GET /api/jobs/{id}` → `{"state": "running|done|failed|cancelled", "step": str, "message": str|null}`; `DELETE` bricht ab und beendet den Prozess
- `POST /api/jobs/{id}/build` mit `{"detail","symmetry","length","flip_front","flip_up","glow"}` → baut nur Blöcke und Farben neu, ohne KI
- `GET /api/jobs/{id}/ship` → gleiches Format wie `/api/ships/{name}`, dazu `{"iou","notes","symmetric"}`
- `POST /api/jobs/{id}/export` mit `{"name"}` → `{"name"}` (endgültiger Name)
- Schreibende Anfragen verlangen den eigenen `Origin`-Header (Schutz vor fremden Webseiten).

- [ ] **Step 1: Failing tests** mit einem Ersatz-Worker ohne GPU: Ablauf bis `done`; zweiter Auftrag → 409; Abbruch beendet den Prozess; Fehler des Workers wird als deutsche Meldung sichtbar; kein Bild / zu groß → 422/413; fremder `Origin` → 403; Export: vorhandener Name → „Name (2)", ungültige Zeichen und Gerätenamen (`CON`, `..\x`) abgelehnt, `check_ship`-Fehler verhindert Export, geschriebene Datei ist wieder lesbar und gleich.
- [ ] **Step 2: Umsetzen.** Zwischenergebnisse je Auftrag unter `.work/jobs/<id>` (Bild, Freistellung, Mesh). Fehlende KI-Umgebung oder zu wenig Grafikspeicher → verständliche Meldung mit Befehl.
- [ ] **Step 3:** `mise run test` PASS, ein echter Lauf über die API mit Inspiration-3 unter zwei Minuten.
- [ ] **Step 4: Commit** `feat: Schiffe aus Bildern erzeugen und exportieren`

### Task 4: Oberfläche

**Files:**
- Modify: `web/src/{main,api,viewer}.ts`, `web/index.html`, `web/src/style.css`
- Create: `web/src/generate.ts`, `web/src/generate.test.ts`

- [ ] **Step 1:** Links zwei Reiter **Erzeugen | Meine Schiffe**. Erzeugen: Bild ablegen oder wählen (mit Vorschau), Knopf „Erzeugen", Fortschritt mit Schrittname, „Abbrechen".
- [ ] **Step 2:** Danach Regler Detailgrad (300–2000), Symmetrie (automatisch/an/aus), Länge, Leuchtblöcke, „Bug/Heck tauschen", „Oben/unten tauschen". Änderungen bauen nach kurzer Pause neu; die Kameraansicht bleibt stehen.
- [ ] **Step 3:** Export: Name, Knopf „Nach Avorion exportieren", Rückmeldung mit endgültigem Namen. Dauerhafter Hinweis: „Nur Hülle: Antrieb und Innenleben fehlen noch."
- [ ] **Step 4:** Tests (Vitest) für die Zustandslogik: veraltete Antworten verworfen, Fehler und Abbruch, Knöpfe gesperrt, wenn unpassend. Tastaturbedienbar, ab 900 px ohne Überlappung.
- [ ] **Step 5: Commit** `feat: Schiffe in der App erzeugen`

### Task 5: Abnahme

- [ ] **Step 1:** Controller erzeugt beide Testschiffe in der App, vergleicht mit den Bildern, prüft alle Regler.
- [ ] **Step 2:** README ergänzen.
- [ ] **Step 3:** Export in einen Testordner; das Spiel lädt die Datei auf dem isolierten Testserver (`LoadPlanFromString`, Blockzahl gleich, keine Fehler).
- [ ] **Step 4:** Der Nutzer exportiert ein Schiff, lädt es im Spiel und beurteilt Aussehen, links/rechts und Bugrichtung.
- [ ] **Step 5: Commit** `docs: Erzeugen und Export beschreiben`

## Reihenfolge

Task 1 → 2 → 3 → 4 → 5, danach Gesamtprüfung des Branches `feat/blockbau` gegen `feat/visualizer`.
