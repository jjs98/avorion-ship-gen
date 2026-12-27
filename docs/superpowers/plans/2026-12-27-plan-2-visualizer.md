# Plan 2: Visualizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Vorhandene Avorion-Schiffe werden lokal im Browser in 3D gezeigt, mit exakten Schrägen, vier Ansichten und Blockauskunft.

**Architecture:** Ein FastAPI-Backend liest Schiffsdateien (nur lesend) und liefert JSON. Ein Frontend (Vite, TypeScript, three.js) baut daraus die Geometrie. Die Blockformen stammen aus einer Messung am Spiel und liegen als Datei im Projekt.

**Tech Stack:** Python 3.10, FastAPI, uvicorn; Node 26 über mise, TypeScript, Vite, Vitest, three.js.

**Spec:** `docs/superpowers/specs/2026-12-27-avorion-schiffsgenerator-design.md` (Baustein 9, Reihenfolge Punkt 2)

## Global Constraints

- Server nur an `127.0.0.1`, Port 8770. Keine externen URLs zur Laufzeit, keine Telemetrie.
- Oberfläche deutsch.
- `%APPDATA%\Avorion` und der Spielordner werden nur gelesen. Der Testserver schreibt nur unter `.work/server`.
- Vorhandene Schiffe des Nutzers werden nicht ins Repo übernommen.
- Python nur über mise/uv, Node nur über mise (`node = "26"` in `mise.toml`), Versionen in Lockfiles.
- Kein Code aus TripoSG/torch in der App-Umgebung nötig.
- Export, Generator und Schätzwerte gehören nicht in diesen Plan.

## Review Focus

- Unbekannter oder namenloser Blocktyp (Typ 0 kommt in vier von fünf Schiffen vor): als Quader zeigen, Typ 0 heißt „Hülle (Typ 0)", andere „Unbekannt (Typ N)". Kein Absturz.
- Kaputte oder fremde XML-Datei im Schiffsordner: Liste bleibt nutzbar, die Datei meldet einen verständlichen Fehler.
- Schiffsname mit Umlaut, Leerzeichen oder Pfadteilen (`..\`): Umlaute und Leerzeichen gehen, Ausbruch aus dem Ordner nicht.
- Schiffsordner fehlt oder ist leer: Hinweis statt leerer Seite.
- Großes Schiff (2000 Blöcke): bleibt beim Drehen flüssig, ein Draw-Call je Materialgruppe statt je Block.

## Gemessene Fakten (Vorversuch, in Task 1 festzuhalten)

- Achscodes für `look`/`up`: 0 −x, 1 +x, 2 −y, 3 +y, 4 −z, 5 +z.
- Eine Form ist die konvexe Hülle einer Teilmenge der acht Quaderecken. Eckennummer = 4·x + 2·y + z mit 0 = untere, 1 = obere Koordinate. Bei `look=1, up=3`:

| Form | Ecken |
|---|---|
| Box | 0–7 |
| Edge | 0,1,4,5,6,7 |
| Corner | 0,4,5,6 |
| InnerCorner | 0,1,2,4,5,6,7 |
| OuterCorner | 0,1,4,5,6 |
| TwistedCorner1 | 0,1,2,5 |
| TwistedCorner2 | 1,4,5,6 |
| FlatCorner | 0,2,4,5,7 |

- Andere Ausrichtung: Drehmatrix R = M(look, up) · M(1, 3)⁻¹, wobei M die Spalten (up × look, up, look) hat. Geprüft an 7 Formen × 24 Ausrichtungen, keine Abweichung.
- Das Spiel meldet für die Ecken 108, 109, 112 das Volumen 1/4 des Quaders; geometrisch sind es 1/6, 1/6, 1/3. Beides festhalten, weil Kosten und Masse dem Spielwert folgen.
- Blocktyp 0 hat dieselbe Masse, dasselbe Volumen und denselben Preis wie Hull (1).

Vorlagen des Vorversuchs: `orient.py`, `patch.py`, `rays.py`, `fit.py` im Scratchpad; der Dispatch nennt den Pfad.

---

### Task 1: Blockformen messen und bereitstellen

**Files:**
- Create: `src/avogen/calibration/shapes.py`, `src/avogen/blockshapes.py`, `data/block_shapes.json`
- Modify: `src/avogen/calibration/server.py` (nur falls für den Strahlmodus nötig), `src/avogen/calibration/mod/data/scripts/sector/avocal.lua`, `mise.toml` (Task `calibrate-shapes`)
- Test: `tests/test_blockshapes.py`, `tests/test_calibration_server.py` (Spieltest)

**Interfaces:**
- Produces:
  - `data/block_shapes.json`: `{"axes": [[-1,0,0],...], "corners": {"Box": [...], "Edge": [...], ...}, "types": {"<typ-id>": "<Form>"}, "volume_factors": {"<typ-id>": float}}`. `types` enthält jeden Typ aus `block_types.json` plus `0`.
  - `avogen.blockshapes.shape_of(type_id: int) -> str` (unbekannt → `"Box"`)
  - `avogen.blockshapes.rotation(look: int, up: int) -> tuple[Vec3, Vec3, Vec3]` (Zeilen der Matrix; `look` und `up` auf derselben Achse → `ValueError`)
  - `avogen.blockshapes.block_vertices(block: Block) -> list[Vec3]`: Eckpunkte in Schiffskoordinaten

- [ ] **Step 1: Failing tests**

```python
def test_edge_default_orientation_drops_the_two_low_x_high_y_corners():
    block = make_block(type=100, look=1, up=3, lower=(0, 0, 0), upper=(2, 4, 6))
    assert set(block_vertices(block)) == {
        (0, 0, 0), (0, 0, 6), (2, 0, 0), (2, 0, 6), (2, 4, 0), (2, 4, 6)}

def test_unknown_type_is_a_box():
    assert shape_of(99999) == "Box" and shape_of(0) == "Box"

def test_every_type_has_a_shape():
    types = json.loads(TYPES.read_text())
    shapes = json.loads(SHAPES.read_text())["types"]
    assert {str(t) for t in types.values()} | {"0"} <= set(shapes)

def test_look_and_up_on_the_same_axis_is_an_error():
    with pytest.raises(ValueError): rotation(1, 0)

@pytest.mark.parametrize("path", OWN_SHIPS)   # skip, wenn der Ordner fehlt
def test_vertices_of_real_ships_stay_inside_their_box(path): ...
```

- [ ] **Step 2: Tests laufen lassen**, `mise run test` → FAIL (Modul fehlt)
- [ ] **Step 3: Strahlmessung einbauen.** `mise run calibrate-shapes` misst jeden Typ bei 1/3 und die sieben Hull-Formen in allen 24 Ausrichtungen, bestimmt je Typ die Eckenmenge und schreibt `data/block_shapes.json`. Passt ein Typ zu keiner Form vollständig (z. B. Turmsockel, Schiffsname), bekommt er `Box` und steht mit Passung in `"unfitted"`. Bestehendes `mise run calibrate` liefert unverändert dasselbe Ergebnis.
- [ ] **Step 4: `blockshapes.py` umsetzen**, liest nur die JSON-Datei, keine Abhängigkeiten.
- [ ] **Step 5: Spieltest** (Marker `game`): eine zufällige, nicht in 1/3 gemessene Ausrichtung je Hull-Form wird im Spiel abgetastet und stimmt mit `block_vertices` überein.
- [ ] **Step 6:** `mise run test`, `mise run test-game` → PASS; Bericht `docs/results/2026-12-machbarkeit.md` anpassen: Zeilen „Schrägen/Ecken" und „Blocktyp 0" auf den neuen Stand (Form und Ausrichtung gemessen; Masse und Preis über Volumenfaktor nur an Hull geprüft).
- [ ] **Step 7: Commit** `feat: Blockformen und Ausrichtung aus dem Spiel messen`

### Task 2: Backend

**Files:**
- Create: `src/avogen/app/__init__.py`, `src/avogen/app/server.py`, `src/avogen/app/catalog.py`
- Modify: `pyproject.toml` (Gruppe `app`: `fastapi`, `uvicorn`; Gruppe `dev`: `httpx`), `uv.lock`, `mise.toml`
- Test: `tests/test_app.py`

**Interfaces:**
- Consumes: `read_ship`, `ShipFormatError`, `block_shapes.json`, `block_types.json`
- Produces:
  - `create_app(ships_dir: Path, static_dir: Path | None = None) -> FastAPI`
  - `GET /api/ships` → `{"folder": str, "folder_exists": bool, "ships": [{"name": str}]}`, sortiert, nur `*.xml` direkt im Ordner
  - `GET /api/ships/{name}` → `{"name", "size": [x,y,z], "blocks": [{"id","parent","lower","upper","type","material","look","up","color","secondaryColor"}]}`; 404 unbekannt, 422 mit deutscher `detail` bei kaputter Datei
  - `GET /api/catalog` → `{"axes", "corners", "types": {"<id>": {"name", "shape", "group"}}, "materials": [{"name","color"}]}`. `group` ist eins von `huelle, panzerung, antrieb, energie, schild, fracht, crew, hangar, torpedo, rechner, licht, sonstiges`. `name` ist deutsch; Material: Eisen, Titan, Naonit, Trinium, Xanion, Ogonit, Avorion.

- [ ] **Step 1: Failing tests** für: Liste ignoriert `.meta`, `.png` und Unterordner; Name „Schöner Frachter" ladbar; `..%2F..%2Fgeheim` und `..\\geheim` → 404 ohne Lesen außerhalb; kaputte XML → 422; fehlender Ordner → `folder_exists: false`; Katalog kennt Typ 0 als „Hülle (Typ 0)" und jeden Typ aus `block_types.json`.
- [ ] **Step 2:** FAIL bestätigen, umsetzen, PASS bestätigen.
- [ ] **Step 3:** Host-Prüfung: Anfragen mit fremdem `Host`-Header werden abgelehnt (`TrustedHostMiddleware`, erlaubt `127.0.0.1`, `localhost`), mit Test.
- [ ] **Step 4:** `mise run app` startet auf `127.0.0.1:8770`; belegter Port → deutsche Meldung.
- [ ] **Step 5: Commit** `feat: lokales Backend für Schiffsdaten`

### Task 3: Frontend

**Files:**
- Create: `web/package.json`, `web/package-lock.json`, `web/tsconfig.json`, `web/vite.config.ts`, `web/index.html`, `web/src/{main,api,geometry,viewer}.ts`, `web/src/style.css`
- Modify: `mise.toml` (`node = "26"`, Tasks `web-build`, `web-test`; `setup` installiert auch `web`; `app` baut vorher, falls `web/dist` fehlt), `.gitignore`
- Test: `web/src/geometry.test.ts`

**Interfaces:**
- Consumes: die drei API-Antworten aus Task 2
- Produces: `buildGeometry(blocks, catalog, colorMode: "ship" | "group"): { positions, normals, colors, blockOfTriangle }` – reine Funktion ohne WebGL

- [ ] **Step 1: Failing tests** (Vitest): Box hat 12 Dreiecke; Edge bei 1/3 hat 8; alle Normalen zeigen vom Schwerpunkt weg; Volumen aus Dreiecken je Form = 1, 1/2, 1/6, 5/6, 1/3, 1/6, 1/6, 1/3; Edge in allen 24 Ausrichtungen behält Volumen 1/2 und liegt im Quader; unbekannter Typ → Box; `color` „ff112233" → RGB 11,22,33 (vorne steht Alpha); 2000 Blöcke unter 500 ms.
- [ ] **Step 2: `geometry.ts` umsetzen.** Flächen aus der Eckenmenge über die Ebenen der konvexen Hülle, je Form einmal berechnet.
- [ ] **Step 3: Oberfläche.** Links Schiffsliste mit Suchfeld, Mitte 3D, rechts Auskunft. Knöpfe **Hülle | Innenleben | Blocktypen | Schnitt**:
  - Hülle: Farben des Schiffs, dezente Kantenlinien (abschaltbar)
  - Innenleben: Gruppen `huelle`, `panzerung`, `licht` und `sonstiges` durchsichtig (15 %), Rest deckend in Gruppenfarbe
  - Blocktypen: deckend in Gruppenfarbe, Legende mit Anzahl je Gruppe; Klick auf einen Eintrag blendet die Gruppe aus/ein
  - Schnitt: Achse x/y/z und Schieberegler, dazu Farben wie Blocktypen
  - Klick auf einen Block hebt ihn hervor und zeigt Name, Material, Maße, Ausrichtung, Block-ID
  - „Ansicht zurücksetzen", Vorn/Seite/Oben; Maße und Blockzahl des Schiffs
- [ ] **Step 4:** Zustände: leer, Ordner fehlt, Datei kaputt, Server weg – je ein deutscher Hinweis. Bedienbar mit Tastatur, sichtbarer Fokus, ab 900 px Breite ohne Überlappung.
- [ ] **Step 5:** `mise run web-test` PASS, `mise run web-build` ohne Fehler; das Backend liefert `web/dist` aus.
- [ ] **Step 6: Commit** `feat: Visualizer im Browser`

### Task 4: Abnahme an echten Schiffen

**Files:**
- Modify: `README.md` (neu, kurz: Einrichten, Starten, Bedienen)

- [ ] **Step 1:** Alle fünf Schiffe öffnen, alle Ansichten durchgehen, Konsole ohne Fehler.
- [ ] **Step 2: Spiegelung prüfen.** Das Vorschaubild `Explorer0.xml.png` stammt aus dem Spiel. Stimmen links/rechts und Schrägen überein? Falls gespiegelt: z beim Aufbau der Szene umkehren, Test ergänzen.
- [ ] **Step 3:** Flüssigkeit mit einem erzeugten 2000-Block-Schiff (nicht im Schiffsordner des Nutzers).
- [ ] **Step 4: Commit** `docs: Visualizer beschreiben`

## Reihenfolge

Task 1 → 2 → 3 → 4, danach Gesamtprüfung des Branches `feat/visualizer` gegen `feat/machbarkeit`.
