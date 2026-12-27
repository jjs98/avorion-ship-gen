# Avorion-Schiffsgenerator, Plan 1: Machbarkeit – Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Zusätzlich gilt die Skill `model-escalation` des Nutzers.

**Goal:** Belegen, dass Bild → 3D auf diesem PC brauchbare Schiffsformen liefert und dass Avorion Blocktypen, Schiffswerte und Kosten automatisch ausgibt.

**Architecture:** Ein Python-Paket `avogen` mit drei unabhängigen Teilen: Schiffsformat (XML), Eichung (eigener AvorionServer mit kleinem Lua-Mod) und Formerzeugung (Hintergrund entfernen, TripoSG, GLB). Die Eichung druckt JSON-Zeilen ins Serverprotokoll, Python liest sie aus. Am Ende stehen zwei Berichte und eine Entscheidung des Nutzers.

**Tech Stack:** mise, uv, Python 3.10, pytest, PyTorch 2.6 (CUDA 12.4), TripoSG, BiRefNet, trimesh, three.js.

**Spec:** `docs/superpowers/specs/2026-12-27-avorion-schiffsgenerator-design.md`

## Warum nur Phase 1

Die folgenden Pläne hängen an diesen Ergebnissen: Blocktyp-Zahlen, Formeln und Mesh-Qualität. Sie werden erst nach der Entscheidung in Task 6 im Detail geschrieben.

| Plan | Inhalt | Braucht aus Plan 1 |
|---|---|---|
| 2 | Visualizer für vorhandene Schiffe | Format, Blocktyp-Tabelle |
| 3 | Mesh → Blöcke → Farben → Export | Meshes, Blocktyp-Tabelle |
| 4 | Innenleben, Vorgaben, Klassen, Konfliktlösung | Messwerte, Slot-Grenzen |
| 5 | Text zu Bild (Z-Image-Turbo, Apache-2.0, 32,9 GB Download) | – |

## Global Constraints

- Tools und Aufgaben über `mise.toml`; Befehle als `mise run <task>` oder `mise exec -- <cmd>`.
- Spielordner `D:\Steam\steamapps\common\Avorion` und `%APPDATA%\Avorion` nur lesen. Der Testserver schreibt ausschließlich unter `.work/server`.
- `.work/` (Modelle, Server, Bilder, Meshes) steht in `.gitignore`. Schiffe des Nutzers werden nicht eingecheckt.
- Vor jedem Download Name, Quelle, Größe und Lizenz nennen und auf Zustimmung des Nutzers warten.
- Nicht verwenden: `triposg/flashvdm` und `diso` (EU-Ausschluss bzw. nicht-kommerziell), `briaai/RMBG-1.4` (nicht-kommerziell).
- Material: 0 Eisen, 1 Titan, 2 Naonit, 3 Trinium, 4 Xanion, 5 Ogonit, 6 Avorion.
- Meldungen an den Nutzer auf Deutsch, Code und Bezeichner auf Englisch.
- Nur selbst gestartete Prozesse beenden, per Prozess-ID.

## Downloads (Zustimmung vor Task 4)

| Was | Quelle | Größe | Lizenz |
|---|---|---|---|
| TripoSG-Code, Commit `a2fce33522cebc080247ad35ab811aeeedc19581` | github.com/VAST-AI-Research/TripoSG | klein | MIT, Teile Apache-2.0 |
| TripoSG-Modell, Revision `2c1c516d22d58db486a058d98d31bb6177344e06` | huggingface.co/VAST-AI/TripoSG | 7,9 GB | MIT |
| BiRefNet, Revision `ee8863f3d5a45cee9a24359528309b5b8b8ced06` | huggingface.co/ZhengPeng7/BiRefNet | 0,4 GB | MIT |
| PyTorch und Python-Pakete | pytorch.org, pypi.org | mehrere GB | BSD u. a. |

BiRefNet braucht `trust_remote_code=True`, führt also Code aus dem Modell-Repo aus. Deshalb die feste Revision; die `.py`-Dateien werden vor dem ersten Start gelesen.

## Review Focus

- Galaxie nutzt Mods, die Blockwerte ändern: Bericht nennt aktive Mods und dass nur ohne Mods geeicht wurde (Task 6).
- Server startet nicht oder hängt (Port belegt, Skriptfehler): Abbruch nach Zeitlimit mit letzten Protokollzeilen, kein Restprozess (Task 2).
- Schiff mit unbekanntem Blocktyp oder fehlendem `secondaryColor`: bleibt beim Lesen und Schreiben erhalten (Task 1).
- Bild mit Alphakanal, der überall deckend ist: Hintergrund wird trotzdem entfernt (Task 5).
- Bild ohne erkennbares Objekt oder leeres Mesh: klare deutsche Meldung statt Absturz tief in TripoSG (Task 5).

## Dateien

```
mise.toml, pyproject.toml, uv.lock, .gitignore
src/avogen/shipfile.py            Schiffe lesen und schreiben
src/avogen/calibration/server.py  Testserver einrichten, starten, auslesen
src/avogen/calibration/probes.py  Testpläne erzeugen, Ergebnisse auswerten
src/avogen/calibration/mod/       Lua-Mod "avocal"
src/avogen/shape/cutout.py        Hintergrund entfernen
src/avogen/shape/triposg.py       Bild → Mesh
src/avogen/shape/gallery.py       HTML-Übersicht Bild neben 3D-Mesh
data/block_types.json             Blocktyp-Name → Zahl (Ergebnis)
data/measurements.json            Messwerte (Ergebnis)
docs/results/                     Berichte
tests/
```

---

### Task 1: Projektgerüst und Schiffsformat

**Files:**
- Create: `mise.toml`, `pyproject.toml`, `.gitignore`, `src/avogen/__init__.py`, `src/avogen/shipfile.py`
- Test: `tests/test_shipfile.py`

**Interfaces:**
- Produces:
  - `@dataclass Block(id: int, parent: int, lower: tuple[float,float,float], upper: tuple[float,float,float], type: int, material: int, look: int, up: int, color: str, secondary_color: str | None = None)` mit Property `size`
  - `@dataclass Ship(blocks: list[Block], accumulate_health: bool = True, convex: bool = False)`
  - `read_ship(path: Path) -> Ship`, `ship_to_xml(ship: Ship) -> str`, `write_ship(ship: Ship, path: Path) -> None`
  - `class ShipFormatError(ValueError)`

- [ ] **Step 1: Repository und Gerüst anlegen.** `git init -b main`. `mise.toml` pinnt `python = "3.10"` und `uv` auf die aktuelle Version. Tasks: `setup` (`uv sync`), `test` (`uv run pytest -q`). `.gitignore`: `.work/`, `.venv/`, `__pycache__/`. `pyproject.toml`: Paket `avogen`, Dev-Gruppe mit `pytest`; die KI-Pakete kommen erst in Task 4 als Gruppe `ai`. `mise run setup` läuft durch.
- [ ] **Step 2: Fehlschlagende Tests schreiben**

```python
XML = '<?xml version="1.0" encoding="utf-8"?>\n{open}<plan accumulateHealth="true" convex="false">' \
      '<item parent="-1" index="7"><block lx="-1" ly="-1" lz="-1" ux="1" uy="1" uz="1.50000024" ' \
      'index="999" material="6" look="1" up="3" color="ffbfaea3"/></item></plan>{close}'

@pytest.mark.parametrize("o,c", [("", ""), ("<ship_design>", "</ship_design>")])
def test_reads_both_roots_and_unknown_type(tmp_path, o, c):
    p = tmp_path / "s.xml"; p.write_text(XML.format(open=o, close=c), encoding="utf-8")
    b = read_ship(p).blocks[0]
    assert (b.id, b.parent, b.type, b.material, b.secondary_color) == (7, -1, 999, 6, None)
    assert b.upper[2] == 1.50000024

def test_roundtrip_is_lossless(tmp_path):
    p = tmp_path / "s.xml"; p.write_text(XML.format(open="", close=""), encoding="utf-8")
    ship = read_ship(p); out = tmp_path / "o.xml"; write_ship(ship, out)
    assert read_ship(out) == ship
    assert "<ship_design>" in out.read_text(encoding="utf-8")
    assert "secondaryColor" not in out.read_text(encoding="utf-8")

def test_write_never_overwrites(tmp_path):
    out = tmp_path / "o.xml"; out.write_text("x")
    with pytest.raises(FileExistsError):
        write_ship(Ship([]), out)
    assert out.read_text() == "x"

def test_broken_file_raises(tmp_path):
    p = tmp_path / "s.xml"; p.write_text("<nope/>")
    with pytest.raises(ShipFormatError):
        read_ship(p)

SHIPS = sorted((Path(os.environ.get("APPDATA", "")) / "Avorion/ships").glob("*.xml"))

@pytest.mark.skipif(not SHIPS, reason="keine Avorion-Schiffe auf diesem Rechner")
@pytest.mark.parametrize("path", SHIPS, ids=lambda p: p.stem)
def test_real_ships_roundtrip(path, tmp_path):
    ship = read_ship(path); write_ship(ship, tmp_path / "o.xml")
    assert len(ship.blocks) > 0 and read_ship(tmp_path / "o.xml") == ship
```

- [ ] **Step 3:** `mise run test` → schlägt fehl, Modul `avogen.shipfile` fehlt.
- [ ] **Step 4: `shipfile.py` umsetzen.** `xml.etree.ElementTree`; Zahlen mit `format(x, ".9g")` schreiben; Datei im Modus `"x"` öffnen.
- [ ] **Step 5:** `mise run test` → alles grün; die fünf vorhandenen Schiffe laufen mit, nicht übersprungen.
- [ ] **Step 6: Commit** `feat: Projektgerüst und Schiffsformat` (enthält auch `docs/`).

### Task 2: Testserver starten und Daten herausbekommen

**Files:**
- Create: `src/avogen/calibration/__init__.py`, `src/avogen/calibration/server.py`, `src/avogen/calibration/mod/modinfo.lua`, `src/avogen/calibration/mod/data/scripts/galaxy/init.lua`, `src/avogen/calibration/mod/data/scripts/galaxy/avocal.lua`
- Test: `tests/test_calibration_server.py`

**Interfaces:**
- Produces:
  - `GAME_DIR: Path`, Vorgabe `D:\Steam\steamapps\common\Avorion`, überschreibbar mit Umgebungsvariable `AVORION_DIR`
  - `parse_records(log: str) -> list[dict]` liest Zeilen, die `AVOCAL|<json>` enthalten
  - `run_probe(input_lua: str, timeout_s: float = 60) -> list[dict]`; `input_lua` wird in der Mod-Arbeitskopie als `data/scripts/lib/avocal_input.lua` abgelegt
  - `class CalibrationError(RuntimeError)`

- [ ] **Step 1: Fehlschlagende Tests schreiben**

```python
def test_parse_records_ignores_other_lines():
    log = '2026-12-27| Loading\n2026-12-27| AVOCAL|{"kind":"done","n":2}\nAVOCAL|{"kind":"x"}\n'
    assert parse_records(log) == [{"kind": "done", "n": 2}, {"kind": "x"}]

def test_parse_records_reports_truncated_json():
    with pytest.raises(CalibrationError, match="unvollständig"):
        parse_records('AVOCAL|{"kind":')

def test_timeout_kills_process_and_shows_log(fake_server):
    # fake_server: Python-Skript, das "hello log" druckt und 30 s schläft
    with pytest.raises(CalibrationError, match="hello log"):
        run_command(fake_server, timeout_s=1)
    assert not pid_alive(fake_server.pid_file)

@pytest.mark.game
def test_server_reports_block_type():
    records = run_probe('return {types = {"Hull", "Engine"}, plans = {}}')
    types = {r["name"]: r["value"] for r in records if r["kind"] == "type"}
    assert types["Hull"] == 1 and types["Engine"] == 3
    assert records[-1]["kind"] == "done"
```

  Die Fixture `fake_server` und die Hilfe `pid_alive` gehören in die Testdatei. `run_command(cmd, timeout_s: float) -> str` ist die interne Startfunktion in `server.py` und liefert das Protokoll. Marker `game` in `pyproject.toml` registrieren; `mise run test` schließt ihn aus, neuer Task `test-game` führt nur ihn aus. Die Erwartung Hull = 1 und Engine = 3 stammt aus den Beispielschiffen; meldet das Spiel andere Zahlen, gilt das Spiel und der Test wird angepasst.

- [ ] **Step 2:** `mise run test` → schlägt fehl.
- [ ] **Step 3: Server-Steuerung umsetzen.**
  - Erster Lauf mit `--init-folders-only 1`, danach `modconfig.lua` in `.work/server/calibration/` mit `mods = {{path = "<absolute Mod-Arbeitskopie>"}}` und `forceEnabling = true` schreiben.
  - Start: `bin\AvorionServer.exe --galaxy-name calibration --datapath <repo>\.work\server --port 27100 --multiplayer 0 --public 0 --use-steam-networking 0`, Arbeitsverzeichnis `GAME_DIR`.
  - Ende, sobald `"kind":"done"` erscheint; sonst nach Zeitlimit nur den eigenen Prozess samt Kindern beenden und die letzten 30 Protokollzeilen in die Meldung setzen.
- [ ] **Step 4: Lua-Mod umsetzen.** `modinfo.lua` nach dem Muster vorhandener Mods unter `D:\Steam\steamapps\workshop\content\445220\*`, `id = "avocal"`, `serverSideOnly = true`. `init.lua` ergänzt nur `Galaxy():addScriptOnce("avocal.lua")`. `avocal.lua` liest `include("avocal_input")` und gibt im ersten `update` aus:
  - je Name in `types`: `{"kind":"type","name":…,"value":…}` aus `BlockType[name]`, sonst `BlockType2[name]`
  - je Eintrag in `plans` (`{id = …, xml = …}`): `LoadPlanFromString(xml)`, dann `{"kind":"plan","id":…,"stats":{…},"money":…,"resources":[7 Werte]}`. `stats` enthält alle skalaren Felder von `BlockStatistics`; Vektoren als `[x,y,z]`.
  - Fehler je Eintrag per `pcall` als `{"kind":"error","id":…,"message":…}`, danach weiter
  - zuletzt `{"kind":"done"}` und `Server():stop()`
- [ ] **Step 5:** `mise run test` grün, dann `mise run test-game` grün.
- [ ] **Step 6: Nebenwirkungen prüfen.** Dateiliste mit Größe und Änderungszeit von `GAME_DIR` und `%APPDATA%\Avorion` vor und nach dem Lauf vergleichen. Erwartung: kein Unterschied. Bei einem Unterschied stoppen und dem Nutzer melden.
- [ ] **Step 7: Commit** `feat: Avorion-Testserver für die Eichung`

**Abbruchpunkt:** Funktioniert Step 5 nach drei begründeten Versuchen nicht, Task 3 überspringen und in Task 6 den Fallback aus der Spec empfehlen (Nutzer liest Werte im Baumodus ab).

### Task 3: Blockwerte, Kosten und Slots messen

**Files:**
- Create: `src/avogen/calibration/probes.py`, `data/block_types.json`, `data/measurements.json`
- Modify: `src/avogen/calibration/mod/data/scripts/galaxy/avocal.lua`
- Test: `tests/test_probes.py`

**Interfaces:**
- Consumes: `Ship`, `Block`, `ship_to_xml` (Task 1); `run_probe`, `GAME_DIR` (Task 2)
- Produces:
  - `read_block_type_names(enums_html: Path) -> dict[str, list[str]]` aus `Documentation\Enums.html`, Schlüssel `BlockType` und `BlockType2`
  - `cube_probe(type_id: int, material: int, edge: float) -> Ship`
  - `volume_exponent(edges: list[float], values: list[float]) -> float`: Steigung von log(Wert) über log(Volumen)
  - `measure() -> None` schreibt beide JSON-Dateien; mise-Task `calibrate`
  - `block_types.json`: `{"Hull": 1, …}`; `measurements.json`: `{"game_version", "cubes": […], "ships": […]}`

- [ ] **Step 1: Fehlschlagende Tests schreiben**

```python
def test_volume_exponent():
    assert volume_exponent([1, 2, 4], [5, 40, 320]) == pytest.approx(1.0)
    assert volume_exponent([1, 2, 4], [5, 20, 80]) == pytest.approx(2 / 3)

def test_cube_probe():
    b = cube_probe(3, 2, 4.0).blocks[0]
    assert b.size == (4.0, 4.0, 4.0) and (b.type, b.material, b.parent) == (3, 2, -1)

def test_block_type_names(tmp_path):
    html = tmp_path / "e.html"
    html.write_text("<p>enum BlockShading </p><p>Cargo</p><p>enum BlockType </p><p>Hull</p>"
                    "<p>Engine</p><p>enum BlockType2 </p><p>Other</p>")
    assert read_block_type_names(html) == {"BlockType": ["Hull", "Engine"], "BlockType2": ["Other"]}
```

- [ ] **Step 2:** `mise run test` → schlägt fehl.
- [ ] **Step 3: `probes.py` umsetzen.** Messreihe Würfel: Hull, Armor, Engine, Thruster, CargoBay, Quarters, Generator, EnergyContainer, ShieldGenerator, ComputerCore, Hangar, Framework, Gyro, InertiaDampener, TorpedoLauncher, TorpedoStorage und IntegrityGenerator; je sieben Materialien und Kantenlängen 2, 4, 8. Fehlende Namen als Warnung ausgeben, nicht raten.
- [ ] **Step 4: Schiffsmessung ergänzen.** Einträge in `ships` (`{id, xml}`) erzeugt `avocal.lua` mit `Galaxy():loadSector(x, y)` und `runSectorCode` über `Sector():createShip(faction, id, plan, Matrix())`. Ausgabe `{"kind":"ship","id":…,"sockets":…,"max_velocity":…,"acceleration":…,"yaw":…,"pitch":…,"roll":…}` aus `ReadOnlyShipSystem`, `Engine` und `Thrusters`; nicht lesbare Werte als `null`. Messreihe: `data/plans/tutorialship.xml` aus dem Spielordner, je Material, Skalierungen 1, 2, 4, 8.
- [ ] **Step 5:** `mise run calibrate`. Erwartung: beide JSON-Dateien, unter 60 s. Dauert es länger, die Messreihe in mehrere Läufe teilen.
- [ ] **Step 6: Messwerte prüfen**, Marker `game`:

```python
def test_measurements_are_repeatable():
    ship = {"id": "a", "xml": ship_to_xml(cube_probe(3, 0, 4.0))}
    assert measure_plans([ship]) == measure_plans([ship])
```

  `measure_plans(plans: list[dict]) -> list[dict]` in `probes.py`. Außerdem ausgeben: Volumen-Exponent je Blocktyp und Wert sowie höchste Slotzahl je Material. Abgleich mit der Spec: 4, 5, 6, 8, 10, 12, 15. Abweichungen notieren, nicht wegrechnen.
- [ ] **Step 7: Commit** `feat: Blocktypen, Blockwerte und Slots aus dem Spiel messen`

### Task 4: KI-Umgebung unter Windows

**Files:**
- Modify: `pyproject.toml`, `mise.toml`, `uv.lock`
- Create: `src/avogen/shape/__init__.py`, `src/avogen/shape/setup.py`
- Test: `tests/test_ai_env.py`

**Interfaces:**
- Produces: `MODELS_DIR = .work/models`, `TRIPOSG_DIR = .work/vendor/TripoSG`; mise-Tasks `setup-ai` (Pakete, Code, Modelle), `test-ai` (Marker `ai`)

- [ ] **Step 1: Zustimmung einholen** für die Tabelle „Downloads". Ohne Ja hier stoppen.
- [ ] **Step 2: Gruppe `ai` anlegen:** `torch==2.6.0`, `torchvision==0.21.0` vom Index `https://download.pytorch.org/whl/cu124`; `diffusers==0.33.1`, `transformers==4.51.3`, `huggingface_hub==0.30.2`, `peft==0.15.2`, `numpy>=1.26,<2`, `einops`, `opencv-python`, `trimesh`, `omegaconf`, `scikit-image`, `jaxtyping`, `typeguard`, `pymeshlab`, `timm`, `kornia`. TripoSG nennt `numpy==1.22.3`; wir weichen ab, weil neuere Pakete mehr verlangen. `diso` bleibt draußen.
- [ ] **Step 3: `setup.py` umsetzen:** TripoSG auf den festen Commit klonen, beide Modelle mit `snapshot_download(revision=…)` nach `MODELS_DIR` laden. Bereits Vollständiges wird übersprungen.
- [ ] **Step 4: Test schreiben und `mise run test-ai` grün bekommen**

```python
@pytest.mark.ai
def test_gpu_and_triposg_import():
    import torch
    assert torch.cuda.is_available()
    assert float(torch.ones(2, device="cuda").sum()) == 2.0
    sys.path.insert(0, str(TRIPOSG_DIR))
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline
    assert "diso" not in sys.modules
```

- [ ] **Step 5: BiRefNet-Code lesen.** Alle `.py` im Modellordner auf Netzwerk-, Datei- und Prozesszugriffe prüfen. Bei Auffälligkeiten stoppen und melden.
- [ ] **Step 6: Commit** `build: KI-Umgebung für Bild zu 3D`

### Task 5: Bild zu 3D-Mesh mit Übersicht

**Files:**
- Create: `src/avogen/shape/cutout.py`, `src/avogen/shape/triposg.py`, `src/avogen/shape/gallery.py`
- Modify: `mise.toml`
- Test: `tests/test_shape.py`

**Interfaces:**
- Consumes: `MODELS_DIR`, `TRIPOSG_DIR` (Task 4)
- Produces:
  - `has_usable_alpha(img: PIL.Image.Image) -> bool`: mindestens 1 % der Pixel mit Alpha 0 und 1 % mit Alpha 255
  - `cutout(img: PIL.Image.Image) -> PIL.Image.Image`: RGBA; nutzt vorhandenes Alpha, sonst BiRefNet
  - `check_cutout(img: PIL.Image.Image) -> None`
  - `image_to_mesh(image: Path, out_glb: Path, seed: int = 42) -> MeshReport(seconds: float, peak_vram_gb: float, faces: int, watertight: bool)`
  - `write_gallery(items: list[tuple[Path, Path, MeshReport]], out_dir: Path) -> Path`
  - `class ShapeError(RuntimeError)`
  - mise-Task `shapes`: alle Bilder aus `.work/images` → `.work/shapes/index.html`

- [ ] **Step 1: Fehlschlagende Tests schreiben**

```python
def rgba(alpha_box):
    a = np.zeros((100, 100), np.uint8); x0, y0, x1, y1 = alpha_box; a[y0:y1, x0:x1] = 255
    return Image.merge("RGBA", [Image.new("L", (100, 100), 90)] * 3 + [Image.fromarray(a)])

def test_opaque_alpha_is_not_usable():
    assert not has_usable_alpha(rgba((0, 0, 100, 100)))
    assert has_usable_alpha(rgba((20, 20, 80, 80)))

def test_empty_cutout_is_rejected():
    with pytest.raises(ShapeError, match="kein Schiff erkannt"):
        check_cutout(rgba((0, 0, 0, 0)))

def test_gallery_contains_all_items(tmp_path):
    img, glb = tmp_path / "a b.png", tmp_path / "a b.glb"
    rgba((20, 20, 80, 80)).save(img); trimesh.creation.box().export(glb)
    page = write_gallery([(img, glb, MeshReport(12.3, 7.9, 12, True))], tmp_path / "g")
    html = page.read_text(encoding="utf-8")
    assert "a b" in html and "12,3 s" in html and "7,9 GB" in html

@pytest.mark.ai
def test_example_image_gives_mesh(tmp_path):
    src = TRIPOSG_DIR / "assets/example_data/hjswed.png"
    r = image_to_mesh(src, tmp_path / "o.glb")
    assert r.faces > 1000 and r.peak_vram_gb < 15
    assert trimesh.load(tmp_path / "o.glb", force="mesh").extents.min() > 0
```

- [ ] **Step 2:** `mise run test` → schlägt fehl. `numpy`, `pillow` und `trimesh` in die Dev-Gruppe aufnehmen, damit die schnellen Tests ohne PyTorch laufen; PyTorch nur innerhalb der Funktionen importieren.
- [ ] **Step 3: Umsetzen.** Freigestelltes RGBA als PNG speichern und mit `prepare_image(..., rmbg_net=None)` aus `scripts/image_process.py` weitergeben. Ablauf wie `scripts/inference_triposg.py`: `float16`, 50 Schritte, `guidance_scale=7.0`, `use_flash_decoder` nicht setzen. BiRefNet vor TripoSG aus dem Grafikspeicher entfernen. Leeres Mesh → `ShapeError("Aus dem Bild ließ sich keine Form erzeugen")`.
- [ ] **Step 4: Übersicht umsetzen.** Je Bild links das Original, rechts das drehbare Mesh, darunter Zeit und Speicher. three.js liegt lokal neben der Seite, kein CDN. Die Seite läuft über einen Server, der nur an `127.0.0.1` lauscht.
- [ ] **Step 5:** `mise run test` und `mise run test-ai` grün; Übersicht im Browser geöffnet, Mesh ist sichtbar und drehbar.
- [ ] **Step 6: Commit** `feat: 3D-Formen aus Einzelbildern`

### Task 6: Berichte und Entscheidung

**Files:**
- Create: `docs/results/2026-12-machbarkeit.md`, `src/avogen/calibration/mods.py`
- Test: `tests/test_mods.py`

**Interfaces:**
- Produces: `active_mods(modconfig: Path) -> list[str]` (Workshop-IDs)

- [ ] **Step 1: Test schreiben, dann umsetzen**

```python
def test_active_mods(tmp_path):
    f = tmp_path / "modconfig.lua"
    f.write_text('mods = \n{\n {workshopid = "1691539727", path = "D:\\\\x"},\n {workshopid = "2005602096", path = "y"}\n}')
    assert active_mods(f) == ["1691539727", "2005602096"]
```

- [ ] **Step 2: Bilder vom Nutzer erbitten:** 3–5 typische schräge Einzelbilder nach `.work/images`. `mise run shapes` ausführen und die Übersicht zeigen.
- [ ] **Step 3: Bericht schreiben,** höchstens zwei Seiten: Formen (Zeit, Speicher, Urteil des Nutzers je Bild), Eichung (was ist messbar, Exponenten, Slot-Tabelle, Lücken), Hinweis auf aktive Mods des Nutzers und dass ohne Mods gemessen wurde.
- [ ] **Step 4: Commit** `docs: Ergebnis der Machbarkeit`
- [ ] **Step 5: Entscheidung des Nutzers einholen.** Formen brauchbar → Pläne 2 und 3 schreiben. Nicht brauchbar → anderes Modell vorschlagen und neu entscheiden. Eichung gescheitert → Fallback aus der Spec.
