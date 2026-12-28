# Innenleben Implementation Plan (Plan 4)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Aus der fertigen Hülle wird ein flugfähiges Schiff: außen einstellbare Panzerung, innen Funktionsblöcke nach Klasse und Auswahl, mit am Spiel geprüften Werten.

**Architecture:** Neues Paket `src/avogen/interior/`: `values.py` (Werte und Kosten aus Messdaten), `options.py` (Klassen, Komponenten), `layout.py` (Innenraum finden, Blöcke packen, Hülle und Panzerung neu zerlegen). Es arbeitet auf dem fertigen `Ship` der Hülle, ohne KI. `jobs.py` ruft es nach dem Hüllenbau auf, die Oberfläche bekommt einen Abschnitt „Innenleben“.

**Tech Stack:** Python 3.10, NumPy/SciPy, FastAPI, TypeScript, three.js, vorhandener Eichserver.

**Spec:** `docs/superpowers/specs/2026-12-27-avorion-schiffsgenerator-design.md`. Dazu Nutzerwunsch vom 28.12.2026: außen Panzerung, „viel oder wenig“ einstellbar; innen viele Komponenten, Besonderes wie die Akademie einzeln wählbar.

## Global Constraints

- Spielordner und `%APPDATA%\Avorion` nur lesen; Export nur durch den Nutzer, nie überschreiben. Der Eichserver nutzt die eigene Test-Galaxie.
- Höchstens 2000 Blöcke insgesamt, `check_ship` leer, deterministisch, Außenform und Farben der Hülle unverändert.
- Neubau nach einer geänderten Einstellung höchstens 15 s; das Innenleben selbst höchstens 5 s.
- Schwere Numpy-Arbeit im Server nur unter `_build_lock` oder im Prozess-Pool.
- Texte der Oberfläche deutsch, Codekommentare englisch und sparsam. Keine neuen Abhängigkeiten.
- Angezeigte Werte weichen höchstens 5 % vom Spiel ab, Slots exakt; sonst als Schätzung kennzeichnen.
- `innen = aus` ergibt genau das bisherige Schiff.

## Review Focus

- Sehr kleines oder dünnes Schiff ohne Innenraum: baut trotzdem, nennt das Fehlende.
- Viele Komponenten gewählt, zu wenig Platz: Pflichtteile zuerst, Rest gemeldet, kein Abbruch.
- Material, in dem eine Komponente nicht baubar ist: nächstes mögliches Material, gemeldet.
- Heck ohne ebene Fläche: Triebwerk findet dennoch einen Platz mit freier Sicht nach −z, sonst Hinweis.
- Einseitiges Cockpit und Farbfelder bleiben erhalten; der Schwerpunkt bleibt nahe der Mitte.

## Entscheidungen (änderbar)

| Einstellung | Werte | Vorgabe |
|---|---|---|
| Innenleben | aus / an | an |
| Klasse | Fighter, Frachter, Kampfschiff, Miner | Kampfschiff |
| Material | Eisen … Avorion | Titan |
| Panzerung | keine / wenig / mittel / viel | nach Klasse |
| Komponenten, immer | Triebwerk, Steuerdüsen, Trägheitsdämpfer, Gyroskop, Generator, Energiespeicher, Quartiere | Menge nach Klasse, je weniger/normal/mehr |
| Komponenten, wählbar | Frachtraum, Schild, Integritätsfeld, Computerkern, Hyperraumkern, Torpedos (Lager + Schacht), Hangar | nach Klasse vorbelegt |
| Extras, einzeln | Akademie, Klonkapseln, Transporter, Montageblock, Turmbasen | aus |

Panzerung: „wenig“ = dünne Außenschicht, „mittel“ und „viel“ = dickere Schicht; Panzerblöcke statt Hülle in allen Formen (Typen 8, 104–107, 110, 111, 113). Leuchtblöcke und Farbfelder bleiben, wie sie sind. Panzerung liefert keine Rechenleistung und ist schwer; die Anzeige nennt die Folge für Slots und Wendigkeit.

---

### Task 1: Fehlende Werte im Spiel messen

**Files:** Modify `src/avogen/calibration/probes.py`, Eich-Mod; Create `data/components.json`; Test `tests/test_probes.py`

**Interfaces – Produces:** `data/components.json`: je Komponente `type`, `materials` (baubare), `stat`, `k`, `t`, `density`, `durability`, `money`, `resources`, `crew` (nötige Leute je Beruf und Volumen), `quarters` (Plätze), `orientation` (Bedeutung von look/up), `exposed` (welche Fläche frei sein muss).

- [ ] Tests für Auswertung und Dateiformat (rot), mit aufgezeichneten Beispieldaten.
- [ ] Messen: Quartierplätze; `buildIdealCrew`/`buildMinimumCrew` je Blocktyp; Akademie, Klonkapsel, Transporter, Montage, Hyperraumkern, Turmbasis, Richtungsdüse; baubare Materialien je Typ; Aufteilung Düsenschub je Achse und Gyro-Achse; Kostenformel; ob Triebwerk, Torpedoschacht und Hangar verdeckt Leistung verlieren.
- [ ] Vorhersage gegen drei zusammengesetzte Prüfschiffe: höchstens 5 % Abweichung.
- [ ] Tests grün, Commit.

### Task 2: Wertemodell

**Files:** Create `src/avogen/interior/__init__.py`, `values.py`; Test `tests/test_interior_values.py`

**Interfaces – Produces:** `ship_values(ship: Ship) -> Values` mit `mass, thrust, max_velocity, acceleration, yaw, pitch, roll, energy_yield, energy_use, stored_energy, shield, cargo, hangar, torpedoes, processing_power, sockets, crew_needed, crew_places, money, resources, estimated: tuple[str, ...]`.

- [ ] Tests: gemessene Quader, Zwei-Block-Schiff und Tutorialschiff in vier Größen aus `measurements.json` auf 5 %, Slots exakt (rot).
- [ ] Umsetzen; Tempo- und Drehformel an den Messschiffen anpassen. Was über 5 % bleibt, steht in `estimated`.
- [ ] Tests grün, Commit.

### Task 3: Innenraum und Panzerung

**Files:** Create `src/avogen/interior/layout.py`, `options.py`; Test `tests/test_interior_layout.py`

**Interfaces – Consumes:** `Ship` aus `hull.build_ship`, `Values`. **Produces:** `InteriorOptions(enabled, ship_class, material, armor, amounts: dict[str, Literal["less","normal","more"]], extras: frozenset[str])`, `CLASSES`, `build_interior(ship, options) -> InteriorResult(ship, values, placed: dict[str, float], notes: list[str])`.

- [ ] Tests (rot): Außenform voxelgleich; Farben außen gleich; keine Überlappung; zusammenhängend; jede gewählte Komponente vorhanden oder gemeldet; Triebwerk mit freier Sicht nach −z; Schwerpunkt höchstens 5 % der Länge neben der Mitte in x; symmetrischer Rumpf mit symmetrischem Innenleben; vier Panzerstufen ergeben steigenden Panzeranteil; Grenzfälle aus Review Focus.
- [ ] Verfahren: feste Zellen des Schiffs rastern; Außenschicht je Panzerstufe; im Innenraum große Quader packen, Pflichtteile zuerst (Triebwerk hinten, Generator und Speicher mittig, Düsen weit außen, Lager als wenige große Blöcke); übrige Zellen als Hülle in möglichst großen Quadern.
- [ ] Mengen: nach dem Packen so lange nachstellen, bis Energie, Quartiere und Bremsen für das Schiff reichen (Reserve der Spec: 30 % Kampfschiff/Fighter, 20 % Miner, 10 % Frachter).
- [ ] Echte Formen (Falke mit fünf Bildern, Inspiration-3/-4) je Klasse: gültig, unter 2000 Blöcke, höchstens 5 s. Commit.

### Task 4: App und Oberfläche

**Files:** Modify `src/avogen/app/jobs.py`, `server.py`, `web/src/{main,generate,api}.ts`, `web/index.html`; Test `tests/test_jobs.py`, `web/src/generate.test.ts`

**Interfaces:** `BuildOptions.interior` (Felder wie `InteriorOptions`), Antwort mit `values`, `placed`, `notes`; `mise run ship -- --klasse … --material … --panzerung …`.

- [ ] Tests (rot): Vorgabe, Cache-Schlüssel, falsche Werte 422 auf Deutsch, `aus` = altes Schiff.
- [ ] Abschnitt „Innenleben“: Klasse, Material, Panzerung, Komponentenliste mit Haken und Menge, Extras mit einem Satz Erklärung (z. B. „Akademie: bildet Crew zu Spezialisten aus, ab Trinium“). Klasse füllt vor, Änderungen bleiben.
- [ ] Wertetafel (Tempo, Drehen, Slots, Energie, Crew, Schild, Fracht, Kosten) mit „geschätzt“ und Hinweisen. Ansicht „Innenleben“ zeigt die Blöcke.
- [ ] 484 px und breit geprüft, Tastatur bedienbar. Commit.

### Task 5: Prüfung im Spiel (Eichserver)

**Files:** Create `tests/test_interior_game.py` (Marker `game`), `docs/results/2026-12-innenleben.md`

- [ ] Je Klasse ein erzeugtes Schiff auf dem Eichserver laden: lädt, fliegt, Werte gegen `ship_values` (5 %, Slots exakt), Crew reicht, Energie im Plus.
- [ ] Abweichungen beheben oder als Schätzung kennzeichnen. Ergebnis aufschreiben, Commit.

### Task 6: Zielvorgaben

**Files:** Modify `src/avogen/interior/{options,layout}.py`, App, Oberfläche; Test `tests/test_interior_targets.py`

- [ ] Vorgaben Kosten (Obergrenze), Slots, Tempo, Wendigkeit, Torpedos, Fighter-Slots (je Mindestwert oder „egal“); gleichmäßig skalieren und Mengen anpassen; Reihenfolge bei Konflikten nach Spec; verfehlte Vorgaben mit Grund.
- [ ] Je Klasse ein erfüllbarer und ein unerfüllbarer Fall. Commit.
