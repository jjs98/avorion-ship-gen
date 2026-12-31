---
name: avorion-schiff
description: Baut ein Avorion-Schiff im Gespräch - Fragen stellen, Form selbst aus Grundformen modellieren, Innenausbau und Türme, Test auf dem Spielserver, Bilder zeigen, XML übernehmen. Verwenden, wenn der Nutzer ein neues Avorion-Schiff aus Bildern oder einer Beschreibung möchte oder ein so gebautes Schiff ändern will.
---

# Avorion-Schiff bauen

Du modellierst die Hülle selbst als Python-Skript aus Grundformen. Der Code des Projekts macht
daraus ein spielbares Schiff. Antworten kurz und auf Deutsch.

## 1. Fragen

Nur fragen, was Bild oder Text nicht schon sagt; alles zusammen in einer Runde (AskUserQuestion,
höchstens 4 Fragen, sinnvollen Vorschlag zuerst):

- Klasse: Fighter, Frachter, Kampfschiff, Miner
- Länge in m (Fighter etwa 20–30, große Schiffe 60–120)
- Material (Eisen, Titan, Naonit, Trinium, Xanion, Ogonit, Avorion)
- Grenzen und Wünsche: Kosten, Systemplätze, Tempo, Wendigkeit, Torpedos, Jägerplätze, Bewaffnung

Ohne Bild: Form und Farben in zwei, drei Sätzen vorschlagen und mitfragen. Bilder ansehen und nach
`.work/modelle/<name>/` kopieren (git-ignoriert; Bilder und Schiffe nie committen).

## 2. Modellieren

`.work/modelle/<name>/schiff.py` schreiben. Einheit frei, am einfachsten nach der Vorlage: 10
Bildpunkte = 1. Achsen: **Bug +z, oben +y, links (Backbord) +x**, Mitte x = 0.

```python
from avogen.model.parts import Model, circle

m = Model("c0c4c8", raster=.05)                # Grundfarbe; Raster = Länge/400 bis Länge/500
m.tube("z", [(-10, 0, 0, 1), (5, 0, 0, 2)])    # rund: (Stelle, Mitte x, Mitte y, Radius[, Radius y])
m.ball((0, 0, 5), 2, "3080ff", "glass", keep="+z")   # Kugel/Ellipsoid, keep: nur eine Hälfte
m.prism("y", circle(0, -4, 6, sides=24), 1.8, 2.4)   # Umriss entlang einer Achse
m.prism("y", [(1.5, -6), (1.5, 0), (7, -5), (7, -7)], -.3, .3, mirror=True)   # Flügel (x, z)
m.box((-.5, .5), (-.5, .5), (-10.4, -10), "20a0ff", "glow")   # Leuchten am Heck = Triebwerk
m.paint((-9, 9), (-9, 9), (-3, -2.6), "aa2020")      # Farbe (oder Art) in einem Bereich ändern
m.turret(0, 2.4, 0, 1)                         # Turmsockel, Mitte der Oberseite; side="-y" unten

schiff = {"length": 30, "ship_class": "fighter", "material": 1,
          "targets": {"min_slots": 5, "max_credits": 400000}}
vorlagen = {"vorn": "vorn.png", "oben": "oben.png"}   # Ansicht -> Bild, für den Vergleich
```

- Umrisse: Ecken in der Reihenfolge der übrigen Achsen: entlang y (x, z), entlang x (y, z),
  entlang z (x, y). Auch eingebuchtete Umrisse gehen.
- Arten (`kind`): `hull`, `glow`, `glass`. Außerdem `cut` und `cut_prism` zum Ausschneiden.
- `schiff`: Länge, dazu die Felder von `InteriorSettings` (Klasse, Material ab 0 = Eisen,
  Panzerung, `amounts`, `select`, `extras`, `turret`, `mounts`, `giant` für Riesenschiffe mit
  kleinen Türmen) und `targets` mit denen von `TargetSettings`, siehe `src/avogen/app/interior.py`.

**Damit es gut wird:**

- Was zuerst kommt, bleibt; spätere Teile füllen nur den freien Platz. Hauptkörper zuerst.
- Blöcke sparen: Teile an **flachen Seiten** ansetzen, statt runde ineinanderzustecken. Eine Röhre
  mit 12 Ecken ist an jeder Seite auf ±0,268 r flach, eine Kugel oben auf einem Quadrat von
  ±0,268 r. Kuppeln deshalb auf die flache Mitte der nächstgrößeren setzen (r · 0,266). Wo ein
  Pylon ansetzt, den Radius der Röhre gleich lassen.
- Verjüngte Röhren haben feine Stufen; `step` größer = weniger Blöcke.
- Hülle bis etwa 2000 Blöcke, höchstens 2600. Höchstens so viele Farben wie `MAX_COLORS`.
- Türme auf einen flachen Kasten setzen, etwas größer als der Sockel, sonst entstehen Rillen.
- Volle Körper bauen: Triebwerke, Gyroskope und Quartiere brauchen dicke Kästen innen. Am Heck
  eine freie, flache Fläche für die Triebwerke lassen.
- Kleinteile bringen viel: Fugen, abgesetzte Ringe, Lufteinlässe, Streifen, Lichter.

Ansehen (wenige Sekunden) und das Bild mit Read öffnen:

```powershell
mise exec -- uv run python -m avogen.model ansehen .work/modelle/<name>/schiff.py
```

Mit der Vorlage vergleichen (Umriss, Verhältnisse, Farben) und nachbessern, meist zwei bis vier
Runden. Ausschnitt: `--ansichten "vorn links" --mitte x y z --breite 20`. „Ein Teil hängt lose“
nennt die Stelle im Maß des Modells: Das Teil berührt nichts oder der Turm sitzt zu hoch.

## 3. Bauen

```powershell
mise exec -- uv run python -m avogen.model bauen .work/modelle/<name>/schiff.py
```

Dauert etwa eine halbe Minute, im Hintergrund starten. Dauert es Minuten, ist das Raster zu fein.
Ergebnis: `schiff.xml`, `schiff.png` und die Werte. Prüfen:

- Wendig geht vor Panzerung und Tempo: Fighter etwa 7 s je Drehung, sonst etwa 12 s. Große Schiffe
  dürfen träger sein; sonst mehr `Gyro` (`amounts`) oder weniger Panzerung.
- Energie unter 100 %, genug Quartiere für die Crew, Ziele erreicht, Hinweise lesen.

## 4. Im Spiel testen

```powershell
mise exec -- uv run python -m avogen.model testen .work/modelle/<name>/schiff.xml
```

Lädt das Schiff auf einem eigenen Server und vergleicht Systemplätze, Preis und Drehraten mit der
Rechnung. Ein laufendes Avorion oder einen laufenden Server des Nutzers nie beenden.
Die Drehraten dort gelten für KI-Schiffe und sind höher als beim Spieler; dem Nutzer die aus `bauen`
nennen. Das ist kein Probeflug: ehrlich sagen, dass niemand es im Spiel angesehen hat.

## 5. Zeigen und übernehmen

`schiff.png` mit SendUserFile zeigen, dazu die wichtigsten Werte und was von den Wünschen fehlt.
Änderungswünsche im Skript umsetzen und ab Schritt 2 wiederholen. Passt es:

```powershell
mise exec -- uv run python -m avogen.model uebernehmen .work/modelle/<name>/schiff.xml "<Name>"
```

Das legt es in Avorions Ordner `ships\generated` und überschreibt nie (sonst „Name (2)“).

Für unregelmäßige Formen (organisch, viele Rundungen in alle Richtungen) ist der Weg über Bilder
und KI-Form besser: `mise run app`.
