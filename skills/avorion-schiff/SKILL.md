---
name: avorion-schiff
description: Baut ein Avorion-Schiff im Gespräch - Fragen stellen, Form aus Grundformen modellieren, Innenausbau und Türme, Test auf dem Spielserver, Bilder zeigen, XML ins Spiel übernehmen. Verwenden, wenn jemand ein Schiff für das Spiel Avorion aus Bildern oder einer Beschreibung möchte oder ein so gebautes Schiff ändern will.
license: MIT
compatibility: Braucht uv (oder Python ab 3.10 mit pip) und eine KI, die Bilder ansehen und Befehle ausführen kann. Für den Test im Spiel muss Avorion installiert sein.
metadata:
  version: "1.1.0"
---

# Avorion-Schiff bauen

Du modellierst die Hülle als Python-Skript aus Grundformen, der mitgelieferte Code macht daraus ein
spielbares Schiff. Antworte kurz und in der Sprache des Nutzers.

**Befehle:** `<SKILL>` ist der Ordner dieser Datei (absoluter Pfad).

```
uv run --project "<SKILL>" avorion-schiff <Befehl> ...
```

Fehlt `uv`: `mise exec uv -- uv run ...`, oder in einer eigenen venv `pip install -e "<SKILL>"` und
dann `avorion-schiff ...`. `avorion-schiff umgebung` sagt, ob das Spiel gefunden wird (sonst
Umgebungsvariable `AVORION_DIR`). Den Quelltext musst du nicht lesen; alles Nötige steht hier und in
[einstellungen.md](references/einstellungen.md).

## 1. Fragen

Nur fragen, was Bild oder Text nicht schon sagt, alles in einer Runde, je mit Vorschlag:

- Klasse: Fighter, Frachter, Kampfschiff, Miner
- Länge (Fighter 20–30 m, große Schiffe 60–120 m) und Material (Vorgabe Titan)
- Wünsche: Höchstkosten, Systemplätze, Tempo, Wendigkeit, Torpedos, Jägerplätze, Bewaffnung

Ohne Bild Form und Farben in zwei, drei Sätzen vorschlagen. Hat dein Werkzeug eine Fragefunktion,
nimm sie. Kannst du niemanden fragen, nimm die Vorschläge und nenne sie am Ende.

## 2. Modellieren

`avorion-schiff neu schiffe/<name>` legt `schiffe/<name>/schiff.py` an; Vorlagenbilder daneben
kopieren. Bei Vorlagen zuerst Maße ablesen: 10 Bildpunkte = 1 Einheit ist bequem, der Maßstab ist frei.
Achsen: **Bug +z, oben +y, links (Backbord) +x**, Mitte x = 0.

```python
from avogen.model.parts import Model, circle

m = Model("c0c4c8", raster=.05)                # Grundfarbe; Raster in Modellmaßen, etwa Länge/450
m.tube("z", [(-10, 0, 0, 1), (-4, 0, 0, 2), (5, 0, 0, 2)])  # rund: (z, Mitte x, y, Radius[, Radius y])
m.ball((0, 0, 5), 2, "3080ff", "glass", keep="+z")   # Kugel oder (rx, ry, rz); keep: nur die Hälfte
m.prism("y", circle(0, -4, 6, sides=24), 1.8, 2.4)   # Umriss entlang einer Achse, von, bis
m.prism("y", [(1.8, -6), (1.8, 0), (7, -5), (7, -7)], -.3, .3, mirror=True)   # Flügel (x, z)
m.box((-.5, .5), (-.5, .5), (-10.4, -10), "20a0ff", "glow")   # Leuchten am Heck -> Triebwerk
m.paint((-9, 9), (-9, 9), (-3, -2.6), "aa2020")      # Farbe (kind=: auch Art) in einem Bereich
m.cut((-.5, .5), (1.5, 3), (0, 1))             # ausschneiden; cut_prism wie prism
m.box((-.8, .8), (1.9, 2.6), (-4.8, -3.2))     # flacher Sockel für den Turm
m.turret(0, 2.6, -4, 1)                        # Mitte der Oberseite, Größe; side="-y" nach unten

schiff = {"length": 30, "ship_class": "fighter", "material": "Titan"}
vorlagen = {"vorn": "vorn.png", "oben": "oben.png"}   # Ansicht -> Bild
```

- Umriss-Ecken in der Reihenfolge der übrigen Achsen: entlang y (x, z), entlang x (y, z), entlang
  z (x, y). Eingebuchtet ist erlaubt. `mirror=True` baut die andere Seite mit.
- Nach den Maßen kommen bei allen Formen `color`, `kind` (`hull`, `glow`, `glass`), dazu `mirror=True`;
  bei `tube` auch `sides=`, `step=`. Höchstens 8 Farben.
- Ansichten: vorn, hinten, links, rechts, oben, unten; schräg: vorn links, hinten links, unten links.
  Schrägbilder nur dort eintragen, wo der Blick passt, sonst weglassen.
- `length` ist nur die Länge von Bug bis Heck.

**Damit es gut wird:**

- Was zuerst kommt, bleibt; spätere Teile füllen nur freien Platz. Hauptkörper zuerst.
- Teile an **flachen Seiten** ansetzen, statt runde ineinanderzustecken; das spart Hunderte Blöcke.
  Eine Röhre (12 Ecken) ist an jeder Seite auf ±0,268 r flach, eine Kugel auf einem Quadrat von
  ±0,268 r. Kuppeln auf Kuppeln: Radius höchstens 0,266 × der darunter. Wo ein Pylon ansetzt, den
  Radius der Röhre gleich lassen.
- **Schräge Kanten nicht aneinander oder durcheinander legen** (Rahmen aus schrägen Leisten, schräge
  Teile quer durch Rundungen): Das zerfällt in Tausende Splitter und dauert. Stattdessen einen
  gemeinsamen Umriss je Schicht, Schichten übereinander auf eine volle Platte, oder etwas Abstand.
- `paint` zerschneidet Blöcke, also sparsam einsetzen.
- Verjüngte Röhren haben feine Stufen; größeres `step=` heißt weniger Blöcke.
- Hülle bis etwa 2000 Blöcke, höchstens 2600.
- Türme auf einen flachen Kasten setzen, etwas größer als der Turm. Größe in Modellmaßen, fertig etwa
  1 bis 3 m. Kleine Türme für Point Defense und Laser kommen beim Bauen von selbst dazu.
- Innen dicke, volle Körper: Triebwerke, Gyroskope und Quartiere brauchen Platz. Am Heck eine freie,
  flache Fläche für die Triebwerke lassen. Leuchten zählen nur nahe am hintersten Punkt des Schiffs
  als Triebwerk; ragen Flügel weiter nach hinten, braucht der Rumpf eine große flache Heckplatte.
- Kleinteile machen den Unterschied: Fugen, abgesetzte Ringe, Einlässe, Streifen, Lichter.

`avorion-schiff ansehen schiffe/<name>/schiff.py` macht in Sekunden `huelle.png` mit den Vorlagen
daneben. Bild öffnen, Umriss, Verhältnisse und Farben vergleichen, nachbessern, meist zwei bis drei
Runden; mehrere Änderungen je Runde sammeln. Ausschnitt: `--ansichten "vorn links" --mitte x y z
--breite 20`, in Metern des fertigen, auf 0 zentrierten Schiffs. „Ein Teil hängt lose“ nennt die Stelle in Modellmaßen: Es berührt nichts.

## 3. Bauen

`avorion-schiff bauen schiffe/<name>/schiff.py` dauert etwa eine Minute und schreibt
`schiff.xml`, `schiff.png` und die Werte. Dauert es Minuten, ist das Raster zu fein. Prüfen:

- Drehzeit: Fighter etwa 7 s, sonst etwa 12 s, sehr große Schiffe länger. Wendigkeit geht vor
  Panzerung und Tempo. Zu träge: `"amounts": {"Gyro": "more", "Thruster": "more"}`, `"armor": "low"`, Außenteile
  dünner modellieren.
- Zu teuer: `max_credits` macht das Schiff kleiner. Soll die Länge bleiben, die Hülle schlanker oder
  flacher modellieren; nicht viele Varianten der Einstellungen durchprobieren.
- Energie unter 100 %, Crew passt in die Quartiere, Ziele erreicht, Hinweise lesen.

## 4. Testen

`avorion-schiff testen schiffe/<name>/schiff.xml` lädt das Schiff auf einem eigenen Server des Spiels
und vergleicht mit der Rechnung. Die Drehraten dort gelten für KI-Schiffe und sind höher; dem Nutzer
die aus `bauen` nennen. Ein laufendes Avorion oder einen Server des Nutzers nie beenden. Es ist kein
Probeflug: ehrlich sagen, dass niemand es im Spiel gesehen hat. Ohne Spiel den Schritt auslassen
und das sagen.

## 5. Zeigen und übernehmen

`avorion-schiff zeigen schiffe/<name>/schiff.xml` schreibt `ansicht.html` daneben, eine 3D-Ansicht mit
den Texturen aus dem installierten Spiel, und öffnet sie im Browser. Immer am Ende ausführen, auch nach
Änderungen. Hat dein Werkzeug ein eigenes Browserfenster, dort öffnen und den Befehl mit `--nur-datei`
aufrufen. Zusätzlich `schiff.png` im Gespräch zeigen; ohne Bildschirm nur das. Die Texturen gehören den
Machern des Spiels: `ansicht.html` nie committen, hochladen oder veröffentlichen.

Dazu die wichtigsten Werte und was von den Wünschen fehlt. Änderungen im Skript
machen und ab Schritt 2 wiederholen. Ist der Nutzer zufrieden:

`avorion-schiff uebernehmen schiffe/<name>/schiff.xml "<Name>"` legt es in den Schiffsordner des Spiels;
Vorhandenes wird nie überschrieben (sonst „Name (2)“).
