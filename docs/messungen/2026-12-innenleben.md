# Erzeugte Schiffe im Spiel geprüft (28.12.2026)

Zwölf Schiffe: aus den Hüllen „Neu6 Falke“ (6) und „Neu7 Falke“ (7) je Fighter, Frachter, Kampfschiff und Miner in Titan, ein Kampfschiff in Trinium mit allem, ein Frachter in Avorion. Geladen und kurz geflogen auf dem Eichserver.

## Ergebnis

- **Laden:** Jedes Schiff hat alle Blöcke, mit gleichem Typ, Material, Farbe, Maßen und Ausrichtung. Bei Quadern ohne Richtung (Hülle, Triebwerk usw.) setzt das Spiel die Standardausrichtung; bei Schrägen, Gyroskop, Hangar und Torpedoschacht bleibt sie erhalten (alle 24 Lagen geprüft für Schräge und Gyroskop).
- **Schräge Paare mit überlappenden Hüllquadern** (94 bzw. 29): bleiben erhalten. Eine Gültigkeitsprüfung bietet die Server-API nicht; selbst zwei Blöcke am selben Platz werden klaglos geladen. Ob der Baumodus die Paare annimmt, ist damit offen.
- **Zusammenhang:** Die Zusammenhangsprüfung des Spiels (`reassignParents`) findet in keinem Schiff lose Teile (ein Kontrollplan mit Lücke wird gemeldet). Nach dem Flug gleiche Blockzahl, keine Trümmer. Die Schiffe waren dabei unverwundbar und stießen nirgends an.
- **Flug:** Das Höchsttempo wird mit idealer Crew erreicht. Drehraten sind die Werte der Schiffsübersicht (ein Drehmanöver führt der Server nicht physikalisch aus).
- **Werte:** Slots, Techniker, Mechaniker und Crewplätze exakt. Alles außer dem Material innerhalb 4 % (Material: siehe unten, inzwischen behoben). Energie überall im Plus.

| Schiff | Blöcke (gesendet = geladen) | Größte Abweichung | Ohne Material | Slots | Crew / Plätze | Energie erzeugt / Ruhe | Tempo m/s |
|---|---|---|---|---|---|---|---|
| Neu6/fighter-titan | 1978 | resources 4.9 % (19575 statt 20593) | money 1.1 % | 5 | 8 / 26 | 7.57 / 2.88 GW | 459 |
| Neu6/freighter-titan | 1929 | resources 5.2 % (18278 statt 19272) | money 1.3 % | 5 | 5 / 26 | 5.29 / 1.92 GW | 379 |
| Neu6/warship-titan | 1934 | resources 5.3 % (17964 statt 18971) | money 1.4 % | 4 | 5 / 24 | 6.03 / 1.59 GW | 365 |
| Neu6/miner-titan | 1867 | resources 5.0 % (17783 statt 18729) | money 1.4 % | 5 | 5 / 28 | 5.33 / 2.16 GW | 377 |
| Neu6/warship-trinium-all | 1948 | resources 4.0 % (24042 statt 25054) | torpedoes 2.2 % | 4 | 5 / 14 | 4.78 / 2.38 GW | 316 |
| Neu6/freighter-avorion | 1951 | resources 4.1 % (23768 statt 24780) | money 0.3 % | 5 | 5 / 24 | 10.32 / 2.90 GW | 376 |
| Neu7/fighter-titan | 1887 | resources 5.2 % (19075 statt 20123) | money 1.1 % | 5 | 9 / 28 | 8.00 / 2.80 GW | 467 |
| Neu7/freighter-titan | 1850 | resources 5.3 % (18359 statt 19394) | money 1.3 % | 5 | 5 / 27 | 5.72 / 2.06 GW | 387 |
| Neu7/warship-titan | 1766 | resources 5.9 % (16275 statt 17291) | money 1.5 % | 5 | 5 / 23 | 5.57 / 1.49 GW | 360 |
| Neu7/miner-titan | 1730 | resources 6.5 % (14140 statt 15119) | money 1.7 % | 5 | 5 / 22 | 4.07 / 1.48 GW | 357 |
| Neu7/warship-trinium-all | 1959 | resources 4.5 % (23396 statt 24506) | torpedoes 3.8 % | 5 | 5 / 15 | 4.49 / 2.33 GW | 320 |
| Neu7/freighter-avorion | 1876 | resources 4.2 % (23911 statt 24949) | money 0.3 % | 5 | 5 / 24 | 10.36 / 2.98 GW | 375 |

„Ohne Material“: größte Abweichung der übrigen Werte.

## Hangar und Torpedos

- Hangar (nur in den beiden Trinium-Schiffen): Startpunkt 0,75 vor der Fläche +z des Hangarblocks, davor ist alles frei.
- Torpedolager: Lagerraum passt (Abweichung bis 3,8 %, das Spiel zeigt ganze Zahlen).
- Torpedoschächte: Je Schachtblock hat ein Schacht eine andere Kapazität (8 oder 14 statt 15). Was die Zahl bedeutet, ist nicht geklärt.

## Links und rechts

Das Spiel nennt in seinen Matrizen **+x „right“** (right = +x, up = +y, look = +z; `MatrixLookUp` ebenso). In der Ansicht (three.js, rechtshändig) liegt +x beim Blick vom Heck zum Bug **links**. Wenn das Spiel +x auch auf dem Bildschirm rechts zeigt, ist die Ansicht gespiegelt (`MIRROR_X` müsste `true` sein). Der Server zeichnet nichts, also ist das **ein Indiz, kein Beweis**: ein Blick im Spiel auf ein Schiff mit einseitigem Cockpit klärt es.

## Behobene Abweichung

**Material und Preis** (`src/avogen/interior/values.py`, `compute`): Das Spiel rundet `money` und `resources` **je Block auf**. Summe von `ceil(k · Volumen)` trifft auf die Einheit genau (vier Schiffe nachgerechnet); die frühere Summe ohne Rundung lag je Schiff um rund 1000 zu niedrig (etwa 0,5 je Block), beim Material 4 bis 6,5 %, beim Preis bis 1,7 %. Seit b6919b8 rundet das Wertemodell ebenso; Material und Preis aller zwölf Schiffe stimmen damit genau.

## Unbekannt

- Annahme im Baumodus (besonders die überlappenden Hüllquader).
- Links/rechts auf dem Bildschirm.
- Verhalten bei Beschuss, Kollision und beim Boosten.
- Jägerstart und Torpedoabschuss selbst.

Neu prüfen: `mise exec -- uv run python -m avogen.calibration.ship_checks <Hülle.xml> ...` (rund 1 min, Ergebnis in `.work/server/ship-checks.json`).
