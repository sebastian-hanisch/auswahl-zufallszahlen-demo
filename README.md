# Gemeinsame Zufallszahlen beim Auswählen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-auswahl-zufallszahlen-demo.streamlit.app/)**

Demo der Reihe „Die beste Variante wählen erklärt“ (Teilgebiet der Simulationsoptimierung: Auswahl aus endlich vielen Varianten) für die Website
„Sebastian Hanisch – Operations Research und Machine Learning“. Wer mehrere Varianten eines Systems simuliert, kann ihnen **dieselben Zufallszahlen** geben (englisch
common random numbers, CRN). Die Demo misst an einer simulierten Lkw-Abfertigung mit 15 Varianten, welche Auswahlverfahren daraus weniger Läufe machen, woran die
Synchronisierung hängt und was ihre Zusage „das ist die beste“ dann noch wert ist. Die Verfahren sind bekannt (Ranking and Selection); eine Neuheit wird nicht behauptet.

## Warum dieses Problem

Gemeinsame Zufallszahlen sollen die **Differenzen** zwischen Varianten ruhiger machen: Var(X − Y) = Var X + Var Y − 2·Cov(X, Y), kleiner also bei positiver Kovarianz. Ob ein
Auswahlverfahren davon etwas hat, hängt davon ab, womit es rechnet: mit den Streuungen je Variante oder mit den Streuungen der Differenzen. Und einige Verfahren setzen unabhängige Varianten voraus.

## Kernaussage

**An dieser Lkw-Abfertigung (15 Verteilungen, je Zweck ein eigener Strom) brauchte KN mit gemeinsamen Zufallszahlen 3,2- bis 6,4-mal weniger Läufe als KN mit
unabhängigen (δ = 10 bis 2, n0 je Schema abgestimmt; mit n0 = 20 für alle 1,95- bis 7,89-mal). KN rechnet mit der Varianz der Differenzen und kann die Kopplung
deshalb nutzen. Rinott spart nichts, weil sein Umfang nur an den Streuungen je Verteilung hängt, und NSGS sparte an der Anlage, wie sie ist, abgestimmt nichts.
Rinott und NSGS setzen unabhängige Läufe voraus.**

Gilt nur mit:

* **Aufwand, nicht gleiche Güte:** Der Faktor vergleicht Läufe. Die PCS ist je Verfahren verschieden und an der Anlage, wie sie ist, bei diesen δ **nicht zugesagt** (die zwei
  besten Verteilungen liegen 0,111 auseinander). KN, abgestimmt, δ = 10 / 5 / 2: PCS gemeinsam 50,8 / 54,0 / 56,6 %, unabhängig 49,3 / 54,1 / 56,6 %. Eine schlechte Wahl
  (δ oder mehr hinter der besten) kam in keiner der 184 000 vorgerechneten Auswahlen dieser Anlage vor.
* **Synchronisierung:** Mit **einem einzigen Strom für alles** bleibt fast nichts: KN 1,04- bis 1,05-fach, NM-bonf bis 1,14-fach, bei gleich verteiltem Budget 1,07- bis
  1,14-fach (dort ergeben zwei unabhängige Ziehungen gegeneinander in derselben Rechnung schon 1,03 und 1,06). „Je Lkw“ gibt andere Zahlen (KN bei δ = 5 und 2: 4,01
  und 5,88).
* **Ungünstigste Lage** (konstruiert mit dem Rauschen der Anlage, drei Zuordnungen der besten, δ = 5 und 2): KN abgestimmt 5,4- bis 10,7-mal, mit n0 = 20 6,9- bis 11,1-mal.
* **Rinott:** 0,99 bis 1,00, an der Anlage wie sie ist und in der ungünstigsten Lage, abgestimmt wie mit n0 = 20.
* **NSGS an der Anlage, wie sie ist:** abgestimmt 0,88 bis 0,97 (bei δ = 10 teurer, 0,88; bei δ = 5 und 2 fast gleich, 0,97 und 0,96); mit n0 = 20 teurer, 0,78 bis 0,88.
* **NSGS in der ungünstigsten Lage:** Abgestimmt **spart** es dort, bei δ = 5 1,08- bis 1,22-fach, bei δ = 2 1,10- bis 1,17-fach; mit n0 = 20 0,96 bis 0,98. Das Vorzeichen hängt am n0:
  bei **gleichem** n0 in beiden Schemata reicht das Verhältnis von 0,79 bis 1,22 (Abstimm-Läufe, 2 000 Wiederholungen der ersten Stufe).
* **Verletzte Voraussetzung:** In der konstruierten ungünstigsten Lage (nie negative Korrelation) lag die PCS von KN, Rinott, NSGS und NM-bonf in keiner Zelle unter
  95 % − 3 Standardfehler (je 12 Zellen gemeinsam und unabhängig; bei KN gemeinsam sind es 9 verschiedene Messungen, weil in drei Zellen n0 = 20 abgestimmt wurde, also
  die Standardeinstellung). Die Sphärizitätsfassung NM-sph lag dort gemeinsam in 2 von 12 Zellen darunter (beste = Verteilung mit der größten Differenzvarianz, n0 = 20:
  94,05 % bei δ = 5 und 94,22 % bei δ = 2). Bei **konstruierter negativer Korrelation** verfehlten Rinott und NSGS 95 % in manchen Lagen deutlich (unter 94 %: zwei
  Varianten, ρ = −0,5 und −0,9; bei ρ = −0,9: 90,30 % und 91,29 %). An der Anlage, wie sie ist, ist die PCS-Zusage bei diesen δ nicht prüfbar.

## Modell

* **Anlage:** drei Stufen (Einfahrt, Prüfung, Laderampe) mit Plätzen 12, 8 und 8; Ankünfte 18 Lkw je Stunde; je Arbeitskraft 12, 8 und 6 Bedienungen je Stunde (exponentiell);
  eine Stufe beginnt nur, wenn dahinter ein freier, noch nicht vergebener Platz ist; an der vollen Einfahrt wird abgewiesen; 8-Stunden-Schicht ab leerem Gate.
  10 Arbeitskräfte auf die Stufen verteilt, mindestens 2 je Stufe: **15 Verteilungen** (Varianten). Kosten je Schicht = Lkw-Stunden an der Anlage + 3 × abgewiesene Lkw.
  Die erwarteten Kosten sind **exakt** (instationäre Markov-Kette): beste (3,3,4) mit 80,488, dann (2,4,4) mit +0,111 und (2,3,5) mit +3,231. Die Kosten sind rechtsschief
  (Schiefe von (3,3,4): 1,5), also nicht normal verteilt.
* **Lauf** = eine Schicht einer Verteilung. Gezählt werden Läufe **je Auswahl über alle Verteilungen summiert**, die erste Stufe mitgezählt.
* **PCS** (probability of correct selection): Wahrscheinlichkeit, die beste zu wählen. **PGS(δ)** (probability of good selection): eine Verteilung **weniger als** δ hinter der
  besten zu wählen. **Indifferenzzone:** Zugesagt ist die PCS, wenn die beste mindestens δ vorn liegt.
* **Faktor** = mittlere Läufe desselben Verfahrens mit unabhängigen Läufen ÷ mit gemeinsamen, gleiches δ.
* Alle Verfahrensmodule **maximieren** Erträge (Ertrag = minus Kosten, gedreht an einer Stelle: `azz_vehikel.ertrag`).

### Synchronisierung „je Zweck“

Je Schicht vier Ströme: Ankunft, Einfahrt, Prüfung, Laderampe. Die j-te Zahl des Ankunftsstroms gibt die j-te Zwischenankunftszeit; auch abgewiesene Lkw verbrauchen eine.
**Die k-te begonnene Bedienung einer Stufe bekommt die k-te Zahl des Stroms dieser Stufe.** Die Dauer hängt nicht am Lkw. Nach jedem Ereignis beginnt je Stufe höchstens
eine Bedienung, die Nummern sind damit eindeutig. Gemeinsam hängt ein Strom nur an Zufalls-Seed, Schicht und Zweck, unabhängig zusätzlich an der Verteilung.

Zum Vergleich: **Unabhängig**; **Je Lkw** (der j-te ankommende Lkw bekommt auf jeder Stufe die j-te Zahl dieses Stroms, Warteschlangen in Ankunftsreihenfolge); **Nur Ankünfte
eigen** (ein zweiter Strom für alle Bedienzeiten in der Reihenfolge der Bedienbeginne); **Ein Strom für alles** (bei einer Ankunft zuerst die nächste Zwischenankunftszeit,
dann die neuen Bedienungen in der Reihenfolge Rampe, Prüfung, Einfahrt).

**Drei Lkw zum Nachrechnen** (zwei Stufen ohne Platzgrenze, Ankünfte in Minute 0, 1, 2; Zahlen Einfahrt 10, 2, 3, Rampe 5, 1, 4; A mit einer Kraft an der Einfahrt, B mit
zwei): A braucht unter beiden Regeln 48 Lkw-Minuten (Austritte 15, 16, 20). In B überholt Lkw 2; „je Zweck“ gibt 28 Lkw-Minuten, „je Lkw“ 26. Gerechnet wird das Beispiel in
der App mit demselben Ereigniskern wie die Simulation.

### Vorrat

Ein eingefrorener Vorrat (`data/azz_vorrat.npz`, 1,0 MB): 20 000 Schichten × 15 Verteilungen, „je Zweck“. **Jede Spalte ist auf die exakte Wahrheit verschoben** (größte
Verschiebung 0,49 Kosteneinheiten bei (2,5,3)); Streuungen (23,8 bis 56,6) und Korrelationen bleiben. Ohne Verschiebung läge der Zufallsfehler eines Mittels in der
Größenordnung des Abstands der zwei besten. Gemeinsam ziehen heißt eine Zeile für alle, unabhängig eine eigene Zeile je Verteilung. Gegengeprüft mit frisch simulierten,
unverschobenen Schichten (Tabelle unten). **Zufall:** SplitMix64 (`azz_rng.py`); Abstimmen, Messen, frische Schichten, Experiment 5 und gleich verteiltes Budget haben
getrennte Seeds (1001, 2002, 3003, 4004, 5005), der Vorrat den Seed 30. Der Knopf „frisch simulieren“ der App benutzt den Zufalls-Seed der Seitenleiste in einem
eigenen Schlüsselraum: Für keinen wählbaren Seed (0 bis 999 999) fallen seine Stromschlüssel bis zur Schichtnummer mit denen des Vorrats oder der vorgerechneten
Gegenprobe zusammen, auch nicht mit 30 oder 3003 (`tests/test_schluesselraeume.py`; dort ebenso für die live simulierten Schichten der Experimente 1 und 3).

## Methodik

| Verfahren | Regel (α = 0,05) | Zusage mit gemeinsamen Zufallszahlen |
|---|---|---|
| **KN** (Kim und Nelson) | streicht fortlaufend; Varianz jeder Paardifferenz aus der ersten Stufe | ja: PCS in der Indifferenzzone (Kim/Nelson, WSC 2007: gemeinsame Zufallszahlen erlaubt; dass dann die Zeilen gemeinsam normal sein müssen, ist eine eigene Präzisierung); keine PGS-Zusage |
| **Rinott** | zweistufig, Umfang aus der Streuung je Verteilung | nein, setzt unabhängige Varianten voraus (dann PCS in der Indifferenzzone und PGS(δ) in allen Lagen; zur PGS: Eckman/Henderson, WSC 2018, Abschnitt 3.2) |
| **NSGS** | einmal aussieben aus den Streuungen je Verteilung, dann Rinott-Stufe | nein, setzt unabhängige Varianten voraus; eine PGS-Zusage schreibt die Demo NSGS auch sonst nicht zu |
| **NM-sph** (Nelson/Matejcik, Sphärizität) | zweistufig, eine gemeinsame Varianz aller Paardifferenzen, g aus der mehrdimensionalen t-Verteilung | ja, wenn alle Paardifferenzen gleich variabel sind; hier grob verletzt |
| **NM-bonf** (Bonferroni-Fassung) | zweistufig, größte Varianz einer Paardifferenz, t-Quantil zu 1 − α/14 | ja: PCS in der Indifferenzzone. **Diese Auswahlform ist selbst hergeleitet** (gedruckt gesehen: die Intervallfassung nach Clark/Yang bei Nakayama; das Bonferroni-Quantil setzen nach [Hong, Fan und Luo 2021](https://arxiv.org/abs/2008.00249), Abschnitt 3.1, schon Clark und Yang 1986 ein). Herleitung im 📐-Expander |

* Rinotts h, g und die t-Quantile werden selbst per Quadratur gerechnet (ohne scipy). KN, Rinott, die Konstante h, NSGS und die Anlage sind Kopien aus anderen Demos dieser
  Reihe (Herkunft im Modulkopf, mit Kopier-Test). Neu hier: der synchronisierte Ereignissimulator (`azz_synchron.py`) und die zwei NM-Fassungen (`azz_nm.py`).
  Quellen der Kopien in dieser Reihe: [auswahlzusage-demo](https://github.com/sebastian-hanisch/auswahlzusage-demo) (KN, Rinott, Konstante h, Anlage) und [aussieben-demo](https://github.com/sebastian-hanisch/aussieben-demo) (NSGS).

* **Standard und abgestimmt:** Standard ist n0 = 20 für alle. „Abgestimmt“ heißt: n0 je Verfahren und je Schema aus 5, 10, 20, …, 1 280 (liegt die Wahl bei 1 280, auch 2 560
  und 5 120) nach den wenigsten mittleren Läufen auf dem Abstimm-Seed (zweistufige Verfahren 2 000 Wiederholungen der ersten Stufe, KN 200 Auswahlen; bei KN wird abgebrochen,
  sobald die Läufe das Dreifache des kleinsten Werts übersteigen). Gemessen wird auf einem anderen Seed: KN 2 000 Auswahlen, die übrigen 4 000, bei δ = 2 für Rinott und NM-bonf
  (und NM-sph unabhängig) 2 000; NM-sph gemeinsam in der ungünstigsten Lage 10 000.

## Befunde (gemessen, keine Behauptungen)

Kennzahlen aus `data/azz_tabellen.json` (Erzeuger `tools/azz_make_tables.py`, mit `--check`). Die Messzahlen und Modellwerte dieser README prüft `tests/test_claims.py`;
nicht darunter sind die Testzahl, die Rechenzeiten und die zitierten früheren Werte.

### Wie stark korrelieren die Verteilungen?

| Frage | Befund |
|---|---|
| Korrelation der Kosten, alle 105 Paare im Vorrat | 0,628 bis 0,9995, Median 0,818, keine negativ |
| (3,3,4) gegen (2,4,4) | Korrelation 0,908, Streuungen 26,1 und 23,8; die Varianz der Differenz ist 10,5-mal kleiner als unabhängig |

### Wer nutzt die Korrelation? (Anlage wie sie ist, abgestimmt)

Läufe je Auswahl mit gemeinsamen Zufallszahlen, in Klammern der Faktor gegen dasselbe Verfahren mit unabhängigen Läufen:

| Verfahren | δ = 10 | δ = 5 | δ = 2 |
|---|---|---|---|
| KN | 186 (3,17) | 335 (4,38) | 904 (6,43) |
| NSGS (außerhalb der Voraussetzung) | 813 (0,88) | 1 889 (0,97) | 9 354 (0,96) |
| Rinott (außerhalb der Voraussetzung) | 4 960 (1,00) | 19 153 (1,00) | 118 699 (1,00) |
| NM-sph (Voraussetzung verletzt) | 1 005 (4,26) | 3 984 (4,29) | 24 798 (4,30) |
| NM-bonf | 2 514 (3,04) | 9 450 (3,06) | 57 839 (3,05) |
| KN **unabhängig** | 589 | 1 468 | 5 809 |

Mit n0 = 20 für alle: KN 301 / 359 / 904 Läufe (Faktor 1,95 / 4,42 / 7,89); NSGS Faktor 0,88 / 0,81 / 0,78; Rinott 0,99; NM-sph 4,27 / 4,29 / 4,29; NM-bonf 4,14 / 4,15 / 4,17.

* **NM gegen KN, beide gemeinsam:** NM-sph braucht abgestimmt das 5,4-, 11,9- und 27,4-Fache von KN (mit n0 = 20 das 3,4- bis 27,9-Fache), NM-bonf das 13,5-, 28,2- und
  64,0-Fache (mit n0 = 20 das 10,9- bis 89,8-Fache). Die PCS ist dabei nicht angeglichen (δ = 2, abgestimmt: KN 56,6 %, NM-sph 65,9 %, NM-bonf 73,8 %). In allen sechs Zellen (δ = 10, 5, 2, beide Einstellungen) braucht
  NM-sph **mit** gemeinsamen Zufallszahlen mehr Läufe als KN **ohne** (abgestimmt das 1,7- bis 4,3-Fache).
* **Güte ist nicht gleich:** Rinott setzt die Korrelation in Güte statt in weniger Läufe um: erwartete Mehrkosten der Wahl (Opportunitätskosten) bei δ = 5, abgestimmt,
  0,082 unabhängig gegen 0,044 gemeinsam. Bei δ = 2 liegt die PCS gemeinsam bei KN 56,6 %, NSGS 66,4 %, Rinott 62,8 %, NM-sph 65,9 %, NM-bonf 73,8 %.
* **Sphärizität** ist grob verletzt: Die Varianz der Paardifferenzen reicht von 3,0 bis 2 127 (Verhältnis 713), Greenhouse-Geisser-ε = 0,166 (1 bei Sphärizität).

### Die Falle: derselbe Zufalls-Seed

Je Stromregel 20 000 Schichten (verschoben auf die Wahrheit); Nenner jedes Faktors ist dieselbe unabhängige Ziehung aus dem Vorrat dieser Demo. KN und die gleich verteilte
Zuteilung:

| Stromregel | Korrelation Median | KN abgestimmt, δ = 5 / 2 | gleich verteilt: PGS(2) ≥ 95 % / Mehrkosten ≤ 0,1 |
|---|---|---|---|
| Unabhängige Läufe | 0,000 | 1,00 / 1,00 | 1,03 / 1,06 |
| Ein Strom für alles | 0,055 | 1,05 / 1,05 | 1,07 / 1,14 |
| Nur Ankünfte eigen | 0,758 | 3,47 / 4,70 | 10,4 / 11,1 |
| **Je Zweck** | 0,818 | 4,38 / 6,43 | 13,3 / 13,6 |
| Je Lkw | 0,810 | 4,01 / 5,88 | 13,3 / 13,0 |

* Über δ = 10, 5, 2 und beide Einstellungen liegt mit **einem Strom für alles** KN bei 1,04 bis 1,05, NM-sph bei 1,07, NM-bonf bei 1,09 bis 1,14. Schon ein eigener
  Ankunftsstrom bringt gleich verteilt rund das 10- bis 11-Fache. **Rinotts Läufe ändern sich in keiner Stromregel nennenswert:** sein Faktor liegt in allen 30 Zellen zwischen 0,99 und 1,01.
* **Gleich verteilt** heißt: jede Verteilung bekommt gleich viele Schichten, gewählt wird das beste Mittel (20 000 Wiederholungen). Der Faktor ist das kleinste nötige n je
  Verteilung unabhängig ÷ gemeinsam: unabhängig 146 (PGS(2)) und 312 (Mehrkosten), „je Zweck“ 11 und 23. Weil n ganzzahlig ist, ändert ein Schritt bei n = 11 den Faktor um
  etwa 9 %. Die Zeile „Unabhängige Läufe“ vergleicht zwei unabhängige Ziehungen miteinander und ergibt schon 1,03 und 1,06; die Faktoren dieser Spalte hängen außerdem am
  gezogenen Vorrat. Unterschiede dieser Größe zwischen den Zeilen sind nicht als Wirkung der Stromregel zu lesen.

### Ungünstigste Lage mit dem Rauschen der Anlage (konstruiert)

Die Abweichungen der Spalten bleiben, die Mittel werden gesetzt: eine Verteilung kostet 100, die übrigen 100 + δ. Beste ist (a) die wahre beste (3,3,4), (b) die mit der
größten mittleren Differenzvarianz (3,2,5), (c) die mit der kleinsten (4,3,3). Spannen über (a) bis (c), δ = 5 und 2:

| Verfahren | Faktor abgestimmt, δ = 5 / 2 | Faktor mit n0 = 20 |
|---|---|---|
| KN | 5,40–8,36 / 6,67–10,66 | 6,86–11,12 |
| NSGS (außerhalb) | 1,08–1,22 / 1,10–1,17 | 0,96–0,98 |
| Rinott (außerhalb) | 1,00 / 1,00 | 0,99 |
| NM-sph | 4,29 / 4,30 | 4,30–4,31 |
| NM-bonf | 3,06 / 3,05 | 4,15–4,17 |

* Bei NM hängen die Läufe nur an den Kovarianzen der ersten Stufe; verschobene Mittel ändern sie nicht, deshalb sind die Faktoren in allen drei Zuordnungen gleich.
* **NM-sph** verfehlt die Marke 95 % − 3 SE (10 000 Wiederholungen) gemeinsam nur in Zuordnung (b) mit n0 = 20 (94,05 % und 94,22 %); abgestimmt (94,77 % und 94,70 %) und in
  (a) und (c) nicht. Auch unabhängig liegt NM-sph in (b) bei δ = 5 abgestimmt darunter (93,77 % bei 4 000 Wiederholungen): Die Sphärizität ist auch ohne Kopplung verletzt.
  **Dass in (a) und (c) nichts messbar ist, belegt nicht, dass die Annahme gilt.**
* Zur Literatur: Nach der Übersicht von Kim und Nelson (WSC 2007) haben Nelson und Matejcik (1995) gezeigt, dass Verfahren mit der Sphärizitätsannahme bis k ≤ 20 robust
  gegen Abweichungen davon sind, unter anderem weil die Annahme so wirkt, als wären alle Paarkorrelationen gleich ihrem Mittel. Die Originalarbeit ist hier nicht gelesen.

### Wo die Zusage bricht (konstruiert, synthetisch normal)

Beste δ = 0,5 vorn, Streuung 1, n0 = 20; ein gemeinsamer Faktor gibt der besten mit jeder anderen die Korrelation ρ, die anderen untereinander −ρ. PCS in %
(zweistufige Verfahren 200 000, KN 40 000 Wiederholungen; die zweite Stufe als gemeinsam normale Summe):

| k, ρ | Rinott | NSGS | NM-sph | NM-bonf | KN |
|---|---|---|---|---|---|
| 2, 0 | 95,97 | 96,99 | 95,92 | 95,92 | 97,16 |
| 2, −0,25 | 94,37 | 95,43 | 95,54 | 95,54 | 96,86 |
| 2, −0,5 | 92,84 | 93,85 | 95,34 | 95,34 | 96,60 |
| 2, −0,9 | 90,30 | 91,29 | 95,21 | 95,21 | 96,30 |
| 10, 0 | 96,41 | 97,26 | 95,06 | 99,86 | 97,12 |
| 10, −0,25 | 95,07 | 95,84 | 90,83 | 99,49 | 97,61 |
| 10, −0,5 | 94,41 | 94,80 | 86,91 | 99,33 | 98,60 |
| 10, −0,9 | 94,76 | 94,82 | 84,24 | 99,35 | 99,34 |

* Eine Regel wie in Experiment 4: **Verfehlt** heißt eine PCS mehr als 3 Standardfehler eines Anteils von 95 % unter 95 % (bei 200 000 Wiederholungen unter 94,85 %,
  bei 40 000 unter 94,67 %). **Deutlich** verfehlen (PCS unter 94 %): Rinott und NSGS bei k = 2 mit ρ = −0,5 und −0,9, NM-sph bei k = 10 mit negativer Korrelation.
  **Knapp, aber messbar** verfehlen (zwischen 94 % und der Marke): Rinott bei k = 2, ρ = −0,25 (94,37 %) und Rinott und NSGS bei k = 10 mit ρ = −0,5 und −0,9
  (94,41 bis 94,82 %). Die übrigen Zellen der Tabelle liegen nicht unter 95 %.
* KN und NM-bonf lagen in allen acht Zellen über 95 %. An der Anlage kam keine negative Korrelation vor.

### Gegenprobe mit frisch simulierten Schichten

Jede Schicht neu simuliert, höchstens einmal benutzt, **nicht** verschoben; n0 abgestimmt. Die Tabelle ist vorgerechnet; der Prüflauf (`--check`) rechnet davon nur
die ersten 10 Wiederholungen der Zelle „KN gemeinsam, 5“ neu, `tests/test_daten.py` die ersten 6:

| Verfahren, Läufe, δ | frisch: Läufe / Vorrat | frisch: PCS / Vorrat | Wiederholungen |
|---|---|---|---|
| KN gemeinsam, 5 | 333 / 335 | 57,0 / 54,0 % | 1 000 |
| KN gemeinsam, 2 | 905 / 904 | 55,2 / 56,6 % | 400 |
| KN unabhängig, 5 | 1 439 / 1 468 | 53,2 / 54,1 % | 400 |
| NSGS gemeinsam, 5 | 1 900 / 1 889 | 56,2 / 57,2 % | 600 |
| Rinott gemeinsam, 5 | 19 278 / 19 153 | 57,3 / 59,9 % | 300 |
| NM-sph gemeinsam, 5 | 3 985 / 3 984 | 54,8 / 56,5 % | 600 |
| NM-bonf gemeinsam, 5 | 9 466 / 9 450 | 56,8 / 60,5 % | 400 |

Die Läufe weichen in allen sieben Zellen um höchstens 2,0 % ab, die PCS um höchstens 1,5 gemeinsame Standardfehler; die gute Wahl gelang in allen 3 700 frischen Auswahlen. Frisch
ist der KN-Faktor bei δ = 5 4,31 (Vorrat 4,38). Die PCS am Beinahe-Gleichstand weicht frisch und aus dem Vorrat in diesen Zellen um bis zu 3,7 Prozentpunkte ab.

## Befunde und Korrekturen gegenüber früheren Rechnungen

Frühere Rechnungen mit anderen Zufallsgeneratoren sind hier neu gemessen. Sie liegen nicht im Repo; die früheren Werte sind hier nicht nachprüfbar. Abweichungen:

* **NSGS in der ungünstigsten Lage bei δ = 2:** Früher hieß es, NSGS brauche dort mit gemeinsamen Zufallszahlen **mehr** Läufe (Faktor 0,87 bis 0,88). Dort war n0 = 640 der größte
  geprüfte Wert. Mit erweitertem Raster (bis 5 120) **spart** es abgestimmt 1,10- bis 1,17-fach. Bei gleichem n0 = 640 in beiden Schemata ist der alte Wert wiederzufinden (0,87 bis 0,88).
  Deutung (nicht eigens gemessen): Sobald die Siebschwelle (W − δ)⁺ unter dem wahren Abstand δ liegt, streicht die ruhigere gemeinsame Differenz verlässlicher.
* **Ein Strom für alles:** früher 0,99- bis 1,08-fach; hier KN 1,04- bis 1,05, gleich verteilt 1,07 bis 1,14 und NM-bonf bis 1,14.
* **KN:** abgestimmt 3,2- bis 6,4-fach statt 3,2- bis 6,5-fach; mit n0 = 20 bis 7,9- statt 8,0-fach.
* **NM-sph in der ungünstigsten Lage:** kleinster gemeinsamer Wert hier 94,05 % (früher, mit normalen Läufen gleicher Kovarianz, bis 93,3 %).
* **Gleich verteiltes Budget „je Zweck“:** 13,3- und 13,6-fach statt 14,3- und 13,5-fach.
* **PCS von NM-bonf frisch gegen Vorrat:** früher 2,1 Standardfehler Abstand, hier 1,4.

## Ehrliche Grenzen

* **Eine Anlage, 15 Verteilungen.** Die Faktoren gelten für diese Anlage und ihre Streuungsstruktur.
* An der Anlage, wie sie ist, lässt sich die PCS-Zusage bei δ = 10, 5, 2 nicht prüfen; die ungünstigste Lage und Experiment 5 sind konstruiert.
* Der Vergleich NM gegen KN vergleicht Läufe bei **ungleicher** PCS; ein Vergleich bei gleicher PCS fehlt.
* Abgestimmte n0 liegen in manchen Zellen am Ende des Rasters: NM-bonf unabhängig bei δ = 2 bei 5 120 (an der Anlage, wie sie ist, sanken die Läufe von 2 560 auf
  5 120 noch um 0,9 %); NSGS gemeinsam in zwei Zellen der ungünstigsten Lage bei 5 120 (dort kostete ein doppelt so großes n0 allein in der ersten Stufe mehr als die
  gemessenen Läufe). In den Vergleichen der Stromregeln liegen bei δ = 2 drei weitere Zellen bei 5 120: NM-sph und NM-bonf mit „Unabhängige Läufe“, NM-bonf mit
  „Ein Strom für alles“.
* Die frische Gegenprobe hat 300 bis 1 000 Wiederholungen je Zelle und nur eine Zelle je Verfahren (KN drei).
* **Gleiche Spalten:** Haben zwei Verteilungen in jedem Lauf exakt dieselben Werte, ist die Varianz ihrer Differenz null, die Grenze zwischen ihnen null und die Summen
  sind gleich; die strenge Aussiebregel streicht dann keine der beiden wegen der anderen. Bleiben nur Verteilungen übrig, zwischen denen alle Grenzen null sind, ist KN
  fertig, und unter ihnen entscheidet der Zufall (so hier festgelegt, kein Abbruch); scheiden beide gegen eine bessere dritte aus, endet KN gewöhnlich. Im Vorrat
  dieser Demo gibt es keine zwei gleichen Spalten (größte Korrelation 0,9995).
* Die Auswahlform von NM-bonf ist selbst hergeleitet; Rinott (1978), Kim/Nelson (2001), Nelson/Swann/Goldsman/Song (2001), Nelson/Matejcik (1995) und Clark/Yang (1986) sind
  nicht gelesen. Gelesen: Kim/Nelson (WSC 2007), Goldsman/Nelson (WSC 1998); teilweise: Goldsman/Kim/Nelson (WSC 2005), Eckman/Henderson (WSC 2018 und ein
  Arbeitspapier zu Zusagen mit fester Sicherheit), Nakayama, Hong/Fan/Luo (2021, Abschnitt 3.1).
* Gemeinsame Zufallszahlen helfen nicht in jedem Fall: In einer Aufgabe von [stichprobenbaum-demo](https://github.com/sebastian-hanisch/stichprobenbaum-demo) wählen
  gemeinsame Szenarien häufiger falsch als eigene (das betrifft die Güte der Wahl, nicht die Zahl der Läufe eines Auswahlverfahrens). Den Mechanismus selbst zeigen
  [gekoppelte-ziehungen-demo](https://github.com/sebastian-hanisch/gekoppelte-ziehungen-demo) und [output-analysis-demo](https://github.com/sebastian-hanisch/output-analysis-demo).

## Rechenzeit

Live in der App (Runtime-Umgebung, ein Prozess, per AppTest auf einem nebenbei belasteten Rechner gemessen; nicht jede Eingabe): erster Aufruf etwa 3 bis 4,5 s,
Preset-Wechsel und die gemessenen Reglerränder bis etwa 1,2 s, mit neuem Zufalls-Seed in vier gemessenen Einstellungen bis etwa 2 s. Der Knopf „frisch simulieren“
braucht je nach Zufalls-Seed sehr verschieden lange: bei δ = 2 mit unabhängigen Läufen in 20 Messungen (n0 = 10 und 20, je zehn Seeds) 1,3 bis 11,9 s, Median 3,6 s.
Vorgerechnet sind alle Tabellen (`data/azz_tabellen.json`, 75 KB; Erzeugen in Teilen mit mehreren Aufrufen) und der Vorrat (unter 1 Minute).

## Tests

355 Tests (`pytest tests/ -q`, mit `-n 3` rund eine Minute). Orakel:

* **Synchronisierung gegen die Definition** (`test_oracle_synchron.py`): ein aus dem Modelltext neu geschriebener Referenzsimulator (Lkw als Objekte, reservierte Plätze, Ströme
  **nacheinander** aus dem skalaren SplitMix64 gelesen) liefert in allen fünf Stromregeln dieselben Schichten und Bedienbeginne; „je Zweck“: die k-te begonnene Bedienung einer Stufe
  bekommt die k-te Zahl; Ankünfte und k-te Dauer je Stufe sind in allen 15 Verteilungen bitgleich; nie zwei Beginne je Stufe und Ereignis (über 20 000 Ereignisse); die
  Stromzustände überschneiden sich nicht (Lage im SplitMix64-Zyklus).
* **Randverteilungen gegen die exakte Wahrheit** (`test_oracle_randverteilungen.py`): in jeder Stromregel Kosten, abgewiesene Lkw und Lkw-Stunden gegen die Markov-Kette, die
  ganze Verteilung des Zustands am Schichtende gegen ein eigenes Matrixexponential.
* **Schlüsselräume** (`test_schluesselraeume.py`): Die Stromschlüssel der live frisch simulierten Schichten fallen bis zur Schichtnummer für keinen wählbaren
  Zufalls-Seed mit denen des Vorrats oder der vorgerechneten Gegenprobe zusammen.
* **Verfahren** (`test_oracle_verfahren.py`): KN und beide NM-Fassungen gegen naive Schleifen; g und h gegen Monte Carlo ihrer Definition; die gemeinsame Varianz als Mittel aller
  Paarvarianzen; die Abkürzung in Experiment 5 gegen ausdrücklich gezogene Läufe.
* Dazu Einheiten-, Eigenschafts-, Zweig-, Verdikt-, Claims-, AppTest-, Layout-, Permalink-, Kopier- und Datenprüftests.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `azz_synchron.py` | synchronisierter Ereignissimulator mit fünf Stromregeln |
| `azz_nm.py` | NM-sph und NM-bonf |
| `azz_kn.py`, `azz_rinott.py`, `azz_nsgs.py`, `azz_konstanten.py`, `azz_quellen.py`, `azz_vehikel.py`, `azz_rng.py`, `azz_format.py` | kopierte Kernmodule (Herkunft im Kopf) |
| `azz_vorrat.py` | Vorrat, gemeinsames und unabhängiges Ziehen, Korrelationsmaße |
| `azz_frisch.py` | frisch simulierte Schichten als Beobachtungsquelle |
| `azz_lagen.py` | ungünstigste Lage und synthetische Faktorlage |
| `azz_messung.py`, `azz_evaluation.py` | Messen, Abstimmen, Auswertung für die App |
| `azz_verdikte.py` | Verdikte als reine Funktionen |
| `azz_beispiele.py` | die drei Lkw zum Nachrechnen |
| `azz_constants.py`, `azz_presets.py`, `azz_layout.py`, `azz_visualization.py`, `azz_pdf_export.py` | Regler, Presets, Kopf, Diagramme, PDF |
| `modul_frisch.py` | Hilfsmodule nach einem Update neu laden |
| `tools/azz_make_pool.py`, `tools/azz_make_tables.py` | Erzeuger der eingefrorenen Dateien, beide mit `--check` |
| `data/` | Vorrat und Tabellen |
| `tests/` | Tests |

## Bewusst nicht umgesetzt

* KN++ (schätzt die Varianzen nach), Verfahren ohne Indifferenzzone, Budgetverfahren.
* Die Stromregel mit gemeinsamen Ereigniszeiten (Uniformisierung), andere Anlagen, k = 36.
* Eine negative Korrelation durch eine reale Fehlzuordnung an der Anlage (etwa gespiegelte Ströme) wurde nicht gesucht.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

In der Streamlit Community Cloud wird die App mit Python 3.14 angelegt; die CI läuft mit Python 3.12.

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy, pandas und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
