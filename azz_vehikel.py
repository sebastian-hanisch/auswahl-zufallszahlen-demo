# Kopie von auswahlzusage-demo/asz_vehikel.py; geändert ist nur der Präfix (geprüft in tests/test_kopien.py).
"""Vehikel Lkw-Abfertigung: drei Stufen (Einfahrt, Prüfung, Laderampe), eine Schicht von 8 h ab leerem Gate.

Modell: Ankünfte Poisson mit λ = 18 Lkw/h; je Arbeitskraft Bedienraten 12, 8 und 6 Lkw/h (exponentiell); Plätze 12, 8 und 8 (inklusive der Lkw in
Bedienung). 10 Arbeitskräfte werden auf die Stufen verteilt, jede Stufe mindestens eine: 36 Verteilungen; die Teilmenge mit mindestens zwei Kräften
je Stufe hat 15. Eine Stufe beginnt eine Bedienung nur, wenn dahinter ein freier, noch nicht vergebener Platz ist. An der vollen Einfahrt wird
abgewiesen. Kosten je Schicht = Lkw-Stunden an der Anlage + 3 × abgewiesene Lkw.

* `wahrheit`: erwartete Kosten (bzw. abgewiesene Lkw) aus der instationären Markov-Kette, per Uniformisierung, ohne Simulation.
* `simuliere`: unabhängig gezogene Schichten (je Aufruf ein eigener Zufallsstrom), vektorisiert über die Schichten.

**Vorzeichen:** Alle Auswahlverfahren maximieren. `ertrag` dreht die Kosten an genau dieser einen Stelle."""

import math

import numpy as np

import azz_rng as R

C1, C2, C3 = 12, 8, 8                      # Plätze je Stufe
KRAEFTE = 10
SCHICHT = 8.0                              # Stunden
LAMBDA = 18.0                              # Ankünfte je Stunde
RATEN = (12.0, 8.0, 6.0)                   # Bedienungen je Kraft und Stunde
ABWEISUNG = 3.0                            # Kosten je abgewiesenem Lkw (in Lkw-Stunden)
ZWECK_SIMULATION = 11


def ertrag(kosten):
    """Ertrag = minus Kosten (die einzige Stelle, an der das Vorzeichen gedreht wird)."""
    return -np.asarray(kosten, dtype=np.float64)


def alle_verteilungen():
    """Die 36 Verteilungen (s1, s2, s3) mit s1 + s2 + s3 = 10 und mindestens einer Kraft je Stufe."""
    return [(a, b, KRAEFTE - a - b) for a in range(1, KRAEFTE - 1) for b in range(1, KRAEFTE - a)]


def verteilungen(k: int):
    """Die Verteilungen zur Variantenzahl 15 (mindestens zwei Kräfte je Stufe) oder 36 (alle)."""
    alle = alle_verteilungen()
    if k == 36:
        return alle
    if k == 15:
        return [s for s in alle if min(s) >= 2]
    raise ValueError("k muss 15 oder 36 sein")


def name(s) -> str:
    return f"({s[0]},{s[1]},{s[2]})"


# --- exakte Wahrheit ------------------------------------------------------------------------------------------------------------------------

def uebergangsraten(s, lam: float = LAMBDA, raten=RATEN, c=(C1, C2, C3)):
    """Raten je Zustand (n1, n2, n3) als Felder der Form (C1+1, C2+1, C3+1): Ankunft, Ende der Stufen 1, 2 und 3.
    Stufe i bedient min(n_i, s_i, freie Plätze dahinter) Lkw gleichzeitig."""
    n1, n2, n3 = np.meshgrid(np.arange(c[0] + 1), np.arange(c[1] + 1), np.arange(c[2] + 1), indexing="ij")
    ankunft = np.where(n1 < c[0], lam, 0.0)
    r1 = np.minimum(np.minimum(n1, s[0]), c[1] - n2) * raten[0]
    r2 = np.minimum(np.minimum(n2, s[1]), c[2] - n3) * raten[1]
    r3 = np.minimum(n3, s[2]) * raten[2]
    return (n1, n2, n3), ankunft, r1, r2, r3


def uniformisierungsrate(s, lam: float = LAMBDA, raten=RATEN) -> float:
    return lam + s[0] * raten[0] + s[1] * raten[1] + s[2] * raten[2]


def poisson_tailgewichte(mittel: float, laenge: int):
    """P(N > i) für N ~ Poisson(mittel), i = 0..laenge−1."""
    i = np.arange(laenge)
    log_pmf = i * math.log(mittel) - mittel - np.array([math.lgamma(v + 1.0) for v in i])
    pmf = np.exp(log_pmf)
    ab = np.cumsum(pmf[::-1])[::-1]
    return np.concatenate([ab[1:], [0.0]])


def erwartete_integrale(s, T: float = SCHICHT, lam: float = LAMBDA, raten=RATEN, c=(C1, C2, C3)):
    """(erwartete Lkw-Stunden, erwartete abgewiesene Lkw, Wahrscheinlichkeitssumme am Ende) über die Schicht [0, T] ab leerem Gate.

    Uniformisierung mit Rate L: ∫0^T p(t) dt = Σ_i P(Poisson(L·T) > i)/L · p(0)·P^i."""
    (n1, n2, n3), ankunft, r1, r2, r3 = uebergangsraten(s, lam, raten, c)
    L = uniformisierungsrate(s, lam, raten)
    bleib = 1.0 - (ankunft + r1 + r2 + r3) / L
    anzahl = (n1 + n2 + n3).astype(np.float64)
    voll = (n1 == c[0]).astype(np.float64) * lam          # Rate der Abweisungen
    mittel = L * T
    schritte = int(mittel + 14.0 * math.sqrt(mittel) + 40)
    gewicht = poisson_tailgewichte(mittel, schritte) / L
    p = np.zeros(bleib.shape)
    p[0, 0, 0] = 1.0
    qa, q1, q2, q3 = ankunft / L, r1 / L, r2 / L, r3 / L
    stunden = abgewiesen = 0.0
    for i in range(schritte):
        stunden += gewicht[i] * float(np.vdot(p, anzahl))
        abgewiesen += gewicht[i] * float(np.vdot(p, voll))
        neu = p * bleib
        neu[1:, :, :] += (p * qa)[:-1, :, :]
        neu[:-1, 1:, :] += (p * q1)[1:, :-1, :]
        neu[:, :-1, 1:] += (p * q2)[:, 1:, :-1]
        neu[:, :, :-1] += (p * q3)[:, :, 1:]
        p = neu
    return stunden, abgewiesen, float(p.sum())


def wahrheit(s, kennzahl: str = "kosten", **kw) -> float:
    """Erwartungswert der Kennzahl einer Schicht: 'kosten' oder 'abgewiesen' (Lkw)."""
    stunden, abgewiesen, _ = erwartete_integrale(s, **kw)
    if kennzahl == "kosten":
        return stunden + ABWEISUNG * abgewiesen
    if kennzahl == "abgewiesen":
        return abgewiesen
    raise ValueError("kennzahl: 'kosten' oder 'abgewiesen'")


def wahrheit_alle(vert, kennzahl: str = "kosten", **kw) -> np.ndarray:
    return np.array([wahrheit(s, kennzahl, **kw) for s in vert])


# --- Simulation -----------------------------------------------------------------------------------------------------------------------------

def simuliere(s, anzahl: int, start, T: float = SCHICHT, lam: float = LAMBDA, raten=RATEN, c=(C1, C2, C3)):
    """`anzahl` unabhängige Schichten der Verteilung s; gibt (kosten, abgewiesen) je Schicht zurück.

    `start` ist ein SplitMix64-Startzustand (aus `azz_rng.strom_start`); jede Wartezeit und jede Ereignisauswahl bekommt eine eigene Zahl aus
    diesem Strom. Uniformisierung: Ereigniszeiten mit Rate L; ein Ereignis ist eine Ankunft, ein Bedienende oder ein Scheinereignis."""
    s1, s2, s3 = s
    m1, m2, m3 = raten
    L = uniformisierungsrate(s, lam, raten)
    g1 = lam + s1 * m1
    g2 = g1 + s2 * m2
    strom = R.Strom(start)
    n1 = np.zeros(anzahl, dtype=np.int64)
    n2 = np.zeros(anzahl, dtype=np.int64)
    n3 = np.zeros(anzahl, dtype=np.int64)
    t = np.zeros(anzahl)
    stunden = np.zeros(anzahl)
    abgewiesen = np.zeros(anzahl, dtype=np.int64)
    ids = np.arange(anzahl)
    fertig_stunden = np.zeros(anzahl)
    fertig_abgewiesen = np.zeros(anzahl, dtype=np.int64)
    while ids.size:
        m = ids.size
        dt = strom.exponential(m) / L
        rest = T - t
        stunden += (n1 + n2 + n3) * np.minimum(dt, rest)
        t += dt
        gilt = t < T
        u = strom.uniform(m) * L
        an = gilt & (u < lam)
        e1 = gilt & (u >= lam) & (u < lam + np.minimum(np.minimum(n1, s1), c[1] - n2) * m1)
        e2 = gilt & (u >= g1) & (u < g1 + np.minimum(np.minimum(n2, s2), c[2] - n3) * m2)
        e3 = gilt & (u >= g2) & (u < g2 + np.minimum(n3, s3) * m3)
        voll = an & (n1 >= c[0])
        abgewiesen += voll
        n1 += (an & ~voll).astype(np.int64) - e1
        n2 += e1.astype(np.int64) - e2
        n3 += e2.astype(np.int64) - e3
        ende = ~gilt
        if ende.any():
            fertig_stunden[ids[ende]] = stunden[ende]
            fertig_abgewiesen[ids[ende]] = abgewiesen[ende]
            ids, n1, n2, n3, t, stunden, abgewiesen = (a[gilt] for a in (ids, n1, n2, n3, t, stunden, abgewiesen))
    kosten = fertig_stunden + ABWEISUNG * fertig_abgewiesen
    return kosten, fertig_abgewiesen.copy()


def simuliere_schichten(s, anzahl: int, seed: int, block_nr: int = 0, zweck: int = ZWECK_SIMULATION, **kw):
    """Wie `simuliere`, mit dem Teilstrom (seed, zweck, Verteilung, block_nr): verschiedene Blöcke sind verschiedene Schichten."""
    start = R.strom_start(seed, zweck, s[0] * 100 + s[1] * 10 + s[2], block_nr)
    return simuliere(s, anzahl, start, **kw)


def simuliere_langsam(s, start, T: float = SCHICHT, lam: float = LAMBDA, raten=RATEN, c=(C1, C2, C3)):
    """Eine einzelne Schicht als gewöhnliche Schleife, mit denselben Zufallszahlen wie `simuliere(s, 1, start)` (Gegenprobe)."""
    s1, s2, s3 = s
    L = uniformisierungsrate(s, lam, raten)
    strom = R.Strom(start)
    n = [0, 0, 0]
    t = stunden = 0.0
    abgewiesen = 0
    while True:
        dt = float(strom.exponential(1)[0]) / L
        stunden += sum(n) * min(dt, T - t)
        t += dt
        if t >= T:
            return stunden + ABWEISUNG * abgewiesen, abgewiesen
        u = float(strom.uniform(1)[0]) * L
        busy1 = min(n[0], s1, c[1] - n[1])
        busy2 = min(n[1], s2, c[2] - n[2])
        busy3 = min(n[2], s3)
        if u < lam:
            if n[0] >= c[0]:
                abgewiesen += 1
            else:
                n[0] += 1
        elif u < lam + busy1 * raten[0]:
            n[0] -= 1
            n[1] += 1
        elif lam + s1 * raten[0] <= u < lam + s1 * raten[0] + busy2 * raten[1]:
            n[1] -= 1
            n[2] += 1
        elif lam + s1 * raten[0] + s2 * raten[1] <= u < lam + s1 * raten[0] + s2 * raten[1] + busy3 * raten[2]:
            n[2] -= 1
