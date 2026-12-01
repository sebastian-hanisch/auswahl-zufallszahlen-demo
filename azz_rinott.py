# Kopie von auswahlzusage-demo/asz_rinott.py; geändert ist nur der Präfix (geprüft in tests/test_kopien.py).
"""Rinotts zweistufiges Verfahren (größerer Ertrag ist besser), vektorisiert über M unabhängige Wiederholungen der ganzen Auswahl.

1. n0 Läufe je Variante, Stichprobenvarianz S_i².
2. N_i = max(n0, ⌈(h·S_i/δ)²⌉) mit Rinotts h (azz_konstanten.rinott_h).
3. N_i − n0 weitere Läufe, gewählt wird die Variante mit dem größten gewöhnlichen Gesamtmittel; Gleichstände zufällig.

Voraussetzungen der Zusage: je Variante unabhängige, normalverteilte Läufe, Varianten voneinander unabhängig, ohne Aussieben."""

from dataclasses import dataclass

import numpy as np

import azz_konstanten as K
import azz_quellen as Q
import azz_rng as R

ZWECK_GLEICHSTAND = 91


@dataclass
class RinottErgebnis:
    wahl: np.ndarray        # (M,)    gewählte Variante
    N: np.ndarray           # (M, k)  Läufe je Variante, erste Stufe mitgezählt
    mittel: np.ndarray      # (M, k)  Gesamtmittel
    mittel1: np.ndarray     # (M, k)  Mittel der ersten Stufe
    s2: np.ndarray          # (M, k)  Stichprobenvarianz der ersten Stufe (ddof = 1)
    h: float
    n0: int
    delta: float

    @property
    def laeufe(self) -> np.ndarray:
        """Läufe je Wiederholung, über alle Varianten summiert, erste Stufe mitgezählt."""
        return self.N.sum(axis=1)


def kennwerte(x):
    """Erste Stufe: Mittel und Stichprobenvarianz (ddof = 1) je Zelle; x hat die Form (..., n0)."""
    n0 = x.shape[-1]
    if n0 < 2:
        raise ValueError("n0 muss mindestens 2 sein")
    m = x.mean(axis=-1)
    s2 = ((x - m[..., None]) ** 2).sum(axis=-1) / (n0 - 1)
    return m, s2


def umfang(s2, h: float, delta: float, n0: int):
    """N_i = max(n0, ⌈h²·S_i²/δ²⌉). Eine kleine relative Toleranz verhindert, dass Rundungsrauschen einen ganzzahligen Wert aufrundet."""
    if delta <= 0:
        raise ValueError("delta muss positiv sein")
    roh = (h * h) * np.asarray(s2, dtype=np.float64) / (delta * delta)
    return np.maximum(n0, np.ceil(roh * (1.0 - 1e-12))).astype(np.int64)


def waehle(bewertung, u, gueltig=None):
    """Index des größten Werts je Zeile; unter exakt gleichen Werten entscheidet die Zufallszahl u (gleiche Form wie `bewertung`)."""
    s = np.asarray(bewertung, dtype=np.float64)
    if gueltig is not None:
        s = np.where(gueltig, s, -np.inf)
    beste = s == s.max(axis=-1, keepdims=True)
    return np.argmax(np.where(beste, u, -1.0), axis=-1)


def gleichstand_zahlen(seed: int, wdh, k: int):
    """Zufallszahlen für den Gleichstand, Form (len(wdh), k)."""
    wdh = np.asarray(wdh, dtype=np.int64)
    start = R.strom_start(seed, ZWECK_GLEICHSTAND, wdh[:, None], np.arange(k, dtype=np.int64)[None, :])
    return R.uniform_bei(start, 0)


def _stuecke(M: int, k: int, n0: int, grenze: int = 1_000_000):
    schritt = max(1, grenze // (k * n0))
    for a in range(0, M, schritt):
        yield slice(a, min(a + schritt, M))


def rinott(quelle, M: int, k: int, delta: float, n0: int, alpha: float = 0.05, h: float | None = None,
           wdh0: int = 0, tie_seed: int = 0, N_max: int | None = None) -> RinottErgebnis:
    """M Wiederholungen von Rinotts Verfahren mit den Beobachtungen aus `quelle` (siehe azz_quellen). Die Wiederholung m benutzt den Schlüssel wdh0 + m.

    N_max (optional) bricht mit ValueError ab, statt unbemerkt sehr viele Läufe zu ziehen."""
    h = K.rinott_h(k, n0, 1.0 - alpha) if h is None else float(h)
    wahl = np.empty(M, dtype=np.int64)
    N = np.empty((M, k), dtype=np.int64)
    mittel = np.empty((M, k))
    mittel1 = np.empty((M, k))
    s2 = np.empty((M, k))
    for teil in _stuecke(M, k, n0):
        wdh = wdh0 + np.arange(teil.start, teil.stop, dtype=np.int64)
        x = Q.block(quelle, wdh, k, 0, n0)
        m1, v = kennwerte(x)
        Nm = umfang(v, h, delta, n0)
        if N_max is not None and int(Nm.max()) > N_max:
            raise ValueError(f"Variante braucht {int(Nm.max())} Läufe, mehr als N_max = {N_max}")
        W = np.repeat(wdh, k)
        V = np.tile(np.arange(k, dtype=np.int64), wdh.size)
        zweite = Q.summen(quelle, W, V, n0, Nm.ravel()).reshape(wdh.size, k)
        gesamt = (m1 * n0 + zweite) / Nm
        wahl[teil] = waehle(gesamt, gleichstand_zahlen(tie_seed, wdh, k))
        N[teil], mittel[teil], mittel1[teil], s2[teil] = Nm, gesamt, m1, v
    return RinottErgebnis(wahl, N, mittel, mittel1, s2, h, n0, delta)


def pruefe_ergebnis(e: RinottErgebnis) -> list[str]:
    """Unabhängige Prüfung der Regeln an einem Ergebnis; leere Liste = in Ordnung."""
    fehler = []
    if np.any(e.N < e.n0):
        fehler.append("eine Variante hat weniger als n0 Läufe")
    soll = np.maximum(e.n0, np.ceil((e.h ** 2 * e.s2 / e.delta ** 2) * (1 - 1e-12))).astype(np.int64)
    if np.any(e.N != soll):
        fehler.append("N_i passt nicht zu S_i², h und δ")
    gewaehlt = e.mittel[np.arange(e.wahl.size), e.wahl]
    if np.any(gewaehlt < e.mittel.max(axis=1) - 0.0):
        fehler.append("die gewählte Variante hat nicht das größte Gesamtmittel")
    return fehler
