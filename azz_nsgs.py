# Kopie von aussieben-demo/sie_nsgs.py; geändert ist nur der Präfix (geprüft in tests/test_kopien.py).
"""NSGS (Nelson, Swann, Goldsman, Song): einmal aussieben, dann eine Rinott-Stufe für die Verbliebenen. Größerer Ertrag ist besser, vektorisiert über M
Wiederholungen. Dies ist das Original; andere Demos kopieren die Datei.

Regel in der Fassung von Kim/Nelson, WSC 2007:
1. α = α0 + α1, Standard α0 = α1 = α/2. t = (1 − α0)^(1/(k−1))-Quantil der t-Verteilung mit n0 − 1 Freiheitsgraden;
   h = Rinotts Konstante für k, n0 und die Wahrscheinlichkeit 1 − α1 (k ist die ursprüngliche Zahl der Varianten).
2. n0 Läufe je Variante: Mittel X̄_i und Stichprobenvarianz S_i².
3. Einmal aussieben: i bleibt, wenn X̄_i ≥ X̄_l − max(W_il − δ, 0) für alle l ≠ i, mit W_il = t·sqrt((S_i² + S_l²)/n0).
4. Bleibt genau eine, ist sie gewählt. Sonst bekommt jede Verbliebene insgesamt N_i = max(n0, ⌈h²·S_i²/δ²⌉) Läufe; gewählt wird das größte Gesamtmittel
   unter den Verbliebenen, Gleichstände zufällig.

Zugesagt ist die PCS ≥ 1−α, wenn die beste mindestens δ vorn liegt (je Variante unabhängige, normalverteilte Läufe, Varianten voneinander unabhängig; keine
gemeinsamen Zufallszahlen). Eine Zusage der guten Wahl (PGS) gibt es hier nicht.

Nur numpy. Abhängigkeiten: azz_konstanten, azz_quellen, azz_rinott."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import azz_konstanten as K
import azz_quellen as Q
import azz_rinott as RI

STUECK_FELD = 2_000_000        # höchstens so viele Einträge je Rechenblock (erste Stufe bzw. Paarmatrix)


# --- t-Verteilung ---------------------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _leggauss(n: int):
    return np.polynomial.legendre.leggauss(n)


def t_cdf(t: float, nu: int, knoten: int = 200) -> float:
    """Verteilungsfunktion der t-Verteilung mit nu Freiheitsgraden. Mit t = sqrt(nu)·tan(θ) ist die Dichte in θ gleich c·cos(θ)^(nu−1),
    das Integral läuft also über ein endliches Intervall (Gauß-Legendre)."""
    if nu < 1:
        raise ValueError("nu muss mindestens 1 sein")
    c = math.exp(math.lgamma((nu + 1) / 2.0) - math.lgamma(nu / 2.0)) / math.sqrt(math.pi)
    theta = math.atan(abs(t) / math.sqrt(nu))
    x, w = _leggauss(knoten)
    th = theta / 2.0 * (x + 1.0)
    flaeche = c * theta / 2.0 * float(w @ np.cos(th) ** (nu - 1))
    return 0.5 + math.copysign(flaeche, t)


@lru_cache(maxsize=512)
def t_quantil(p: float, nu: int) -> float:
    """Quantil der t-Verteilung für 0,5 <= p < 1."""
    if not 0.5 <= p < 1.0:
        raise ValueError("t_quantil verlangt 0,5 <= p < 1")
    if p == 0.5:
        return 0.0
    hi = 4.0
    while t_cdf(hi, nu) < p:
        hi *= 2.0
        if hi > 1e12:
            raise ValueError(f"kein Quantil für p={p}, nu={nu}")
    return K.loese_steigend(lambda t: t_cdf(t, nu) - p, 0.0, hi)


def nsgs_t(k: int, n0: int, alpha0: float) -> float:
    """t zum Niveau (1 − α0)^(1/(k−1)) mit n0 − 1 Freiheitsgraden."""
    if k < 2 or n0 < 2 or not 0.0 < alpha0 < 0.5:
        raise ValueError(f"ungültig: k={k}, n0={n0}, alpha0={alpha0}")
    return t_quantil((1.0 - alpha0) ** (1.0 / (k - 1)), n0 - 1)


# --- Einheiten --------------------------------------------------------------------------------------------------------------------------------

def nsgs_weiten(s2, n0: int, t: float):
    """W_il = t·sqrt((S_i² + S_l²)/n0) für alle Paare; s2 hat die Form (..., k), das Ergebnis (..., k, k)."""
    s2 = np.asarray(s2, dtype=np.float64)
    return t * np.sqrt((s2[..., :, None] + s2[..., None, :]) / n0)


def nsgs_streiche(mittel, s2, n0: int, t: float, delta: float, positivteil: bool = True):
    """Die einmalige Siebregel. Rückgabe: bool-Maske (..., k) der Varianten, die bleiben: i bleibt, wenn X̄_i ≥ X̄_l − (W_il − δ)⁺ für alle l ≠ i.

    `positivteil=False` lässt das (·)⁺ weg (nur für die Gegenprobe im Test: dann kann auch die vorn liegende Variante ausscheiden)."""
    m = np.asarray(mittel, dtype=np.float64)
    spiel = nsgs_weiten(s2, n0, t) - delta
    if positivteil:
        spiel = np.maximum(spiel, 0.0)
    k = m.shape[-1]
    raus = m[..., :, None] < m[..., None, :] - spiel          # [..., i, l]: l streicht i
    raus = raus & ~np.eye(k, dtype=bool)
    return ~raus.any(axis=-1)


def nsgs_umfang(s2, bleibt, h: float, delta: float, n0: int):
    """Läufe je Variante: Verbliebene bekommen den Rinott-Umfang mit h, wenn mindestens zwei geblieben sind; alle übrigen behalten n0."""
    mehrere = bleibt.sum(axis=-1, keepdims=True) > 1
    return np.where(bleibt & mehrere, RI.umfang(s2, h, delta, n0), n0).astype(np.int64)


# --- Verfahren --------------------------------------------------------------------------------------------------------------------------------

@dataclass
class NSGSErgebnis:
    wahl: np.ndarray        # (M,)     gewählte Variante
    N: np.ndarray           # (M, k)   Läufe je Variante, erste Stufe mitgezählt
    bleibt: np.ndarray      # (M, k)   True: nach der ersten Stufe nicht gestrichen
    mittel: np.ndarray      # (M, k)   Mittel aus allen eigenen Läufen
    mittel1: np.ndarray     # (M, k)   Mittel der ersten Stufe
    s2: np.ndarray          # (M, k)   Stichprobenvarianz der ersten Stufe (ddof = 1)
    t: float
    h: float
    n0: int
    delta: float
    alpha: float
    alpha0: float

    @property
    def laeufe(self) -> np.ndarray:
        """Läufe je Wiederholung, über alle Varianten summiert, erste Stufe mitgezählt."""
        return self.N.sum(axis=1)

    @property
    def verblieben(self) -> np.ndarray:
        """Zahl der nach der ersten Stufe verbliebenen Varianten je Wiederholung."""
        return self.bleibt.sum(axis=1)


def konstanten(k: int, n0: int, alpha: float = 0.05, alpha0: float | None = None):
    """(t, h, α0) zur Aufteilung α = α0 + α1; Standard α0 = α/2."""
    a0 = alpha / 2.0 if alpha0 is None else float(alpha0)
    if not 0.0 < a0 < alpha:
        raise ValueError("alpha0 muss zwischen 0 und alpha liegen")
    return nsgs_t(k, n0, a0), K.rinott_h(k, n0, 1.0 - (alpha - a0)), a0


def _stuecke(M: int, k: int, n0: int, grenze: int = STUECK_FELD):
    schritt = max(1, grenze // (k * max(n0, k)))
    for a in range(0, M, schritt):
        yield slice(a, min(a + schritt, M))


def nsgs(quelle, M: int, k: int, delta: float, n0: int, alpha: float = 0.05, alpha0: float | None = None, t: float | None = None,
         h: float | None = None, wdh0: int = 0, tie_seed: int = 0, N_max: int | None = None) -> NSGSErgebnis:
    """M Wiederholungen von NSGS mit den Beobachtungen aus `quelle` (siehe azz_quellen). Die Wiederholung m benutzt den Schlüssel wdh0 + m;
    die Stückelung ändert das Ergebnis nicht. t und h lassen sich für Handrechnungen vorgeben.

    N_max (optional) bricht mit ValueError ab, statt unbemerkt sehr viele Läufe zu ziehen."""
    if delta <= 0:
        raise ValueError("delta muss positiv sein")
    tk, hk, a0 = konstanten(k, n0, alpha, alpha0)
    t = tk if t is None else float(t)
    h = hk if h is None else float(h)
    wahl = np.empty(M, dtype=np.int64)
    N = np.empty((M, k), dtype=np.int64)
    bleibt = np.empty((M, k), dtype=bool)
    mittel, mittel1, s2 = np.empty((M, k)), np.empty((M, k)), np.empty((M, k))
    for teil in _stuecke(M, k, n0):
        wdh = wdh0 + np.arange(teil.start, teil.stop, dtype=np.int64)
        x = Q.block(quelle, wdh, k, 0, n0)
        m1, v = RI.kennwerte(x)
        I = nsgs_streiche(m1, v, n0, t, delta)
        Nm = nsgs_umfang(v, I, h, delta, n0)
        if N_max is not None and int(Nm.max()) > N_max:
            raise ValueError(f"Variante braucht {int(Nm.max())} Läufe, mehr als N_max = {N_max}")
        W = np.repeat(wdh, k)
        V = np.tile(np.arange(k, dtype=np.int64), wdh.size)
        zweite = Q.summen(quelle, W, V, n0, Nm.ravel()).reshape(wdh.size, k)
        gesamt = (m1 * n0 + zweite) / Nm
        wahl[teil] = RI.waehle(gesamt, RI.gleichstand_zahlen(tie_seed, wdh, k), gueltig=I)
        N[teil], bleibt[teil], mittel[teil], mittel1[teil], s2[teil] = Nm, I, gesamt, m1, v
    return NSGSErgebnis(wahl, N, bleibt, mittel, mittel1, s2, t, h, n0, delta, alpha, a0)


def pruefe_ergebnis(e: NSGSErgebnis) -> list[str]:
    """Unabhängige Prüfung der Regeln an einem Ergebnis (Siebregel hier als Schleife); leere Liste = in Ordnung."""
    fehler = []
    M, k = e.N.shape
    for m in range(M):
        soll = [all(e.mittel1[m, i] >= e.mittel1[m, l] - max(e.t * math.sqrt((e.s2[m, i] + e.s2[m, l]) / e.n0) - e.delta, 0.0)
                    for l in range(k) if l != i) for i in range(k)]
        if soll != e.bleibt[m].tolist():
            fehler.append("die Menge der Verbliebenen folgt nicht aus der Siebregel")
        mehrere = sum(soll) > 1
        for i in range(k):
            n_soll = max(e.n0, math.ceil(e.h ** 2 * e.s2[m, i] / e.delta ** 2 * (1 - 1e-12))) if (soll[i] and mehrere) else e.n0
            if int(e.N[m, i]) != n_soll:
                fehler.append("N_i passt nicht zu S_i², h, δ und der Siebregel")
        w = int(e.wahl[m])
        if not e.bleibt[m, w] or e.mittel[m, w] < max(e.mittel[m, i] for i in range(k) if e.bleibt[m, i]):
            fehler.append("gewählt ist nicht das größte Gesamtmittel unter den Verbliebenen")
        if fehler:
            break
    return fehler
