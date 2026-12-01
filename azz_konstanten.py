# Kopie von auswahlzusage-demo/asz_konstanten.py; geändert ist nur der Präfix (geprüft in tests/test_kopien.py).
"""Konstanten der Auswahlverfahren ohne scipy: Normal- und Chi-Quadrat-Verteilung, Rinotts h und Bechhofers h.

* `Phi`: kubische Hermite-Interpolation einer Tabelle (Schrittweite 1/256, Fehler unter 1e-12), Tabellenwerte mit math.erf.
* `chi2_cdf`: für ganzzahlige Freiheitsgrade geschlossen (Start bei 1 oder 2 Freiheitsgraden, dann Rekursion in Zweierschritten).
* `chi2_knoten`: Gauß-Legendre-Quadratur über die Chi-Quadrat-Dichte in u = ln y. Mit 200 Knoten reicht die Genauigkeit auch bei kleinem n0 und großem k.
* `rinott_h`: löst Rinotts Doppelintegral ∫ [∫ Φ(h / √(ν(1/x + 1/y))) f_ν(x) dx]^(k−1) f_ν(y) dy = P mit ν = n0 − 1.
  Das ist nicht das Integral von Dudewicz und Dalal.
* `bechhofer_h`: (P)-Quantil des Maximums von k−1 Standardnormalen mit paarweiser Korrelation 1/2."""

import math
from functools import lru_cache

import numpy as np

_erf = np.frompyfunc(math.erf, 1, 1)

# --- Normalverteilung -------------------------------------------------------------------------------------------------------------------
_PHI_MAX = 9.0
_PHI_H = 1.0 / 256.0
_PHI_X = np.arange(-_PHI_MAX, _PHI_MAX + _PHI_H / 2, _PHI_H)
_PHI_F = 0.5 + 0.5 * np.asarray(_erf(_PHI_X / math.sqrt(2.0)), dtype=np.float64)
_PHI_D = np.exp(-0.5 * _PHI_X ** 2) / math.sqrt(2.0 * math.pi) * _PHI_H


def phi(x):
    """Dichte der Standardnormalverteilung."""
    x = np.asarray(x, dtype=np.float64)
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def Phi(x):
    """Verteilungsfunktion der Standardnormalverteilung (Tabelle mit kubischer Hermite-Interpolation; außerhalb ±9 exakt 0 bzw. 1)."""
    x = np.asarray(x, dtype=np.float64)
    pos = (np.clip(x, -_PHI_MAX, _PHI_MAX) + _PHI_MAX) / _PHI_H
    i = np.minimum(pos.astype(np.int64), _PHI_X.size - 2)
    t = pos - i
    f0, f1, d0, d1 = _PHI_F[i], _PHI_F[i + 1], _PHI_D[i], _PHI_D[i + 1]
    c2 = 3.0 * (f1 - f0) - 2.0 * d0 - d1
    c3 = 2.0 * (f0 - f1) + d0 + d1
    return f0 + t * (d0 + t * (c2 + t * c3))


# --- Chi-Quadrat -------------------------------------------------------------------------------------------------------------------------
def chi2_cdf(y, nu: int):
    """P(chi² mit nu Freiheitsgraden <= y) für ganzzahliges nu >= 1."""
    y = np.maximum(np.asarray(y, dtype=np.float64), 0.0)
    if nu % 2:
        F, m = np.asarray(_erf(np.sqrt(y / 2.0)), dtype=np.float64), 1
    else:
        F, m = -np.expm1(-y / 2.0), 2
    sicher = np.where(y > 0, y, 1.0)
    halb = np.log(sicher / 2.0)
    while m < nu:
        glied = np.exp((m / 2.0) * halb - sicher / 2.0 - math.lgamma(m / 2.0 + 1.0))
        F = F - np.where(y > 0, glied, 0.0)
        m += 2
    return np.clip(F, 0.0, 1.0)


def chi2_untergrenze(nu: int) -> float:
    """Punkt, unterhalb dessen etwa 1e-14 der Masse liegt (führendes Glied der Verteilungsfunktion bei y -> 0)."""
    return 2.0 * math.exp((math.log(1e-14) + math.lgamma(nu / 2.0 + 1.0)) * 2.0 / nu)


@lru_cache(maxsize=64)
def _leggauss(n: int):
    return np.polynomial.legendre.leggauss(n)


def chi2_knoten(nu: int, n: int = 200):
    """Knoten y und Gewichte w (Summe 1) für Erwartungswerte unter der Chi-Quadrat-Verteilung, Gauß-Legendre in u = ln y."""
    lo = chi2_untergrenze(nu)
    hi = nu + 10.0 * math.sqrt(2.0 * nu) + 60.0
    x, w = _leggauss(n)
    a, b = math.log(lo), math.log(hi)
    u = (a + b) / 2.0 + (b - a) / 2.0 * x
    y = np.exp(u)
    # Dichte in u: f(y)·y
    log_dichte = (nu / 2.0) * u - y / 2.0 - (nu / 2.0) * math.log(2.0) - math.lgamma(nu / 2.0)
    return y, w * (b - a) / 2.0 * np.exp(log_dichte)


# --- Nullstelle -------------------------------------------------------------------------------------------------------------------------
def loese_steigend(f, lo: float, hi: float, tol: float = 1e-10) -> float:
    """Nullstelle einer steigenden Funktion mit f(lo) < 0 < f(hi) (Illinois-Verfahren)."""
    a, b, fa, fb = lo, hi, f(lo), f(hi)
    if not (fa < 0.0 < fb):
        raise ValueError(f"keine Einschließung: f({lo}) = {fa}, f({hi}) = {fb}")
    seite = 0
    c = a
    for _ in range(200):
        c = (a * fb - b * fa) / (fb - fa)
        fc = f(c)
        if abs(fc) < 1e-13 or abs(b - a) < tol:
            return c
        if fc < 0.0:
            a, fa = c, fc
            if seite == -1:
                fb /= 2.0
            seite = -1
        else:
            b, fb = c, fc
            if seite == 1:
                fa /= 2.0
            seite = 1
    return c


# --- Rinott und Bechhofer ------------------------------------------------------------------------------------------------------------------
def rinott_wahrscheinlichkeit(h: float, k: int, y, w, nu: int) -> float:
    """Linke Seite von Rinotts Gleichung für gegebenes h (y, w = Quadratur aus `chi2_knoten(nu)`)."""
    wurzel = np.sqrt(nu * (1.0 / y[:, None] + 1.0 / y[None, :]))
    innen = w @ Phi(h / wurzel)            # Mittel über x, je y
    return float(w @ innen ** (k - 1))


@lru_cache(maxsize=1024)
def rinott_h(k: int, n0: int, p: float = 0.95, knoten: int = 200) -> float:
    """Rinotts Konstante h für k Varianten, n0 Läufe in der ersten Stufe und zugesagte Wahrscheinlichkeit p."""
    if k < 2 or n0 < 2 or not (1.0 / k < p < 1.0):
        raise ValueError(f"ungültig: k={k}, n0={n0}, p={p} (verlangt k >= 2, n0 >= 2, 1/k < p < 1)")
    nu = n0 - 1
    y, w = chi2_knoten(nu, knoten)

    def f(h):
        return rinott_wahrscheinlichkeit(h, k, y, w, nu) - p

    hi = 8.0
    while f(hi) < 0.0:
        hi *= 2.0
        if hi > 1e7:
            raise ValueError(f"keine Lösung für k={k}, n0={n0}")
    return loese_steigend(f, 0.0, hi)


def bechhofer_wahrscheinlichkeit(h: float, k: int) -> float:
    """P(Maximum von k−1 Standardnormalen mit Korrelation 1/2 <= h) = ∫ φ(z) Φ(√2·h + z)^(k−1) dz."""
    z = np.linspace(-9.0, 9.0, 1441)
    gewicht = np.full(z.size, z[1] - z[0])
    gewicht[0] = gewicht[-1] = gewicht[0] / 2.0
    return float(np.sum(gewicht * phi(z) * Phi(math.sqrt(2.0) * h + z) ** (k - 1)))


@lru_cache(maxsize=256)
def bechhofer_h(k: int, p: float = 0.95) -> float:
    """Bechhofers Konstante (gemeinsame bekannte Varianz)."""
    if k < 2 or not (1.0 / k < p < 1.0):
        raise ValueError(f"ungültig: k={k}, p={p}")
    return loese_steigend(lambda h: bechhofer_wahrscheinlichkeit(h, k) - p, -4.0, 14.0)
