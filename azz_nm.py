"""Zwei zweistufige Verfahren für gemeinsame Zufallszahlen: Sphärizitätsfassung nach Nelson und Matejcik, Bonferroni-Fassung (Original dieser Demo). Größerer Ertrag ist besser.

Beide bekommen in der ersten Stufe je Variante n0 Läufe, die Läufe Nummer j aller Varianten gehören zusammen (gemeinsam gezogen). Danach bekommen **alle**
Varianten gleich viele Läufe N = max(n0, ⌈(c·S/δ)²⌉), gewählt wird das größte Gesamtmittel, Gleichstände zufällig.

* **Sphärizitätsfassung** (`sph`): Setzt voraus, dass alle Paardifferenzen gleich variabel sind (Sphärizität). S² = 2·Σ e_ij² / ((k−1)(n0−1)) aus den
  Residuen e_ij = Y_ij − Zeilenmittel − Spaltenmittel + Gesamtmittel; c = g ist das (1−α)-Quantil des Maximums von k−1 gemeinsam t-verteilten Größen mit
  (k−1)(n0−1) Freiheitsgraden und paarweiser Korrelation 1/2. Gelesen in den Tutorials von Goldsman und Nelson (1998) und Goldsman, Kim und Nelson (2005).
* **Bonferroni-Fassung** (`bonf`): S = größte Standardabweichung einer Paardifferenz in der ersten Stufe; c = t-Quantil (n0−1 Freiheitsgrade) zum Niveau
  1 − α/(k−1). **Diese Auswahlform ist für diese Demo selbst hergeleitet** (gedruckt gesehen ist die Intervallfassung nach
  Clark und Yang in einem Tutorial von Nakayama; Hong, Fan und Luo 2021, Abschnitt 3.1, nennen bei Clark und Yang 1986 das Bonferroni-Quantil). Herleitung für normale, gemeinsam gezogene Zeilen: N hängt nur an den Streuungen der ersten Stufe, die bei
  Normalverteilung unabhängig von den Mitteln sind; jeder Vergleich mit der besten irrt dann mit Wahrscheinlichkeit höchstens α/(k−1), zusammen höchstens α.

Bei k = 2 fallen beide Fassungen zusammen. Zugesagt ist die PCS ≥ 1−α, wenn die beste mindestens δ vorn liegt (gemeinsam normale Zeilen, unabhängig von
Lauf zu Lauf; bei `sph` zusätzlich Sphärizität). Eine PGS-Zusage wird hier nicht behauptet.

Nur numpy. Abhängigkeiten: azz_konstanten, azz_quellen, azz_rinott, azz_kn, azz_nsgs (t-Quantil)."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import azz_kn as KN
import azz_konstanten as K
import azz_nsgs as NS
import azz_quellen as Q
import azz_rinott as RI

FASSUNGEN = ("sph", "bonf")
_Z = np.linspace(-9.0, 9.0, 721)
_ZW = np.full(_Z.size, _Z[1] - _Z[0])
_ZW[0] = _ZW[-1] = _ZW[0] / 2.0
_ZGEWICHT = _ZW * K.phi(_Z)


def max_normal_wahrscheinlichkeit(c, k: int):
    """P(Maximum von k−1 Standardnormalen mit paarweiser Korrelation 1/2 <= c) = ∫ φ(z) Φ(√2·c + z)^(k−1) dz; c darf ein Feld sein."""
    c = np.atleast_1d(np.asarray(c, dtype=np.float64))
    return (K.Phi(math.sqrt(2.0) * c[:, None] + _Z[None, :]) ** (k - 1)) @ _ZGEWICHT


def nm_g_wahrscheinlichkeit(g: float, k: int, nu: int, knoten: int = 200) -> float:
    """P(max T_i <= g) für die k−1 gemeinsam t-verteilten Größen (T_i = Z_i / sqrt(χ²/ν), Korrelation der Z_i: 1/2)."""
    y, w = K.chi2_knoten(nu, knoten)
    return float(w @ max_normal_wahrscheinlichkeit(g * np.sqrt(y / nu), k))


@lru_cache(maxsize=256)
def nm_g(k: int, n0: int, alpha: float = 0.05) -> float:
    """Konstante g der Sphärizitätsfassung: (1−α)-Quantil mit ν = (k−1)(n0−1) Freiheitsgraden."""
    if k < 2 or n0 < 2 or not 0.0 < alpha < 0.5:
        raise ValueError(f"ungültig: k={k}, n0={n0}, alpha={alpha}")
    nu = (k - 1) * (n0 - 1)
    return K.loese_steigend(lambda g: nm_g_wahrscheinlichkeit(g, k, nu) - (1.0 - alpha), 0.0, 60.0)


def nm_bonf_t(k: int, n0: int, alpha: float = 0.05) -> float:
    """t-Quantil zum Niveau 1 − α/(k−1) mit n0 − 1 Freiheitsgraden."""
    if k < 2 or n0 < 2 or not 0.0 < alpha < 0.5:
        raise ValueError(f"ungültig: k={k}, n0={n0}, alpha={alpha}")
    return NS.t_quantil(1.0 - alpha / (k - 1), n0 - 1)


def konstante(fassung: str, k: int, n0: int, alpha: float = 0.05) -> float:
    if fassung == "sph":
        return nm_g(k, n0, alpha)
    if fassung == "bonf":
        return nm_bonf_t(k, n0, alpha)
    raise ValueError("fassung: 'sph' oder 'bonf'")


def nm_pooled_var(x):
    """Eine gemeinsame Varianz einer Paardifferenz S² = 2·Σ e² / ((k−1)(n0−1)) aus den Residuen der ersten Stufe; x hat die Form (M, k, n0)."""
    k, n0 = x.shape[-2], x.shape[-1]
    e = x - x.mean(axis=-1, keepdims=True) - x.mean(axis=-2, keepdims=True) + x.mean(axis=(-2, -1), keepdims=True)
    return 2.0 * (e * e).sum(axis=(-2, -1)) / ((k - 1) * (n0 - 1))


def nm_bonf_var(x):
    """Größte Varianz einer Paardifferenz in der ersten Stufe, max_{i<l} S²_il; x hat die Form (M, k, n0)."""
    return KN.differenz_varianzen(x).max(axis=(-2, -1))


def streuung(fassung: str, x):
    return nm_pooled_var(x) if fassung == "sph" else nm_bonf_var(x)


def nm_umfang(s2, c: float, delta: float, n0: int):
    """Läufe je Variante N = max(n0, ⌈(c·S/δ)²⌉) (dieselbe Rundung wie bei Rinott)."""
    return RI.umfang(s2, c, delta, n0)


@dataclass
class NMErgebnis:
    wahl: np.ndarray         # (M,)
    N_je: np.ndarray         # (M,)    Läufe je Variante (für alle Varianten gleich)
    N: np.ndarray            # (M, k)
    mittel: np.ndarray       # (M, k)  Gesamtmittel
    s2: np.ndarray           # (M,)    Streuungsmaß der ersten Stufe
    c: float
    fassung: str
    n0: int
    delta: float

    @property
    def laeufe(self) -> np.ndarray:
        """Läufe je Wiederholung, über alle Varianten summiert, erste Stufe mitgezählt."""
        return self.N.sum(axis=1)


def nm(quelle, M: int, k: int, delta: float, n0: int, fassung: str = "sph", alpha: float = 0.05, wdh0: int = 0, tie_seed: int = 0,
       N_max: int | None = None) -> NMErgebnis:
    """M Wiederholungen; die Wiederholung m benutzt den Schlüssel wdh0 + m, die Stückelung ändert das Ergebnis nicht."""
    if delta <= 0:
        raise ValueError("delta muss positiv sein")
    c = konstante(fassung, k, n0, alpha)
    wahl = np.empty(M, dtype=np.int64)
    N_je = np.empty(M, dtype=np.int64)
    mittel = np.empty((M, k))
    s2 = np.empty(M)
    schritt = max(1, 1_000_000 // (k * max(n0, k)))
    for a in range(0, M, schritt):
        teil = slice(a, min(a + schritt, M))
        wdh = wdh0 + np.arange(teil.start, teil.stop, dtype=np.int64)
        x = Q.block(quelle, wdh, k, 0, n0)
        v = streuung(fassung, x)
        Nm = nm_umfang(v, c, delta, n0)
        if N_max is not None and int(Nm.max()) > N_max:
            raise ValueError(f"eine Variante braucht {int(Nm.max())} Läufe, mehr als N_max = {N_max}")
        W = np.repeat(wdh, k)
        Vi = np.tile(np.arange(k, dtype=np.int64), wdh.size)
        zweite = Q.summen(quelle, W, Vi, n0, np.repeat(Nm, k)).reshape(wdh.size, k)
        gesamt = (x.sum(axis=2) + zweite) / Nm[:, None]
        wahl[teil] = RI.waehle(gesamt, RI.gleichstand_zahlen(tie_seed, wdh, k))
        N_je[teil], mittel[teil], s2[teil] = Nm, gesamt, v
    return NMErgebnis(wahl, N_je, np.repeat(N_je[:, None], k, axis=1), mittel, s2, c, fassung, n0, delta)
