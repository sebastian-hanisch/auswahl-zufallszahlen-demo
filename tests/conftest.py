"""Gemeinsame Fixtures und die Handbeispiele zum Nachrechnen.

A: Grundgleichung Var(X − Y). B: drei Lkw, „je Zweck“ gegen „je Lkw“ (in azz_beispiele). C: dieselben fünf Werte, zwei Paarungen (KN, Rinott, NSGS).
D: Sphärizität an drei Varianten."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# --- C: Kosten; die Verfahren rechnen mit Y = −Kosten ----------------------------------------------------------------------------------------
A_KOSTEN = [10, 14, 8, 20, 13]
B_GEPAART = [12, 17, 9, 23, 14]
B_VERMISCHT = [12, 23, 17, 14, 9]

# --- D: Kovarianzmatrix dreier Varianten ---------------------------------------------------------------------------------------------------------
SIGMA_D = np.array([[4.0, 3.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 4.0]])


class FeldQuelle:
    """Beobachtung j der Variante i in der Wiederholung m ist feld[m, i, j] (Form (M, k, J))."""

    def __init__(self, feld):
        self.feld = np.asarray(feld, dtype=np.float64)

    def starts(self, wdh, var):
        wdh, var = np.broadcast_arrays(np.asarray(wdh), np.asarray(var))
        return np.zeros(wdh.shape, dtype=np.uint64)

    def aus_start(self, start, var, j, wdh=None):
        wdh, var, j = np.broadcast_arrays(np.asarray(wdh), np.asarray(var), np.asarray(j))
        assert j.max() < self.feld.shape[2], "Quelle über ihr Ende hinaus gelesen"
        return self.feld[wdh, var, j]


def mit_kovarianz(sigma, n: int, seed: int = 1):
    """n Zeilen mit exakt der Stichprobenkovarianz `sigma` (ddof = 1)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, sigma.shape[0]))
    z -= z.mean(axis=0)
    q, _ = np.linalg.qr(z)
    return q * np.sqrt(n - 1) @ np.linalg.cholesky(sigma).T


@pytest.fixture
def feld_quelle():
    return FeldQuelle
