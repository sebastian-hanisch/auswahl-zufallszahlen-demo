# Kopie von auswahlzusage-demo/asz_rng.py; geändert ist nur der Präfix (geprüft in tests/test_kopien.py).
"""Zufall: SplitMix64, skalar (Vorlage) und als vektorisierte numpy-Fassung mit derselben Ganzzahlfolge.

Der obere Teil ist eine wörtliche Kopie von `sebastianhanisch-website/tools/templates/rng_splitmix64_exact.py` (Kopier-Test in
tests/test_kopien.py). Der untere Teil gibt dieselben Ausgaben als Blöcke: Die j-te Ausgabe (ab 0) eines SplitMix64 mit Startzustand s ist
mix(s + (j+1)·G) mod 2^64; sie lässt sich deshalb ohne Schleife und in beliebiger Reihenfolge berechnen.

Ströme werden über Schlüssel getrennt: `strom_start(seed, *schluessel)` leitet aus dem Zufalls-Seed und ganzzahligen Schlüsseln (etwa
Zweck, Wiederholung, Variante) einen Startzustand ab. Beobachtung j einer Zelle ist damit eine feste Funktion von (seed, Schlüssel, j):
gleiche Schlüssel liefern in jedem Verfahren dieselben Beobachtungen."""

import decimal
import math

import numpy as np

MASK = (1 << 64) - 1

# Plattformfest: `math.log` und `math.cos` kommen aus der C-Bibliothek des Systems (Windows: MSVC, Linux: glibc) und weichen in einzelnen Fällen in der
# letzten Binärstelle voneinander ab (gemessen: 139 von 5.000 Normalzahlen). Das kippt später Gleichstände von Plänen und Tauschentscheidungen und
# lässt eine „neu gerechnete“ Messreihe unter Linux von der unter Windows abweichen. Darum rechnen die beiden Funktionen hier mit `decimal`
# (reine Ganzzahlarithmetik, auf jeder Plattform dieselben Bits) und runden einmal auf double. `math.sqrt` ist nach IEEE 754 exakt gerundet und darf bleiben.
_CTX = decimal.Context(prec=45)


def exact_log(x: float) -> float:
    """Natürlicher Logarithmus, für x > 0, auf jeder Plattform bitgleich (praktisch auf das nächste double gerundet)."""
    return float(_CTX.ln(decimal.Decimal(x)))


def exact_cos(x: float) -> float:
    """Kosinus für |x| bis etwa 10, auf jeder Plattform bitgleich (Taylorreihe in 45 Stellen, dann einmal auf double gerundet)."""
    d = decimal.Decimal(x)
    x2 = _CTX.multiply(d, d)
    term = decimal.Decimal(1)
    total = decimal.Decimal(1)
    k = 0
    limit = decimal.Decimal(10) ** -48
    while True:
        k += 2
        term = _CTX.divide(_CTX.multiply(term, x2), k * (k - 1))
        total = _CTX.subtract(total, term) if (k // 2) % 2 == 1 else _CTX.add(total, term)
        if term < limit:
            break
    return float(total)


class SplitMix64:
    def __init__(self, seed: int):
        self.state = seed & MASK

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def random(self) -> float:
        """Gleichverteilt in [0, 1) mit 53 Bit."""
        return (self.next_u64() >> 11) / float(1 << 53)

    def below(self, n: int) -> int:
        """Ganzzahl in 0..n-1 (Rest der Division; der Fehler 2^-64 · n ist hier ohne Belang)."""
        return self.next_u64() % n

    def shuffle(self, items: list) -> None:
        for i in range(len(items) - 1, 0, -1):
            j = self.below(i + 1)
            items[i], items[j] = items[j], items[i]

    def expovariate(self, mean: float) -> float:
        """Exponentialverteilt mit dem Mittel `mean` (Inversionsverfahren, 1 - u liegt in (0, 1])."""
        return -mean * exact_log(1.0 - self.random())

    def normal(self) -> float:
        """Standardnormalverteilt (Box-Muller)."""
        u1 = max(self.random(), 1e-12)
        u2 = self.random()
        return math.sqrt(-2.0 * exact_log(u1)) * exact_cos(2.0 * math.pi * u2)

    def choice(self, probs) -> int:
        """Index nach den Wahrscheinlichkeiten `probs` (Summe 1)."""
        u = self.random()
        acc = 0.0
        for i, p in enumerate(probs):
            acc += p
            if u < acc:
                return i
        return len(probs) - 1


# --- vektorisierte Fassung (gleiche Ganzzahlfolge) --------------------------------------------------------------------------------------

_G = np.uint64(0x9E3779B97F4A7C15)
_A = np.uint64(0xBF58476D1CE4E5B9)
_B = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = (np.uint64(v) for v in (30, 27, 31, 11))
_ZWEI_HOCH_MINUS_53 = 2.0 ** -53


def mix64(z: np.ndarray) -> np.ndarray:
    """Die Ausgabefunktion von SplitMix64 auf einem uint64-Feld (Rechnung modulo 2^64)."""
    z = (z ^ (z >> _S30)) * _A
    z = (z ^ (z >> _S27)) * _B
    return z ^ (z >> _S31)


def _u64(x) -> np.ndarray:
    """Ganzzahlen (auch negative und große Python-Zahlen) als uint64-Feld modulo 2^64."""
    if isinstance(x, (int, np.integer)):
        return np.array(int(x) & MASK, dtype=np.uint64)
    a = np.asarray(x)
    return a.astype(np.uint64)


def strom_start(seed, *schluessel) -> np.ndarray:
    """Startzustand eines Teilstroms aus Zufalls-Seed und ganzzahligen Schlüsseln (Felder werden gebroadcastet).

    Kette: z = mix(seed + G); je Schlüssel z = mix(z + (Schlüssel + 1)·G). Das Ergebnis ist ein Startzustand für `SplitMix64`."""
    with np.errstate(over="ignore"):
        z = mix64(_u64(seed) + _G)
        for key in schluessel:
            z = mix64(z + (_u64(key) + np.uint64(1)) * _G)
    return z


def u64_bei(start, j) -> np.ndarray:
    """Die j-te Ausgabe (ab 0) von `SplitMix64(start)`; `start` und `j` werden gebroadcastet."""
    with np.errstate(over="ignore"):
        return mix64(_u64(start) + (_u64(j) + np.uint64(1)) * _G)


def uniform_bei(start, j) -> np.ndarray:
    """Gleichverteilt in [0, 1), bitgleich zu `SplitMix64.random()` an Position j."""
    return (u64_bei(start, j) >> _S11).astype(np.float64) * _ZWEI_HOCH_MINUS_53


def ganzzahl_bei(start, j, n: int) -> np.ndarray:
    """Ganzzahl in 0..n-1, bitgleich zu `SplitMix64.below(n)` an Position j."""
    return (u64_bei(start, j) % np.uint64(n)).astype(np.int64)


def normal_bei(start, j) -> np.ndarray:
    """Standardnormalverteilt (Box-Muller) aus den Ausgaben 2j und 2j+1: dieselbe Folge wie aufeinanderfolgende `SplitMix64.normal()`.
    Rechnet mit numpy-Logarithmus und -Kosinus; die letzte Binärstelle kann zwischen Plattformen abweichen (Tests deshalb mit Toleranz)."""
    j = _u64(j)
    with np.errstate(over="ignore"):
        zwei_j = j * np.uint64(2)
        u1 = np.maximum(uniform_bei(start, zwei_j), 1e-12)
        u2 = uniform_bei(start, zwei_j + np.uint64(1))
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)


class Strom:
    """Fortlaufender Strom: gibt Blöcke aus und rückt den Zeiger weiter, wie eine Folge einzelner `SplitMix64`-Aufrufe ab `start`."""

    def __init__(self, start):
        self.start = np.uint64(int(start) & MASK)
        self.position = 0

    def _naechste(self, anzahl: int) -> np.ndarray:
        j = np.arange(self.position, self.position + anzahl, dtype=np.uint64)
        self.position += anzahl
        return j

    def u64(self, anzahl: int) -> np.ndarray:
        return u64_bei(self.start, self._naechste(anzahl))

    def uniform(self, anzahl: int) -> np.ndarray:
        return uniform_bei(self.start, self._naechste(anzahl))

    def exponential(self, anzahl: int) -> np.ndarray:
        """Exponentialverteilt mit Mittel 1 (Inversionsverfahren)."""
        return -np.log1p(-self.uniform(anzahl))

    def normal(self, anzahl: int) -> np.ndarray:
        j = self._naechste(2 * anzahl)[0::2]
        u1 = np.maximum(uniform_bei(self.start, j), 1e-12)
        u2 = uniform_bei(self.start, j + np.uint64(1))
        return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)
