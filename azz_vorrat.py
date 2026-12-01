"""Eingefrorener Vorrat gekoppelter Schichten (Regel „je Zweck“) und die zwei Arten, daraus zu ziehen.

`data/azz_vorrat.npz`: 20 000 Schichten × 15 Verteilungen (Kosten, float32). **Eine Zeile ist eine Schicht, in der alle 15 Verteilungen dieselben Ströme
benutzen.** Beim Laden wird jede Spalte **auf die exakte Wahrheit verschoben** (Form, Streuung und Korrelation bleiben, der Spaltenmittelwert wird exakt):
Ohne Verschiebung läge der Zufallsfehler eines Spaltenmittels in der Größenordnung des Abstands der zwei besten Verteilungen (0,111).

Ziehen mit Zurücklegen:
* **gemeinsam:** Lauf j zieht **eine** Zeile für alle Verteilungen (Korrelation wie im Vorrat),
* **unabhängig:** jede Verteilung zieht einen eigenen Zeilenindex aus demselben Vorrat (gleiche Randverteilungen, keine Korrelation).

Erzeugt von `tools/azz_make_pool.py` (`--check`). Die Schichten kommen aus `azz_synchron` mit dem Zufalls-Seed VORRAT_SEED; Zeile r ist die Schicht mit der
Nummer r. Die live frisch simulierte Gegenprobe (`azz_frisch`) hat einen eigenen Schlüsselraum und liefert auch mit demselben Seed andere Schichten."""

import hashlib
from pathlib import Path

import numpy as np

import azz_quellen as Q
import azz_synchron as S
import azz_vehikel as V

DATEI = Path(__file__).resolve().parent / "data" / "azz_vorrat.npz"
ZEILEN = 20_000
BLOCK = 2_000
VORRAT_SEED = 30


def verteilungen():
    """Die 15 Verteilungen mit mindestens zwei Arbeitskräften je Stufe, in fester Reihenfolge."""
    return V.verteilungen(15)


def erzeuge_zeilen(von: int, bis: int, modus: str = "je_zweck", seed: int = VORRAT_SEED) -> np.ndarray:
    """Kosten der Schichten mit den Nummern von..bis−1 aller 15 Verteilungen, Form (bis − von, 15)."""
    return S.simuliere(np.arange(von, bis), verteilungen(), seed, modus)["kosten"]


def verschiebe_auf_wahrheit(kosten, wahrheit):
    """Spalten so verschieben, dass ihr Mittelwert der exakten Wahrheit entspricht. Gibt (verschobene Werte, Verschiebung je Spalte) zurück."""
    kosten = np.asarray(kosten, dtype=np.float64)
    verschiebung = np.asarray(wahrheit, dtype=np.float64) - kosten.mean(axis=0)
    return kosten + verschiebung, verschiebung


def pruefsumme(roh) -> str:
    return hashlib.sha256(np.ascontiguousarray(roh, dtype=np.float32).tobytes()).hexdigest()


class Vorrat:
    """Geladener Vorrat. `kosten` hat die Form (Zeilen, 15) in der Reihenfolge von `verteilungen()`."""

    def __init__(self, roh, wahrheit, verschieben: bool = True):
        self.verteilungen = verteilungen()
        self.namen = [V.name(s) for s in self.verteilungen]
        self.wahrheit = np.asarray(wahrheit, dtype=np.float64)          # exakte erwartete Kosten
        if verschieben:
            self.kosten, self.verschiebung = verschiebe_auf_wahrheit(roh, self.wahrheit)
        else:
            self.kosten = np.asarray(roh, dtype=np.float64)
            self.verschiebung = np.zeros(self.wahrheit.size)
        self.k = len(self.verteilungen)

    def index(self, verteilung) -> int:
        return self.verteilungen.index(tuple(verteilung))

    def ertrag(self):
        """Erträge (Zeilen, 15), größer ist besser."""
        return V.ertrag(self.kosten)

    def wahrheit_ertrag(self):
        return V.ertrag(self.wahrheit)


def ziehquelle(ertrag, seed: int, gemeinsam: bool):
    """Beobachtungsquelle aus einem Vorrat von Erträgen: `gemeinsam=True` zieht je Lauf eine Zeile für alle Varianten, sonst je Variante eine eigene."""
    return Q.VorratQuelle(ertrag, seed, gemeinsam=gemeinsam)


def lade(pfad=DATEI, roh: bool = False) -> Vorrat:
    with np.load(pfad) as d:
        return Vorrat(d["kosten"], d["wahrheit"], verschieben=not roh)


# --- Kennzahlen der Kopplung --------------------------------------------------------------------------------------------------------------------

def paar_korrelationen(kosten) -> np.ndarray:
    """Die Korrelationen aller Spaltenpaare (i < l)."""
    c = np.corrcoef(np.asarray(kosten, dtype=np.float64).T)
    return c[np.triu_indices(c.shape[0], 1)]


def differenz_varianz_matrix(kosten) -> np.ndarray:
    """Var(Spalte i − Spalte l) für alle Paare (Stichprobenvarianz, ddof = 1)."""
    c = np.cov(np.asarray(kosten, dtype=np.float64).T, ddof=1)
    d = np.diag(c)
    return np.maximum(d[:, None] + d[None, :] - 2.0 * c, 0.0)


def greenhouse_geisser(kovarianz) -> float:
    """Greenhouse-Geisser-ε = Spur(M)² / ((k−1)·Spur(M²)) mit M = P Σ P und der Zentrierung P = I − J/k; 1 bei Sphärizität, mindestens 1/(k−1)."""
    s = np.asarray(kovarianz, dtype=np.float64)
    k = s.shape[0]
    p = np.eye(k) - np.ones((k, k)) / k
    m = p @ s @ p
    return float(np.trace(m) ** 2 / ((k - 1) * np.trace(m @ m)))
