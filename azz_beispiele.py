"""Das Beispiel mit drei Lkw zum Nachrechnen: „je Zweck“ gegen „je Lkw“, gerechnet mit demselben Ereigniskern wie die Simulation.

Zwei Stufen (Einfahrt, Rampe) ohne Platzgrenze, Ankünfte in Minute 0, 1 und 2. Zahlenfolge der Einfahrt 10, 2, 3, der Rampe 5, 1, 4 (Minuten). In
Variante A arbeitet an der Einfahrt eine Kraft, in B zwei; an der Rampe je eine. „Je Zweck“: die k-te begonnene Bedienung einer Stufe dauert so lange wie die
k-te Zahl dieser Stufe. „Je Lkw“: der j-te Lkw bekommt auf jeder Stufe die j-te Zahl."""

import numpy as np

import azz_synchron as S

ANKUNFT = (0, 1, 2)
EINFAHRT = (10, 2, 3)
RAMPE = (5, 1, 4)
VARIANTEN = {"A": (1, 1), "B": (2, 1)}
_NIE = 1000.0                      # eine vierte Ankunft gibt es nicht


class FesteZahlen:
    """Zahlenquelle mit festen Tabellen je Zweck (statt Zufall)."""

    def __init__(self, tabellen: dict):
        self.tabellen = {z: np.asarray(v, dtype=np.float64) for z, v in tabellen.items()}

    def __call__(self, sim, zweck, index):
        sim = np.asarray(sim)
        zweck = np.broadcast_to(zweck, sim.shape)
        index = np.broadcast_to(index, sim.shape)
        return np.array([self.tabellen[int(z)][int(i)] for z, i in zip(zweck, index)])


def zwischenankuenfte():
    zeiten = np.diff(np.concatenate([[0], ANKUNFT]))
    return list(zeiten) + [_NIE]


def rechne(variante: str, regel: str) -> dict:
    """Austrittszeiten je Lkw (Minuten) und Summe der Lkw-Minuten. regel: 'je_zweck' oder 'je_lkw'."""
    zahlen = FesteZahlen({S.ANKUNFT: zwischenankuenfte(), S.EINFAHRT: EINFAHRT, S.PRUEFUNG: RAMPE})
    spur = S.Spur()
    aus = S.simuliere_kern(np.array([VARIANTEN[variante]]), zahlen, regel, lam=1.0, raten=(1.0, 1.0), plaetze=(10, 10), T=500.0, spur=spur)
    b = spur.beginne
    rampe = b["stufe"] == 1
    ende = {int(lkw): float(t + d) for lkw, t, d in zip(b["lkw"][rampe], b["zeit"][rampe], b["dauer"][rampe])}
    austritte = [ende[i] for i in range(3)]
    reihenfolge = [int(lkw) + 1 for lkw in b["lkw"][rampe]]
    return {"austritte": austritte, "lkw_minuten": float(aus["lkw_stunden"][0]), "rampenfolge": reihenfolge}


def tabelle() -> list[dict]:
    zeilen = []
    for regel in ("je_zweck", "je_lkw"):
        a, b = rechne("A", regel), rechne("B", regel)
        zeilen.append({"regel": regel, "a": a, "b": b, "differenz": a["lkw_minuten"] - b["lkw_minuten"]})
    return zeilen
