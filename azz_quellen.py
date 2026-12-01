# Kopie von auswahlzusage-demo/asz_quellen.py; geändert ist nur der Präfix (geprüft in tests/test_kopien.py).
"""Beobachtungsquellen: wie die Auswahlverfahren an Läufe kommen. Alle Quellen liefern **Erträge** (größer ist besser).

Beobachtung j (ab 0) der Variante i in der Wiederholung m ist eine feste Funktion von (Zufalls-Seed, m, i, j). Gleiche Schlüssel liefern in jedem
Verfahren dieselben Läufe; Unterschiede zwischen Verfahren sind damit gepaart. Eine Quelle hat zwei Methoden:

* `starts(wdh, var)`  -> uint64-Startzustände der Teilströme (Felder gebroadcastet),
* `aus_start(start, var, j)` -> Erträge der Beobachtungen j aus diesen Strömen (elementweise).

`werte(quelle, wdh, var, j)` und `summen(quelle, wdh, var, von, bis)` bauen darauf auf. Wer eine andere Beobachtung braucht (etwa M/M/1-Wartezeiten),
schreibt eine eigene Klasse mit denselben zwei Methoden und gibt Erträge zurück (Vorzeichen dort drehen)."""

import numpy as np

import azz_rng as R

STUECK = 2_000_000      # höchstens so viele Beobachtungen je Rechenblock (Speicher)


class NormalQuelle:
    """Unabhängige Normalbeobachtungen. mu: (k,) oder (M, k) (je Wiederholung eigene Mittel); sigma: Zahl oder (k,)."""

    def __init__(self, mu, sigma, seed: int, zweck: int = 1):
        self.mu = np.atleast_2d(np.asarray(mu, dtype=np.float64))
        self.k = self.mu.shape[1]
        self.sigma = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (self.k,)).copy()
        self.seed, self.zweck = int(seed), int(zweck)

    def starts(self, wdh, var):
        return R.strom_start(self.seed, self.zweck, wdh, var)

    def aus_start(self, start, var, j, wdh=None):
        var = np.asarray(var)
        if self.mu.shape[0] == 1:
            mu = self.mu[0][var]
        else:
            if wdh is None:
                raise ValueError("bei Mitteln je Wiederholung braucht aus_start die Wiederholung")
            mu = self.mu[np.asarray(wdh), var]
        return mu + self.sigma[var] * R.normal_bei(start, j)


class VorratQuelle:
    """Ziehen mit Zurücklegen aus einem Vorrat `ertrag` der Form (Zeilen, k). `gemeinsam=True`: alle Varianten ziehen in Beobachtung j dieselbe Zeile
    (sinnvoll nur, wenn die Zeilen des Vorrats mit gemeinsamen Zufallszahlen erzeugt wurden); Standard ist unabhängig."""

    def __init__(self, ertrag, seed: int, gemeinsam: bool = False, zweck: int = 2):
        self.ertrag = np.ascontiguousarray(np.asarray(ertrag, dtype=np.float64))
        self.zeilen, self.k = self.ertrag.shape
        self.seed, self.zweck, self.gemeinsam = int(seed), int(zweck), bool(gemeinsam)
        self._flach = self.ertrag.ravel()

    def starts(self, wdh, var):
        if self.gemeinsam:
            wdh, var = np.broadcast_arrays(np.asarray(wdh), np.asarray(var))
            return R.strom_start(self.seed, self.zweck, wdh)
        return R.strom_start(self.seed, self.zweck, wdh, var)

    def aus_start(self, start, var, j, wdh=None):
        zeile = R.ganzzahl_bei(start, j, self.zeilen)
        return self._flach[zeile * self.k + np.asarray(var)]


def werte(quelle, wdh, var, j):
    """Beobachtungen j für die Paare (wdh, var); alle drei werden gebroadcastet."""
    wdh, var, j = np.broadcast_arrays(np.asarray(wdh), np.asarray(var), np.asarray(j))
    return quelle.aus_start(quelle.starts(wdh, var), var, j, wdh)


def block(quelle, wdh, k: int, von: int, anzahl: int):
    """Beobachtungen von..von+anzahl−1 aller k Varianten je Wiederholung; Form (len(wdh), k, anzahl)."""
    wdh = np.asarray(wdh, dtype=np.int64)
    W = wdh[:, None, None]
    V = np.arange(k, dtype=np.int64)[None, :, None]
    J = (von + np.arange(anzahl, dtype=np.int64))[None, None, :]
    starts = quelle.starts(wdh[:, None], np.arange(k, dtype=np.int64)[None, :])
    starts = np.broadcast_to(starts, (wdh.size, k))[:, :, None]
    return quelle.aus_start(starts, V, J, W)


def summen(quelle, wdh, var, von, bis, stueck: int = STUECK):
    """Summe der Beobachtungen j in [von, bis) je Paar (wdh[i], var[i]); jede Beobachtung wird einzeln gezogen."""
    wdh, var, von, bis = (np.asarray(a).ravel() for a in np.broadcast_arrays(wdh, var, von, bis))
    anzahl = np.maximum(bis - von, 0).astype(np.int64)
    aus = np.zeros(anzahl.size)
    if anzahl.size == 0:
        return aus
    starts = np.broadcast_to(quelle.starts(wdh, var), anzahl.shape)
    kum = np.cumsum(anzahl)
    a = 0
    while a < anzahl.size:
        basis = kum[a] - anzahl[a]
        b = max(int(np.searchsorted(kum, basis + stueck, side="right")), a + 1)
        c = anzahl[a:b]
        gesamt = int(c.sum())
        if gesamt > stueck:
            # eine einzelne sehr große Zelle: in Teilen rechnen
            assert b == a + 1
            teil = 0.0
            pos = 0
            while pos < gesamt:
                m = min(stueck, gesamt - pos)
                j = von[a] + pos + np.arange(m, dtype=np.int64)
                teil += float(quelle.aus_start(starts[a], var[a], j, wdh[a]).sum())
                pos += m
            aus[a] = teil
        elif gesamt:
            zelle = np.repeat(np.arange(c.size), c)
            versatz = np.arange(gesamt, dtype=np.int64) - np.repeat(np.cumsum(c) - c, c)
            idx = a + zelle
            x = quelle.aus_start(starts[idx], var[idx], von[idx] + versatz, wdh[idx])
            aus[a:b] = np.bincount(zelle, weights=x, minlength=c.size)
        a = b
    return aus
