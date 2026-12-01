"""Gegenprobe mit frisch simulierten Schichten: jede Schicht wird neu simuliert, höchstens einmal je Auswahl und Variante benutzt und **nicht** auf die
Wahrheit verschoben.

Lauf j der Variante i in der Wiederholung m ist die Schicht mit der Nummer m·10⁷ + j (Zufalls-Seed der Quelle). Gemeinsam (`gemeinsam=True`) hängen die
Ströme nur an dieser Nummer, also bekommen alle Varianten in Lauf j dieselben Ströme (Regel „je Zweck“); unabhängig hängt der Strom zusätzlich an der
Variante. Simuliert wird in Blöcken zu 100 Schichten je Wiederholung und Variante; die Blockgröße ändert die Zahlen nicht.

**Schlüsselraum:** Die live gerechnete Gegenprobe (Zufalls-Seed der Seitenleiste) hat den eigenen Bereich BEREICH_LIVE. Im Bereich des Vorrats lieferte der
Seed des Vorrats die Vorratsschichten selbst. Die vorgerechnete Gegenprobe (fester Seed FRISCH_SEED, Werkzeug `tools/azz_make_tables.py`) gibt den Bereich
S.ZWECK_SYNCHRON ausdrücklich an, mit dem ihre eingefrorenen Zahlen entstanden sind."""

import numpy as np

import azz_synchron as S
import azz_vehikel as V

LAUF_FAKTOR = 10_000_000
BLOCK = 100
BEREICH_LIVE = 35             # zweiter Stromschlüssel der live gerechneten Gegenprobe; kein anderer Teil der Demo benutzt ihn


class FrischQuelle:
    """Beobachtungsquelle (Erträge = minus Kosten) aus frisch simulierten Schichten, mit Zwischenspeicher je (Wiederholung, Block, Variante)."""

    def __init__(self, seed: int, verteilungen, gemeinsam: bool = True, block: int = BLOCK, bereich: int = BEREICH_LIVE):
        self.seed, self.block, self.gemeinsam = int(seed), int(block), bool(gemeinsam)
        self.bereich = int(bereich)
        self.verteilungen = [tuple(s) for s in verteilungen]
        self.k = len(self.verteilungen)
        self._kraefte = np.array(self.verteilungen, dtype=np.int64)
        schluessel = [0 if gemeinsam else S.varianten_schluessel(s) for s in self.verteilungen]
        self._schluessel = np.array(schluessel, dtype=np.int64)
        self._platz = {}                                  # Schlüssel -> Zeile in _daten
        self._daten = np.empty((64, self.block))
        self.schichten = 0                                # bisher simulierte Schichten

    def starts(self, wdh, var):
        wdh, var = np.broadcast_arrays(np.asarray(wdh), np.asarray(var))
        return np.zeros(wdh.shape, dtype=np.uint64)

    def _simuliere(self, wdh, block_nr, var):
        n = wdh.size
        laeufe = (wdh[:, None] * LAUF_FAKTOR + block_nr[:, None] * self.block + np.arange(self.block)[None, :]).ravel()
        v = np.repeat(var, self.block)
        modus = "je_zweck" if self.gemeinsam else "unabhaengig"
        teile = []
        for a in range(0, laeufe.size, 20_000):
            b = min(a + 20_000, laeufe.size)
            zahlen = S.Stroeme(self.seed, laeufe[a:b], self._schluessel[v[a:b]], bereich=self.bereich)
            teile.append(S.simuliere_kern(self._kraefte[v[a:b]], zahlen, modus)["kosten"])
        self.schichten += laeufe.size
        return -np.concatenate(teile).reshape(n, self.block)

    def aus_start(self, start, var, j, wdh=None):
        if wdh is None:
            raise ValueError("die frische Quelle braucht die Wiederholung")
        wdh, var, j = np.broadcast_arrays(np.asarray(wdh, dtype=np.int64), np.asarray(var, dtype=np.int64), np.asarray(j, dtype=np.int64))
        block_nr = j // self.block
        schluessel = ((wdh << 24) + block_nr) * 64 + var
        eindeutig, umkehr = np.unique(schluessel.ravel(), return_inverse=True)
        fehlend = np.array([s for s in eindeutig.tolist() if s not in self._platz], dtype=np.int64)
        if fehlend.size:
            neu = self._simuliere(fehlend // 64 >> 24, (fehlend // 64) & ((1 << 24) - 1), fehlend % 64)
            anfang = len(self._platz)
            if anfang + fehlend.size > self._daten.shape[0]:
                groesser = np.empty((max(2 * self._daten.shape[0], anfang + fehlend.size), self.block))
                groesser[:anfang] = self._daten[:anfang]
                self._daten = groesser
            self._daten[anfang:anfang + fehlend.size] = neu
            for i, s in enumerate(fehlend.tolist()):
                self._platz[s] = anfang + i
        zeilen = np.array([self._platz[s] for s in eindeutig.tolist()], dtype=np.int64)
        return self._daten[zeilen[umkehr.reshape(wdh.shape)], j % self.block]


def quelle(seed: int, gemeinsam: bool = True) -> FrischQuelle:
    """Frische Quelle über die 15 Verteilungen des Vorrats für den Zufalls-Seed der Seitenleiste (eigener Schlüsselraum BEREICH_LIVE)."""
    return FrischQuelle(seed, V.verteilungen(15), gemeinsam=gemeinsam)
