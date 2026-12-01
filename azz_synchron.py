"""Synchronisierter Ereignissimulator der Lkw-Abfertigung: viele Schichten und Verteilungen gleichzeitig, mit festlegbarer Stromregel (Original dieser Demo).

**Modell** wie in `azz_vehikel` (dort auch die exakte Wahrheit): Einfahrt, Prüfung, Laderampe; Plätze 12, 8, 8; eine Bedienung beginnt nur, wenn dahinter ein
freier, noch nicht vergebener Platz ist; an der vollen Einfahrt wird abgewiesen; Schicht [0, 8 h) ab leerem Gate; Kosten = Lkw-Stunden + 3 × abgewiesene.
Nach jedem Ereignis beginnt je Stufe höchstens eine Bedienung (im Test an der Ereignisspur geprüft).

**Gemeinsame Zufallszahlen, Regel „je Zweck“:** Je Schicht gibt es vier Ströme (Ankunft, Einfahrt, Prüfung, Laderampe). Die j-te Zahl des Ankunftsstroms gibt
die j-te Zwischenankunftszeit (Zahl / λ); auch abgewiesene Lkw verbrauchen eine. **Die k-te begonnene Bedienung einer Stufe in dieser Schicht bekommt die
k-te Zahl des Stroms dieser Stufe** (Dauer = Zahl / Rate). Die Dauer hängt also nicht am Lkw. Gemeinsam heißt: Der Strom hängt nur an (Zufalls-Seed,
Schicht, Zweck); unabhängig: zusätzlich an der Verteilung.

Weitere Regeln zum Vergleich:
* `unabhaengig`: wie „je Zweck“, aber jede Verteilung hat eigene Ströme.
* `je_lkw`: die Dauer hängt am Lkw: Der j-te ankommende Lkw (abgewiesene mitgezählt) bekommt auf jeder Stufe die j-te Zahl des Stroms dieser Stufe;
  wartende Lkw werden in der Reihenfolge ihrer Ankunft an der Stufe bedient.
* `ankuenfte_eigen`: ein Ankunftsstrom und **ein** Strom für alle Bedienzeiten, verbraucht in der Reihenfolge der Bedienbeginne.
* `ein_strom`: **ein** Strom für alles in Ereignisreihenfolge. Bei einer Ankunft zuerst die nächste Zwischenankunftszeit, dann die neu beginnenden
  Bedienungen in der Reihenfolge Laderampe, Prüfung, Einfahrt (dieselbe Reihenfolge nach jedem Bedienende).

Die Zahlen sind exponentialverteilt mit Mittel 1: −log(1 − u) mit u aus SplitMix64 (`azz_rng`). Der Logarithmus kommt aus numpy; die letzte Binärstelle kann
zwischen Plattformen abweichen."""

import numpy as np

import azz_rng as R
import azz_vehikel as V

ZWECK_SYNCHRON = 31                       # zweiter Schlüssel aller Ströme dieses Simulators

# Zwecke (dritter Schlüssel): Ankunft, die drei Stufen, gemeinsamer Bedienstrom, ein Strom für alles
ANKUNFT, EINFAHRT, PRUEFUNG, RAMPE, BEDIENUNG, ALLES = range(6)
ZWECKE_ANZAHL = 6
STUFEN_ZWECK = (EINFAHRT, PRUEFUNG, RAMPE)

MODI = ("unabhaengig", "ein_strom", "ankuenfte_eigen", "je_zweck", "je_lkw")


def varianten_schluessel(verteilung) -> int:
    """Ganzzahliger Schlüssel einer Verteilung (für eigene Ströme je Variante); 0 steht für „gemeinsam“."""
    s1, s2, s3 = verteilung
    return s1 * 100 + s2 * 10 + s3


def strom_zustand(seed, lauf, zweck, variante=0, bereich=ZWECK_SYNCHRON):
    """Startzustand des Stroms (Zufalls-Seed, Schicht, Zweck); `variante` = 0: für alle Verteilungen gemeinsam, sonst ein eigener Strom je Verteilung.
    `bereich` ist der zweite Schlüssel: Vorrat und vorgerechnete Rechnungen benutzen ZWECK_SYNCHRON, Aufrufer mit eigenem Schlüsselraum eine andere Zahl.
    Felder werden gebroadcastet."""
    return R.strom_start(seed, bereich, lauf, zweck, variante)


def zieh_exp(start, j):
    """Die j-te (ab 0) exponentialverteilte Zahl mit Mittel 1 aus dem Strom `start` (Inversionsverfahren)."""
    return -np.log1p(-R.uniform_bei(start, j))


class Stroeme:
    """Zahlenquelle des Kerns: Simulation `sim` zieht die Zahl `index` des Stroms `zweck`; `laeufe` und `varianten` je Simulation."""

    def __init__(self, seed: int, laeufe, varianten, bereich: int = ZWECK_SYNCHRON):
        laeufe = np.asarray(laeufe, dtype=np.int64)
        varianten = np.broadcast_to(np.asarray(varianten, dtype=np.int64), laeufe.shape)
        zwecke = np.arange(ZWECKE_ANZAHL, dtype=np.int64)
        self.start = strom_zustand(seed, laeufe[:, None], zwecke[None, :], varianten[:, None], bereich)      # (n, Zwecke)

    def __call__(self, sim, zweck, index):
        return zieh_exp(self.start[sim, zweck], index)


def ankunftsregel(modus: str, nummer, verbraucht):
    """(Zweck, Index) der `nummer`-ten Zwischenankunftszeit (ab 0). `verbraucht`: bisher aus allen Strömen gezogene Zahlen dieser Simulation."""
    if modus == "ein_strom":
        return ALLES, verbraucht
    return ANKUNFT, nummer


def bedienregel(modus: str, stufe: int, k_stufe, k_gesamt, lkw, verbraucht):
    """(Zweck, Index) der Dauer einer beginnenden Bedienung auf `stufe` (0 bis 2).

    k_stufe: so viele Bedienungen haben auf dieser Stufe schon begonnen; k_gesamt: so viele auf allen Stufen; lkw: Ankunftsnummer des Lkw;
    verbraucht: bisher gezogene Zahlen (nur für `ein_strom`)."""
    if modus in ("je_zweck", "unabhaengig"):
        return STUFEN_ZWECK[stufe], k_stufe
    if modus == "je_lkw":
        return STUFEN_ZWECK[stufe], lkw
    if modus == "ankuenfte_eigen":
        return BEDIENUNG, k_gesamt
    if modus == "ein_strom":
        return ALLES, verbraucht
    raise ValueError(f"unbekannte Stromregel: {modus}")


def kann_beginnen(q, besetzt, kraefte, stufe: int, plaetze):
    """Kann auf `stufe` eine weitere Bedienung beginnen? Es wartet ein Lkw, eine Arbeitskraft ist frei, und dahinter ist ein freier, nicht vergebener Platz
    (jede laufende Bedienung hat einen Platz der nächsten Stufe für sich reserviert)."""
    kann = (q[:, stufe] > besetzt[:, stufe]) & (besetzt[:, stufe] < kraefte[:, stufe])
    if stufe + 1 < len(plaetze):
        kann &= besetzt[:, stufe] < plaetze[stufe + 1] - q[:, stufe + 1]
    return kann


class _Zustand:
    """Zustand der laufenden Simulationen; jede Zeile ist eine Simulation. `behalten` entfernt fertige."""

    def __init__(self, kraefte, plaetze, mit_schlangen: bool):
        n, s = kraefte.shape
        self.m = int(kraefte.max())
        self.ids = np.arange(n)
        self.kraefte = kraefte
        self.q = np.zeros((n, s), dtype=np.int64)          # Lkw je Stufe (wartend und in Bedienung)
        self.besetzt = np.zeros((n, s), dtype=np.int64)    # laufende Bedienungen je Stufe
        self.ende = np.full((n, s * self.m), np.inf)       # Bedienende je Arbeitsplatz (unendlich = frei)
        self.beginne = np.zeros((n, s), dtype=np.int64)    # begonnene Bedienungen je Stufe
        self.beginne_gesamt = np.zeros(n, dtype=np.int64)
        self.verbraucht = np.zeros(n, dtype=np.int64)      # gezogene Zahlen insgesamt
        self.ankuenfte = np.zeros(n, dtype=np.int64)
        self.abgewiesen = np.zeros(n, dtype=np.int64)
        self.zeit = np.zeros(n)
        self.stunden = np.zeros(n)
        self.naechste_ankunft = np.zeros(n)
        self.mit_schlangen = mit_schlangen
        if mit_schlangen:
            self.laenge = int(max(plaetze)) + 1
            self.lkw_im_platz = np.zeros((n, s * self.m), dtype=np.int64)
            self.schlange = np.zeros((n, s, self.laenge), dtype=np.int64)       # wartende Lkw je Stufe (Ringpuffer)
            self.kopf = np.zeros((n, s), dtype=np.int64)
            self.wartend = np.zeros((n, s), dtype=np.int64)

    def behalten(self, maske):
        for name, wert in list(self.__dict__.items()):
            if isinstance(wert, np.ndarray):
                setattr(self, name, wert[maske])

    def einreihen(self, zeilen, stufe, lkw):
        pos = (self.kopf[zeilen, stufe] + self.wartend[zeilen, stufe]) % self.laenge
        self.schlange[zeilen, stufe, pos] = lkw
        self.wartend[zeilen, stufe] += 1

    def entnehmen(self, zeilen, stufe):
        lkw = self.schlange[zeilen, stufe, self.kopf[zeilen, stufe]]
        self.kopf[zeilen, stufe] = (self.kopf[zeilen, stufe] + 1) % self.laenge
        self.wartend[zeilen, stufe] -= 1
        return lkw


def _ankunft(z: _Zustand, zeilen, zahlen, modus, lam, plaetze, spur):
    """Handler Ankunft: an der vollen Einfahrt abweisen, sonst einreihen; danach die nächste Zwischenankunftszeit ziehen."""
    nummer = z.ankuenfte[zeilen]
    voll = z.q[zeilen, 0] >= plaetze[0]
    z.abgewiesen[zeilen] += voll
    drin = zeilen[~voll]
    z.q[drin, 0] += 1
    if z.mit_schlangen:
        z.einreihen(drin, 0, nummer[~voll])
    if spur is not None:
        spur.ankunft(z.ids[zeilen], nummer, z.zeit[zeilen], voll)
    z.ankuenfte[zeilen] += 1
    _naechste_ankunft(z, zeilen, zahlen, modus, lam)


def _naechste_ankunft(z: _Zustand, zeilen, zahlen, modus, lam):
    """Die Zwischenankunftszeit Nummer `ankuenfte` ziehen und den nächsten Ankunftstermin setzen."""
    zweck, index = ankunftsregel(modus, z.ankuenfte[zeilen], z.verbraucht[zeilen])
    z.naechste_ankunft[zeilen] = z.zeit[zeilen] + zahlen(z.ids[zeilen], zweck, index) / lam
    z.verbraucht[zeilen] += 1


def _bedienende(z: _Zustand, zeilen, arbeitsplatz):
    """Handler Bedienende: Platz freigeben; der Lkw rückt zur nächsten Stufe (oder verlässt die Anlage)."""
    stufe = arbeitsplatz // z.m
    z.ende[zeilen, arbeitsplatz] = np.inf
    z.besetzt[zeilen, stufe] -= 1
    z.q[zeilen, stufe] -= 1
    weiter = stufe + 1 < z.q.shape[1]
    zw, st = zeilen[weiter], stufe[weiter] + 1
    z.q[zw, st] += 1
    if z.mit_schlangen:
        lkw = z.lkw_im_platz[zeilen, arbeitsplatz]
        for s in range(1, z.q.shape[1]):
            wahl = st == s
            z.einreihen(zw[wahl], s, lkw[weiter][wahl])


def _beginne_bedienungen(z: _Zustand, aktiv, stufe: int, zahlen, modus, raten, plaetze, spur, ereignis):
    """Auf `stufe` in jeder aktiven Simulation höchstens eine Bedienung beginnen (mehr kann nach einem Ereignis nicht möglich sein)."""
    zeilen = np.flatnonzero(kann_beginnen(z.q, z.besetzt, z.kraefte, stufe, plaetze) & aktiv)
    if zeilen.size == 0:
        return
    m = z.m
    frei = stufe * m + np.isinf(z.ende[zeilen, stufe * m:(stufe + 1) * m]).argmax(axis=1)
    lkw = z.entnehmen(zeilen, stufe) if z.mit_schlangen else None
    k_stufe = z.beginne[zeilen, stufe]
    zweck, index = bedienregel(modus, stufe, k_stufe, z.beginne_gesamt[zeilen], lkw, z.verbraucht[zeilen])
    zahl = zahlen(z.ids[zeilen], zweck, index)
    dauer = zahl / raten[stufe]
    z.ende[zeilen, frei] = z.zeit[zeilen] + dauer
    if z.mit_schlangen:
        z.lkw_im_platz[zeilen, frei] = lkw
    if spur is not None:
        spur.beginn(z.ids[zeilen], ereignis, z.zeit[zeilen], stufe, k_stufe, lkw, zweck, index, zahl, dauer)
    z.beginne[zeilen, stufe] += 1
    z.beginne_gesamt[zeilen] += 1
    z.verbraucht[zeilen] += 1
    z.besetzt[zeilen, stufe] += 1


class Spur:
    """Ereignisspur für Tests und Anzeige: alle Ankünfte und Bedienbeginne aller Simulationen."""

    def __init__(self):
        self._ankuenfte, self._beginne = [], []

    def ankunft(self, sim, nummer, zeit, abgewiesen):
        self._ankuenfte.append((sim.copy(), nummer.copy(), zeit.copy(), abgewiesen.copy()))

    def beginn(self, sim, ereignis, zeit, stufe, k, lkw, zweck, index, zahl, dauer):
        n = sim.size
        self._beginne.append((sim.copy(), np.full(n, ereignis), zeit.copy(), np.full(n, stufe), k.copy(), lkw.copy(),
                              np.broadcast_to(zweck, n).copy(), np.broadcast_to(index, n).copy(), np.array(zahl, copy=True), np.array(dauer, copy=True)))

    @staticmethod
    def _felder(teile, namen):
        if not teile:
            return {name: np.zeros(0, dtype=np.int64) for name in namen}
        return {name: np.concatenate([t[i] for t in teile]) for i, name in enumerate(namen)}

    @property
    def ankuenfte(self):
        """sim, nummer (Ankunftsnummer ab 0), zeit, abgewiesen"""
        return self._felder(self._ankuenfte, ("sim", "nummer", "zeit", "abgewiesen"))

    @property
    def beginne(self):
        """sim, ereignis, zeit, stufe, k (Nummer des Bedienbeginns auf der Stufe, ab 0), lkw, zweck, index, zahl, dauer"""
        return self._felder(self._beginne, ("sim", "ereignis", "zeit", "stufe", "k", "lkw", "zweck", "index", "zahl", "dauer"))


def simuliere_kern(kraefte, zahlen, modus: str = "je_zweck", lam: float = V.LAMBDA, raten=V.RATEN, plaetze=(V.C1, V.C2, V.C3), T: float = V.SCHICHT,
                   spur: Spur | None = None) -> dict:
    """Ereignisschleife über viele Simulationen gleichzeitig. kraefte: (n, Stufen) Arbeitskräfte je Stufe; `zahlen(sim, zweck, index)` liefert die
    Exponentialzahlen (Mittel 1). Gibt je Simulation Lkw-Stunden, abgewiesene Lkw, Ankünfte (vor T) und den Zustand am Schichtende zurück."""
    if modus not in MODI:
        raise ValueError(f"unbekannte Stromregel: {modus}")
    kraefte = np.asarray(kraefte, dtype=np.int64)
    n, stufen = kraefte.shape
    if len(raten) != stufen or len(plaetze) != stufen:
        raise ValueError("raten und plaetze brauchen einen Eintrag je Stufe")
    z = _Zustand(kraefte, plaetze, modus == "je_lkw" or spur is not None)
    aus = {"lkw_stunden": np.zeros(n), "abgewiesen": np.zeros(n, dtype=np.int64), "ankuenfte": np.zeros(n, dtype=np.int64),
           "endzustand": np.zeros((n, stufen), dtype=np.int64)}
    _naechste_ankunft(z, np.arange(n), zahlen, modus, lam)
    aktiv = np.ones(n, dtype=bool)
    ereignis = 0
    while z.ids.size:
        lage = np.arange(z.ids.size)
        platz = z.ende.argmin(axis=1)
        naechstes_ende = z.ende[lage, platz]
        t_neu = np.minimum(z.naechste_ankunft, naechstes_ende)
        vorbei = aktiv & (t_neu >= T)
        t_neu = np.minimum(t_neu, T)
        z.stunden += np.where(aktiv, z.q.sum(axis=1) * (t_neu - z.zeit), 0.0)
        z.zeit = np.where(aktiv, t_neu, z.zeit)
        if vorbei.any():
            wer = z.ids[vorbei]
            aus["lkw_stunden"][wer] = z.stunden[vorbei]
            aus["abgewiesen"][wer] = z.abgewiesen[vorbei]
            aus["ankuenfte"][wer] = z.ankuenfte[vorbei]
            aus["endzustand"][wer] = z.q[vorbei]
            aktiv = aktiv & ~vorbei
            offen = int(aktiv.sum())
            if offen == 0:
                break
            if offen < 0.9 * aktiv.size:
                z.behalten(aktiv)
                platz, naechstes_ende = platz[aktiv], naechstes_ende[aktiv]
                aktiv = np.ones(offen, dtype=bool)
        ist_ankunft = aktiv & (z.naechste_ankunft <= naechstes_ende)
        abgang = np.flatnonzero(aktiv & ~ist_ankunft)
        zu = np.flatnonzero(ist_ankunft)
        if zu.size:
            _ankunft(z, zu, zahlen, modus, lam, plaetze, spur)
        if abgang.size:
            _bedienende(z, abgang, platz[abgang])
        for stufe in range(stufen - 1, -1, -1):          # Laderampe, Prüfung, Einfahrt (nur für „ein Strom“ von Belang)
            _beginne_bedienungen(z, aktiv, stufe, zahlen, modus, raten, plaetze, spur, ereignis)
        ereignis += 1
    aus["kosten"] = aus["lkw_stunden"] + V.ABWEISUNG * aus["abgewiesen"]
    return aus


def simuliere(laeufe, verteilungen, seed: int, modus: str = "je_zweck", spur: Spur | None = None, stueck: int = 30_000) -> dict:
    """Jede Schicht aus `laeufe` (ganzzahlige Nummern) mit jeder Verteilung. Ergebnisfelder haben die Form (len(laeufe), len(verteilungen)),
    `endzustand` zusätzlich eine Achse für die drei Stufen. Das Ergebnis hängt nur an (seed, Schicht, Verteilung, Stromregel), nicht an der Stückelung."""
    laeufe = np.asarray(laeufe, dtype=np.int64).ravel()
    verteilungen = [tuple(s) for s in verteilungen]
    r, v = laeufe.size, len(verteilungen)
    kraefte = np.tile(np.array(verteilungen, dtype=np.int64), (r, 1))
    je_lauf = np.repeat(laeufe, v)
    if modus == "unabhaengig":
        schluessel = np.tile(np.array([varianten_schluessel(s) for s in verteilungen], dtype=np.int64), r)
    else:
        schluessel = np.zeros(r * v, dtype=np.int64)
    teile = []
    schritt = stueck if spur is None else r * v
    for a in range(0, r * v, schritt):
        b = min(a + schritt, r * v)
        zahlen = Stroeme(seed, je_lauf[a:b], schluessel[a:b])
        teile.append(simuliere_kern(kraefte[a:b], zahlen, modus, spur=spur))
    aus = {}
    for name in teile[0]:
        feld = np.concatenate([t[name] for t in teile])
        aus[name] = feld.reshape((r, v) + feld.shape[1:])
    return aus
