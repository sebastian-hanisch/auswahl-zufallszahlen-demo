"""Konstruierte Lagen: (1) ungünstigste Lage mit dem Rauschen der Lkw-Abfertigung, (2) synthetische normale Lage mit einem gemeinsamen Faktor, in der die
beste mit den anderen **negativ** korreliert ist. Beide sind konstruiert, nicht gemessen am Vehikel.

**Zu (1):** Aus dem Vorrat werden die Abweichungen jeder Spalte von ihrer Wahrheit genommen (Streuungen und Korrelationen bleiben) und neue Mittel
gesetzt: Eine Verteilung kostet 100, alle anderen 100 + δ. Welche die beste ist, ist die „Zuordnung“: die wahre beste (3,3,4), die mit der größten oder die
mit der kleinsten mittleren Varianz ihrer Paardifferenzen.

**Zu (2):** X_i = μ_i + s_i·a·F + sqrt(1 − a²)·e_i mit gemeinsamem F und eigenen e_i (alle standardnormal, je Lauf neu); s = −1 für die beste (Variante 0),
+1 für alle anderen, a² = |ρ|. Dann ist die Korrelation der besten mit jeder anderen −a², die der anderen untereinander +a², jede Streuung 1. Mittel: die
beste δ, alle anderen 0.

Für die zweistufigen Verfahren gibt es in Lage (2) eine **Abkürzung** ohne Näherung: Die Summen der zweiten Stufe sind gemeinsam normal. Der gemeinsame
Faktor wird als Summe über die ersten m Läufe gezogen (für wachsende m als Irrfahrt mit unabhängigen Zuwächsen); jede Variante hat so viele Läufe mit den
anderen gemeinsam, wie beide haben."""

import numpy as np

import azz_konstanten as K
import azz_nm as NM
import azz_nsgs as NS
import azz_quellen as Q
import azz_rinott as RI
import azz_rng as R
import azz_vorrat as W

ZUORDNUNGEN = ("wahr", "groesste", "kleinste")
BASIS_KOSTEN = 100.0
ZWECK_FAKTOR = 32            # eigener Zweck-Schlüssel der synthetischen Faktorlage
ZWECK_EIGEN = 33
ZWECK_ABKUERZUNG = 34


# --- Lage 1: ungünstigste Lage mit dem Rauschen des Vehikels ----------------------------------------------------------------------------------

def mittlere_differenzvarianz(vorrat) -> np.ndarray:
    """Je Verteilung die mittlere Varianz ihrer Paardifferenzen zu den 14 anderen."""
    d = W.differenz_varianz_matrix(vorrat.kosten)
    return d.sum(axis=1) / (d.shape[0] - 1)


def zuordnung_index(vorrat, zuordnung: str) -> int:
    """Index der Verteilung, die in der konstruierten Lage die beste ist; `zuordnung` ist einer der Werte aus ZUORDNUNGEN."""
    if zuordnung == "wahr":
        return int(np.argmin(vorrat.wahrheit))
    v = mittlere_differenzvarianz(vorrat)
    if zuordnung == "groesste":
        return int(np.argmax(v))
    if zuordnung == "kleinste":
        return int(np.argmin(v))
    raise ValueError(f"zuordnung muss einer der Werte {ZUORDNUNGEN} sein")


def unguenstig(vorrat, zuordnung: str, delta: float):
    """(Erträge (Zeilen, 15), wahre Erträge (15,)) der konstruierten Lage."""
    bester = zuordnung_index(vorrat, zuordnung)
    mu = np.full(vorrat.k, BASIS_KOSTEN + delta)
    mu[bester] = BASIS_KOSTEN
    kosten = vorrat.kosten - vorrat.wahrheit + mu
    return -kosten, -mu


# --- Lage 2: synthetisch mit gemeinsamem Faktor ----------------------------------------------------------------------------------------------------

def faktor_gewichte(k: int, rho: float):
    """(s, a): Vorzeichen je Variante und Gewicht a = sqrt(|ρ|). ρ ist 0 oder negativ (Korrelation der besten mit jeder anderen)."""
    if rho > 0 or rho < -1:
        raise ValueError("rho muss zwischen −1 und 0 liegen")
    s = np.ones(k)
    s[0] = -1.0
    return s, float(np.sqrt(-rho))


def faktor_mittel(k: int, delta: float) -> np.ndarray:
    mu = np.zeros(k)
    mu[0] = delta
    return mu


def faktor_kovarianz(k: int, rho: float) -> np.ndarray:
    s, a = faktor_gewichte(k, rho)
    c = a * a * np.outer(s, s)
    np.fill_diagonal(c, 1.0)
    return c


class FaktorQuelle:
    """Beobachtungsquelle der Lage 2 mit ausdrücklich gezogenen Läufen: Lauf j hat ein gemeinsames F (Schlüssel: Wiederholung, j) und je Variante ein
    eigenes e (Schlüssel: Wiederholung, Variante, j)."""

    def __init__(self, k: int, delta: float, rho: float, seed: int):
        self.k, self.seed = k, int(seed)
        self.mu = faktor_mittel(k, delta)
        self.s, self.a = faktor_gewichte(k, rho)

    def starts(self, wdh, var):
        wdh, var = np.broadcast_arrays(np.asarray(wdh), np.asarray(var))
        return R.strom_start(self.seed, ZWECK_EIGEN, wdh, var)

    def aus_start(self, start, var, j, wdh=None):
        if wdh is None:
            raise ValueError("die Faktorquelle braucht die Wiederholung")
        var, j, wdh = np.asarray(var), np.asarray(j), np.asarray(wdh)
        f = R.normal_bei(R.strom_start(self.seed, ZWECK_FAKTOR, wdh), j)
        e = R.normal_bei(start, j)
        return self.mu[var] + self.s[var] * self.a * f + np.sqrt(1.0 - self.a * self.a) * e


def zweite_summen(extra, k: int, delta: float, rho: float, seed: int, wdh):
    """Abkürzung: Summe der zusätzlichen extra[m, i] Läufe jeder Variante, ohne die Läufe einzeln zu ziehen; extra hat die Form (M, k).

    Gemeinsam sind Lauf n0+1, n0+2, ... : Variante i teilt ihre ersten min(extra_i, extra_l) zusätzlichen Läufe mit Variante l. Der Faktoranteil ist
    deshalb eine Irrfahrt, ausgewertet bei extra_i; die eigenen Anteile sind unabhängig mit Varianz extra_i·(1 − a²)."""
    extra = np.asarray(extra, dtype=np.float64)
    m = extra.shape[0]
    s, a = faktor_gewichte(k, rho)
    wdh = np.asarray(wdh, dtype=np.int64)
    start = R.strom_start(seed, ZWECK_ABKUERZUNG, wdh[:, None])
    z = R.normal_bei(start, np.arange(2 * k, dtype=np.int64)[None, :])
    ordnung = np.argsort(extra, axis=1, kind="stable")
    sortiert = np.take_along_axis(extra, ordnung, axis=1)
    zuwachs = np.diff(sortiert, axis=1, prepend=0.0)
    irrfahrt = np.cumsum(np.sqrt(zuwachs) * z[:, :k], axis=1)
    f = np.empty((m, k))
    np.put_along_axis(f, ordnung, irrfahrt, axis=1)
    return extra * faktor_mittel(k, delta) + s * a * f + np.sqrt((1.0 - a * a) * extra) * z[:, k:]


def zweistufig_faktor(verfahren: str, M: int, k: int, delta: float, rho: float, n0: int, seed: int, wdh0: int = 0, tie_seed: int = 0,
                      block: int = 20_000):
    """Rinott, NSGS, NM-sph oder NM-bonf in Lage 2: erste Stufe ausdrücklich, zweite Stufe als gemeinsam normale Summen. Gibt (Wahl, Läufe) zurück."""
    quelle = FaktorQuelle(k, delta, rho, seed)
    wahl = np.empty(M, dtype=np.int64)
    laeufe = np.empty(M, dtype=np.int64)
    konstanten = None
    if verfahren == "rinott":
        konstanten = (K.rinott_h(k, n0, 0.95),)
    elif verfahren == "nsgs":
        konstanten = NS.konstanten(k, n0)[:2]
    elif verfahren in ("nm_sph", "nm_bonf"):
        konstanten = (NM.konstante(verfahren[3:], k, n0),)
    else:
        raise ValueError(f"kein zweistufiges Verfahren: {verfahren}")
    schritt = max(1, min(block, 400_000 // (k * n0)))
    for a in range(0, M, schritt):
        teil = slice(a, min(a + schritt, M))
        wdh = wdh0 + np.arange(teil.start, teil.stop, dtype=np.int64)
        x = Q.block(quelle, wdh, k, 0, n0)
        gueltig = None
        if verfahren == "rinott":
            m1, v = RI.kennwerte(x)
            n = RI.umfang(v, konstanten[0], delta, n0)
        elif verfahren == "nsgs":
            m1, v = RI.kennwerte(x)
            t, h = konstanten
            gueltig = NS.nsgs_streiche(m1, v, n0, t, delta)
            n = NS.nsgs_umfang(v, gueltig, h, delta, n0)
        else:
            v = NM.streuung(verfahren[3:], x)
            n = np.repeat(NM.nm_umfang(v, konstanten[0], delta, n0)[:, None], k, axis=1)
        summe = x.sum(axis=2) + zweite_summen(n - n0, k, delta, rho, seed, wdh)
        wahl[teil] = RI.waehle(summe / n, RI.gleichstand_zahlen(tie_seed, wdh, k), gueltig=gueltig)
        laeufe[teil] = n.sum(axis=1)
    return wahl, laeufe
