# Kopie von auswahlzusage-demo/asz_kn.py; geändert ist nur der Präfix (geprüft in tests/test_kopien.py).
"""KN (Kim und Nelson), fortlaufend aussiebendes Verfahren; größerer Ertrag ist besser, vektorisiert über M Wiederholungen.

Regel in der Fassung von Kim/Nelson, WSC 2007 (Standardfall c = 1):
1. η = ½·[(2α/(k−1))^(−2/(n0−1)) − 1], h² = 2·η·(n0−1).
2. n0 Läufe je Variante; für jedes Paar die Varianz S²_il der Differenzen aus der ersten Stufe (wird nicht aktualisiert).
3. Aussieben bei r Läufen: i bleibt, wenn Mittel_i(r) >= Mittel_l(r) − W_il(r) für alle noch aktiven l ≠ i,
   mit W_il(r) = max{0, δ/(2r)·(h²·S²_il/δ² − r)}. Ausgeschieden wird gleichzeitig.
4. Ist nur noch eine Variante übrig, ist sie gewählt. Sind dagegen alle Grenzen W_il(r) unter den noch aktiven Varianten null (r >= h²·S²_il/δ²) und
   trotzdem mehrere aktiv, so haben diese exakt gleiche Mittel (sonst hätte Schritt 3 weiter ausgesiebt): Die Fortsetzungsbereiche sind geschlossen, das
   Verfahren ist zu Ende, und unter ihnen entscheidet der Zufall mit gleichen Wahrscheinlichkeiten (so hier festgelegt; die Zufallszahlen hängen wie bei
   Rinott an tie_seed, Wiederholung und Variante). Das ist kein Abbruch. Sonst je ein weiterer Lauf für jede aktive Variante.
   Bei Beobachtungen mit stetiger Verteilung haben zwei Varianten nur dann exakt gleiche Summen, wenn ihre Läufe identisch sind (praktisch).

Zugesagt ist die PCS ≥ 1−α, wenn die beste mindestens δ vorn liegt (je Variante normal; gemeinsame Zufallszahlen sind erlaubt). Eine Zusage für die
gute Wahl (PGS) gibt es hier nicht. Die Spur je Schritt (für eine einzelne Wiederholung) wird auf Wunsch mitgeschrieben."""

from dataclasses import dataclass, field

import numpy as np

import azz_quellen as Q
import azz_rinott as RI

PUFFER = 64            # Standard für `vorauslesen`: so viele Beobachtungen je Variante werden blockweise im Voraus gezogen


@dataclass
class KNErgebnis:
    wahl: np.ndarray              # (M,)
    N: np.ndarray                 # (M, k)  Läufe je Variante bis zum Ausscheiden bzw. Ende
    abgeschnitten: np.ndarray     # (M,)    True: bei max_r abgebrochen, bestes Mittel unter den aktiven gewählt
    h2: float
    n0: int
    delta: float
    S2: np.ndarray | None = None  # (k, k) Paarvarianzen der ersten Stufe (nur bei spur=True, M = 1)
    spur: list = field(default_factory=list)

    @property
    def laeufe(self) -> np.ndarray:
        return self.N.sum(axis=1)


def kn_h2(k: int, n0: int, alpha: float = 0.05) -> float:
    """h² = 2·η·(n0−1) mit η = ½·[(2α/(k−1))^(−2/(n0−1)) − 1]."""
    if k < 2 or n0 < 2:
        raise ValueError("KN verlangt k >= 2 und n0 >= 2")
    eta = 0.5 * ((2.0 * alpha / (k - 1)) ** (-2.0 / (n0 - 1)) - 1.0)
    return 2.0 * eta * (n0 - 1)


def differenz_varianzen(x1):
    """S²_il für alle Paare aus der ersten Stufe; x1 hat die Form (M, k, n0), das Ergebnis (M, k, k)."""
    n0 = x1.shape[-1]
    z = x1 - x1.mean(axis=-1, keepdims=True)
    cov = np.einsum("min,mln->mil", z, z) / (n0 - 1)
    v = np.einsum("mii->mi", cov)
    return np.maximum(v[:, :, None] + v[:, None, :] - 2.0 * cov, 0.0)


def kn_grenze(S2, r: int, h2: float, delta: float):
    """W_il(r) = max{0, δ/(2r)·(h²·S²_il/δ² − r)} auf dem Maßstab der Mittel."""
    return np.maximum(0.0, delta / (2.0 * r) * (h2 * np.asarray(S2) / (delta * delta) - r))


def kn_schritt(summen, aktiv, rW):
    """Ein Aussiebschritt auf dem Maßstab der Summen (r·Mittel): i scheidet aus, wenn für ein aktives l gilt: Summe_l − Summe_i > r·W_il.

    summen, aktiv: (m, a); rW: (m, a, a) = r·W_il. Gibt die neue Aktivmaske zurück."""
    schlaegt = (summen[:, None, :] - rW) > summen[:, :, None]          # [m, i, l]: l schlägt i
    raus = (schlaegt & aktiv[:, None, :]).any(axis=2) & aktiv
    return aktiv & ~raus


def groesstes_aktives(A, aktiv):
    """Je Zeile der größte Wert A = h²·S²/(2δ) unter den Paaren aktiver Varianten; A: (m, a, a), aktiv: (m, a)."""
    return np.where(aktiv[:, :, None] & aktiv[:, None, :], A, 0.0).max(axis=(1, 2))


def geschlossen(anzahl, groesstes_A, r: int, delta: float):
    """Je Zeile: mehrere Varianten sind noch aktiv, aber alle Grenzen unter ihnen sind null (r·W = max(0, A − δ·r/2) = 0 auch für das größte A).

    Nach dem Aussiebschritt liegen diese Varianten exakt gleichauf; nach Schritt 4 entscheidet der Zufall."""
    return (anzahl > 1) & (groesstes_A - delta * r / 2.0 <= 0.0)


def kn(quelle, M: int, k: int, delta: float, n0: int, alpha: float = 0.05, max_r: int = 1_000_000,
       wdh0: int = 0, tie_seed: int = 0, spur: bool = False, stueck: int | None = None, vorauslesen: int = PUFFER) -> KNErgebnis:
    """M Wiederholungen von KN mit den Beobachtungen aus `quelle`; Wiederholung m benutzt den Schlüssel wdh0 + m.

    `vorauslesen`: Beobachtungen je Zelle, die in einem Block aus der Quelle geholt werden (nie über max_r). Das ändert nur, wie viel die Quelle
    rechnet und wie viel Speicher gebraucht wird, nicht die Wahl und nicht die gezählten Läufe. Ein kleiner Wert lohnt bei teuren Quellen."""
    if spur and M != 1:
        raise ValueError("die Spur gibt es nur für eine einzelne Wiederholung")
    if vorauslesen < 1:
        raise ValueError("vorauslesen muss mindestens 1 sein")
    h2 = kn_h2(k, n0, alpha)
    wahl = np.full(M, -1, dtype=np.int64)
    N = np.zeros((M, k), dtype=np.int64)
    abg = np.zeros(M, dtype=bool)
    ergebnis = KNErgebnis(wahl, N, abg, h2, n0, delta)
    gruppe = stueck or max(1, min(M, 2_000_000 // max(k * k, 1), 1_000_000 // max(k * n0, 1)))
    for g0 in range(0, M, gruppe):
        ids = np.arange(g0, min(g0 + gruppe, M))
        _kn_gruppe(quelle, ids, wdh0 + ids, k, delta, n0, h2, max_r, tie_seed, ergebnis, spur, vorauslesen)
    return ergebnis


def _kn_gruppe(quelle, ids, wdh, k, delta, n0, h2, max_r, tie_seed, erg, spur, vorauslesen):
    x = Q.block(quelle, wdh, k, 0, n0)                       # (m, k, n0)
    S2 = differenz_varianzen(x)
    if spur:
        erg.S2 = S2[0].copy()
    summe = x.sum(axis=2)
    m = ids.size
    spalten = np.tile(np.arange(k), (m, 1))                   # welche Variante steht in welcher Spalte
    aktiv = np.ones((m, k), dtype=bool)
    # r·W_il(r) = max(0, h²·S²/(2δ) − δ·r/2)
    A = h2 * S2 / (2.0 * delta)
    u = RI.gleichstand_zahlen(tie_seed, wdh, k)
    r = n0
    puffer, pstart = None, 0
    gross = groesstes_aktives(A, aktiv)                       # (m,); ändert sich nur, wenn eine Variante ausscheidet

    def schritt():
        nonlocal aktiv
        rW = np.maximum(0.0, A - delta * r / 2.0)
        neu = kn_schritt(summe, aktiv, rW)
        raus = aktiv & ~neu
        if spur:
            mittel = np.full(erg.N.shape[1], np.nan)
            mittel[spalten[0][aktiv[0]]] = summe[0][aktiv[0]] / r
            erg.spur.append({"r": r, "aktiv": [int(s) for s in spalten[0][aktiv[0]]], "mittel": mittel,
                             "ausgeschieden": [int(s) for s in spalten[0][raus[0]]]})
        if raus.any():
            mi, ci = np.nonzero(raus)
            erg.N[ids[mi], spalten[mi, ci]] = r
            z = np.unique(mi)
            gross[z] = groesstes_aktives(A[z], neu[z])
        aktiv = neu

    def abschliessen(fertig, alle):
        zi = np.nonzero(fertig)[0]
        if zi.size == 0:
            return
        werte = np.where(aktiv[zi], summe[zi] / r, -np.inf)
        # Gleichstand: Zufallszahlen in der Spaltenordnung mitführen
        col = RI.waehle(werte, u[zi[:, None], spalten[zi]], gueltig=aktiv[zi])
        erg.wahl[ids[zi]] = spalten[zi, col]
        zeile, sp = np.nonzero(aktiv[zi])
        erg.N[ids[zi][zeile], spalten[zi][zeile, sp]] = r
        if alle:
            erg.abgeschnitten[ids[zi]] = True
        aktiv[zi] = False       # beendet: bleibt bis zum Verdichten im Stapel, darf aber nicht weiter ausgesiebt werden (N stünde sonst falsch)

    if r >= 2:
        schritt()
    lebt = np.ones(m, dtype=bool)

    while True:
        anzahl = aktiv.sum(axis=1)
        fertig = lebt & ((anzahl <= 1) | geschlossen(anzahl, gross, r, delta))
        if fertig.any():
            abschliessen(fertig, False)
            lebt &= ~fertig
        if not lebt.any():
            return
        if r >= max_r:
            abschliessen(lebt, True)
            return
        # verdichten: fertige Wiederholungen und tote Spalten entfernen
        if lebt.sum() <= 0.8 * lebt.size:
            k_ = np.nonzero(lebt)[0]
            ids, wdh, summe, aktiv, spalten, A, u, gross = (a[k_] for a in (ids, wdh, summe, aktiv, spalten, A, u, gross))
            lebt = lebt[k_]
            if puffer is not None:
                puffer = puffer[k_]
        amax = int(aktiv[lebt].sum(axis=1).max())
        cols = aktiv.shape[1]
        if cols > 4 and amax <= 0.7 * cols:
            ordnung = np.argsort(~aktiv, axis=1, kind="stable")[:, :amax]
            zeilen = np.arange(ids.size)[:, None]
            summe, aktiv, spalten = summe[zeilen, ordnung], aktiv[zeilen, ordnung], spalten[zeilen, ordnung]
            A = A[zeilen[:, :, None], ordnung[:, :, None], ordnung[:, None, :]]
            if puffer is not None:
                puffer = puffer[zeilen[:, :, None], ordnung[:, :, None], np.arange(puffer.shape[2])[None, None, :]]
        # nächster Lauf (Index r) für jede aktive Zelle
        if puffer is None or r - pstart >= puffer.shape[2]:
            pstart = r
            J = (pstart + np.arange(min(vorauslesen, max_r - r), dtype=np.int64))[None, None, :]
            W = wdh[:, None, None]
            V = spalten[:, :, None]
            starts = quelle.starts(wdh[:, None], spalten)
            starts = np.broadcast_to(starts, spalten.shape)[:, :, None]
            puffer = quelle.aus_start(starts, V, J, W)
        y = puffer[:, :, r - pstart]
        summe = summe + np.where(aktiv, y, 0.0)
        r += 1
        schritt()
