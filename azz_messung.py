"""Messen: ein Verfahren über viele Wiederholungen der ganzen Auswahl, Abstimmen von n0, Faktor und gleich verteiltes Budget.

Zähleinheit: Läufe je Auswahl, über alle Varianten summiert, erste Stufe mitgezählt. PCS: Anteil der Wiederholungen, in denen die beste gewählt wurde;
PGS(δ): eine Variante weniger als δ hinter der besten. **Faktor** = mittlere Läufe desselben Verfahrens mit unabhängigen Läufen ÷ mit gemeinsamen, gleiches δ.
Abstimmen („abgestimmt“): n0 aus `RASTER`, je Verfahren und je Schema (unabhängig, gemeinsam) getrennt, so gewählt, dass die mittlere Zahl der Läufe am
kleinsten ist, auf einem eigenen Zufalls-Seed. Alle Verfahren bekommen dieselbe Hilfe."""

import numpy as np

import azz_kn as KN
import azz_konstanten as K
import azz_nm as NM
import azz_nsgs as NS
import azz_quellen as Q
import azz_rinott as RI

VERFAHREN = ("kn", "nsgs", "rinott", "nm_sph", "nm_bonf")
ZWEISTUFIG = ("nsgs", "rinott", "nm_sph", "nm_bonf")
RASTER = (5, 10, 20, 40, 80, 160, 320, 640, 1280)
ERWEITERUNG = (2560, 5120)
ALPHA = 0.05
TOL = 1e-9


def gute_menge(mu, delta: float):
    """Varianten, die weniger als δ hinter der besten liegen (die beste gehört dazu). Genau δ dahinter zählt nicht."""
    mu = np.asarray(mu, dtype=np.float64)
    beste = mu.max()
    return (mu > beste - delta + TOL) | (mu >= beste - TOL)


def laufe(verfahren: str, quelle, M: int, k: int, delta: float, n0: int, wdh0: int = 0, tie_seed: int = 0, **kw):
    """Ein Verfahren M-mal; Ergebnisobjekt mit `.wahl` und `.laeufe`."""
    if verfahren == "kn":
        return KN.kn(quelle, M, k, delta, n0, ALPHA, wdh0=wdh0, tie_seed=tie_seed, **kw)
    if verfahren == "rinott":
        return RI.rinott(quelle, M, k, delta, n0, ALPHA, wdh0=wdh0, tie_seed=tie_seed, **kw)
    if verfahren == "nsgs":
        return NS.nsgs(quelle, M, k, delta, n0, ALPHA, wdh0=wdh0, tie_seed=tie_seed, **kw)
    if verfahren in ("nm_sph", "nm_bonf"):
        return NM.nm(quelle, M, k, delta, n0, verfahren[3:], ALPHA, wdh0=wdh0, tie_seed=tie_seed, **kw)
    raise ValueError(f"unbekanntes Verfahren: {verfahren}")


def zaehlung(ergebnis, wahr, delta: float) -> dict:
    """Mittlere Läufe (mit Standardfehler), richtige Wahlen x, gute Wahlen y, Wiederholungen M, mittlere Opportunitätskosten."""
    wahr = np.asarray(wahr, dtype=np.float64)
    laeufe = ergebnis.laeufe.astype(np.float64)
    M = laeufe.size
    x = int(np.sum(wahr[ergebnis.wahl] >= wahr.max() - TOL))
    y = int(np.sum(gute_menge(wahr, delta)[ergebnis.wahl]))
    return {"laeufe": float(laeufe.mean()), "se": float(laeufe.std(ddof=1) / np.sqrt(M)) if M > 1 else 0.0, "x": x, "y": y, "M": int(M),
            "eoc": float(np.mean(wahr.max() - wahr[ergebnis.wahl]))}


def messe(verfahren: str, quelle, wahr, delta: float, n0: int, M: int, wdh0: int = 0, **kw) -> dict:
    return zaehlung(laufe(verfahren, quelle, M, len(wahr), delta, n0, wdh0=wdh0, **kw), wahr, delta)


def laeufe_stufe1(verfahren: str, quelle, M: int, k: int, delta: float, n0: int, wdh0: int = 0) -> np.ndarray:
    """Läufe je Wiederholung eines zweistufigen Verfahrens; sie stehen nach der ersten Stufe fest (die zweite wird dafür nicht gezogen)."""
    aus = np.empty(M, dtype=np.int64)
    schritt = max(1, 1_000_000 // (k * max(n0, k)))
    if verfahren == "rinott":
        h = K.rinott_h(k, n0, 1.0 - ALPHA)
    elif verfahren == "nsgs":
        t, h, _ = NS.konstanten(k, n0, ALPHA)
    elif verfahren in ("nm_sph", "nm_bonf"):
        c = NM.konstante(verfahren[3:], k, n0, ALPHA)
    else:
        raise ValueError(f"kein zweistufiges Verfahren: {verfahren}")
    for a in range(0, M, schritt):
        teil = slice(a, min(a + schritt, M))
        x = Q.block(quelle, wdh0 + np.arange(teil.start, teil.stop, dtype=np.int64), k, 0, n0)
        if verfahren in ("nm_sph", "nm_bonf"):
            aus[teil] = k * NM.nm_umfang(NM.streuung(verfahren[3:], x), c, delta, n0)
            continue
        m1, v = RI.kennwerte(x)
        if verfahren == "rinott":
            aus[teil] = RI.umfang(v, h, delta, n0).sum(axis=1)
        else:
            bleibt = NS.nsgs_streiche(m1, v, n0, t, delta)
            aus[teil] = NS.nsgs_umfang(v, bleibt, h, delta, n0).sum(axis=1)
    return aus


def abstimmen(verfahren: str, quelle, k: int, delta: float, M: int, raster=RASTER, erweiterung=ERWEITERUNG, abbruch: float = 3.0) -> dict:
    """Mittlere Läufe je n0 auf dem Abstimm-Seed (Quelle) und das sparsamste n0. Liegt die Wahl am oberen Rand des Rasters, wird es um die Werte der
    Erweiterung verlängert, solange die Wahl am Rand bleibt. Bei KN wird abgebrochen, sobald die Läufe auf mehr als das `abbruch`-Fache des bisher
    kleinsten Wertes steigen (die Kosten der ersten Stufe allein wachsen dann weiter). `rand`: die Wahl liegt am unteren oder am letzten geprüften Wert."""
    je = {}

    def pruefe(n0):
        if verfahren == "kn":
            je[n0] = float(KN.kn(quelle, M, k, delta, n0, ALPHA).laeufe.mean())
        else:
            je[n0] = float(laeufe_stufe1(verfahren, quelle, M, k, delta, n0).mean())

    for n0 in raster:
        pruefe(n0)
        if verfahren == "kn" and je[n0] > abbruch * min(je.values()):
            break
    for n0 in erweiterung:
        if min(je, key=je.get) != max(je):
            break
        pruefe(n0)
    n0 = min(je, key=je.get)
    return {"n0": int(n0), "laeufe_je_n0": {str(a): round(b, 1) for a, b in je.items()}, "rand": bool(n0 in (raster[0], max(je)))}


# --- gleich verteiltes Budget ------------------------------------------------------------------------------------------------------------------

def gleichverteilung(ertrag, gemeinsam: bool, wahr, delta: float, n_max: int, M: int, seed: int, ziel_pgs: float = 0.95, ziel_eoc: float = 0.1,
                     block: int = 500) -> dict:
    """Jede Variante bekommt n Läufe, gewählt wird das größte Mittel. Gibt das kleinste n (je Variante) zurück, ab dem PGS(δ) >= ziel_pgs bzw. die
    erwarteten Opportunitätskosten <= ziel_eoc sind (None, wenn bis n_max nicht erreicht), dazu die Kurven."""
    quelle = Q.VorratQuelle(ertrag, seed, gemeinsam=gemeinsam)
    k = ertrag.shape[1]
    wahr = np.asarray(wahr, dtype=np.float64)
    gut = gute_menge(wahr, delta)
    treffer = np.zeros(n_max)
    verlust = np.zeros(n_max)
    for a in range(0, M, block):
        wdh = np.arange(a, min(a + block, M))
        x = Q.block(quelle, wdh, k, 0, n_max)                    # (m, k, n_max)
        summe = np.cumsum(x, axis=2)
        wahl = summe.argmax(axis=1)                              # (m, n_max); Gleichstände haben bei stetigen Läufen keine Bedeutung
        treffer += gut[wahl].sum(axis=0)
        verlust += (wahr.max() - wahr[wahl]).sum(axis=0)
    pgs, eoc = treffer / M, verlust / M

    def erstes(ok):
        nach = np.flatnonzero(~ok)
        i = 0 if nach.size == 0 else int(nach[-1]) + 1           # ab hier durchgehend erfüllt
        return None if i >= ok.size else i + 1

    return {"n_pgs": erstes(pgs >= ziel_pgs), "n_eoc": erstes(eoc <= ziel_eoc), "pgs": pgs, "eoc": eoc}
