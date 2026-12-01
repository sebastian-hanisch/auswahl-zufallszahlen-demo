"""Auswertung für die App: live gerechnete Läufe und Messungen, dazu die vorgerechneten Tabellen (`data/azz_tabellen.json`). Keine Streamlit-Aufrufe."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import azz_constants as C
import azz_frisch as F
import azz_kn as KN
import azz_lagen as L
import azz_messung as M
import azz_synchron as S
import azz_verdikte as VD
import azz_vorrat as W

TABELLEN = Path(__file__).resolve().parent / "data" / "azz_tabellen.json"


@lru_cache(maxsize=1)
def tabellen() -> dict:
    return json.loads(TABELLEN.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def vorrat() -> W.Vorrat:
    return W.lade()


def verteilung_aus_name(name: str):
    v = vorrat()
    return v.verteilungen[v.namen.index(name)]


@lru_cache(maxsize=1)
def pool_kennzahlen() -> dict:
    """Korrelationen, Differenzvarianzen und Greenhouse-Geisser-ε des Vorrats."""
    v = vorrat()
    korr = W.paar_korrelationen(v.kosten)
    d = W.differenz_varianz_matrix(v.kosten)
    off = d[np.triu_indices(v.k, 1)]
    streuungen = v.kosten.std(axis=0, ddof=1)
    i, j = v.index((3, 3, 4)), v.index((2, 4, 4))
    w = np.sort(v.wahrheit)
    zentriert = v.kosten[:, i] - v.kosten[:, i].mean()
    schiefe = float(np.mean(zentriert ** 3) / np.mean(zentriert ** 2) ** 1.5)
    return {"median": float(np.median(korr)), "min": float(korr.min()), "max": float(korr.max()), "negativ": int((korr < 0).sum()),
            "paare": int(korr.size), "diff_min": float(off.min()), "diff_max": float(off.max()), "diff_verhaeltnis": float(off.max() / off.min()),
            "eps": W.greenhouse_geisser(np.cov(v.kosten.T, ddof=1)), "streuung_min": float(streuungen.min()), "streuung_max": float(streuungen.max()),
            "rho_beste": float(np.corrcoef(v.kosten[:, i], v.kosten[:, j])[0, 1]), "s_334": float(streuungen[i]), "s_244": float(streuungen[j]),
            "faktor_beste": float((streuungen[i] ** 2 + streuungen[j] ** 2) / d[i, j]), "abstand_zweite": float(w[1] - w[0]),
            "abstand_dritte": float(w[2] - w[0]), "verschiebung_max": float(np.abs(v.verschiebung).max()),
            "verschiebung_name": v.namen[int(np.abs(v.verschiebung).argmax())], "schiefe_334": schiefe}


# --- Lagen ---------------------------------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=16)
def lage_daten(lage: str, delta):
    """(Erträge, wahre Erträge) für 'natur' oder eine Zuordnung ('wahr', 'groesste', 'kleinste') der ungünstigsten Lage."""
    v = vorrat()
    if lage == "natur":
        return v.ertrag(), v.wahrheit_ertrag()
    return L.unguenstig(v, lage, float(delta))


def bester_name(lage: str, delta) -> str:
    _, wahr = lage_daten(lage, delta)
    return vorrat().namen[int(np.argmax(wahr))]


# --- vorgerechnet ----------------------------------------------------------------------------------------------------------------------------------

def zelle(lage: str, delta, schema: str, verfahren: str, art: str) -> dict:
    return tabellen()["zellen"][f"{C.zelle_key(lage, delta)}|{schema}|{verfahren}"][art]


def faktor(lage: str, delta, verfahren: str, art: str) -> float:
    """Läufe unabhängig / Läufe gemeinsam, vorgerechnet."""
    return zelle(lage, delta, "unabhaengig", verfahren, art)["laeufe"] / zelle(lage, delta, "gemeinsam", verfahren, art)["laeufe"]


def abstimmung(lage: str, delta, schema: str, verfahren: str) -> dict:
    return tabellen()["abstimmung"][f"{C.zelle_key(lage, delta)}|{schema}|{verfahren}"]


def modus_zelle(modus: str, delta, verfahren: str, art: str) -> dict:
    return tabellen()["modi"][modus][f"{delta:g}|{verfahren}"][art]


def modus_faktor(modus: str, delta, verfahren: str, art: str) -> float:
    """Läufe unabhängig (Vorrat dieser Demo, eigene Zeilenindizes) / Läufe gemeinsam aus dem Vorrat der Stromregel."""
    return zelle("natur", delta, "unabhaengig", verfahren, art)["laeufe"] / modus_zelle(modus, delta, verfahren, art)["laeufe"]


def modus_korrelation(modus: str) -> dict:
    return tabellen()["modi"][modus]["korrelation"]


def gleich_faktoren(modus: str) -> dict:
    """Faktor bei gleich verteiltem Budget: nötige Schichten je Verteilung unabhängig / gemeinsam, je Ziel (None, wenn nicht erreicht)."""
    g = tabellen()["gleich"]
    u, m = g["unabhaengige_ziehung"], g[modus]
    return {ziel: (None if u[ziel] is None or m[ziel] is None else u[ziel] / m[ziel]) for ziel in ("n_pgs", "n_eoc")}


def synth(k: int, rho: float, verfahren: str) -> dict:
    return tabellen()["synth"][f"{k}|{rho:g}|{verfahren}"]


def frisch_zelle(schema: str, verfahren: str, delta) -> dict:
    return tabellen()["frisch"][f"{schema}|{verfahren}|{delta:g}"]


def frisch_vergleich(schema: str, verfahren: str, delta) -> dict:
    """Frische Messung gegen die Vorrats-Zelle mit demselben n0 (abgestimmt): Abweichungen in gemeinsamen Standardfehlern."""
    f = frisch_zelle(schema, verfahren, delta)
    p = zelle("natur", delta, schema, verfahren, "abg")
    se_l = float(np.hypot(f["se"], p["se"]))
    pf, pp = f["x"] / f["M"], p["x"] / p["M"]
    se_p = float(np.sqrt(pf * (1 - pf) / f["M"] + pp * (1 - pp) / p["M"]))
    return {"frisch": f, "vorrat": p, "z_laeufe": (f["laeufe"] - p["laeufe"]) / se_l if se_l > 0 else 0.0,
            "z_pcs": (pf - pp) / se_p if se_p > 0 else 0.0, "abweichung_laeufe": abs(f["laeufe"] / p["laeufe"] - 1.0)}


# --- der Lauf oben -----------------------------------------------------------------------------------------------------------------------------------

@dataclass
class Lauf:
    """Ein KN-Lauf aus dem Vorrat oder aus frisch simulierten Schichten, mit Spur."""
    delta: float
    n0: int
    gemeinsam: bool
    frisch: bool
    namen: list
    wahr: np.ndarray            # wahre Erträge (15,)
    ergebnis: KN.KNErgebnis
    schichten: int | None = None

    @property
    def wahl(self) -> int:
        return int(self.ergebnis.wahl[0])

    @property
    def laeufe(self) -> int:
        return int(self.ergebnis.laeufe[0])

    @property
    def runden(self) -> int:
        return int(self.ergebnis.N[0].max())

    def verblieben(self) -> list[int]:
        """Verteilungen, die nach dem letzten Prüfschritt noch dabei waren."""
        letzte = self.ergebnis.spur[-1]
        return [i for i in letzte["aktiv"] if i not in letzte["ausgeschieden"]]

    def gleichauf(self) -> int:
        """Wie viele Verteilungen am Ende exakt gleichauf lagen, sodass der Zufall entschieden hat (0: eine blieb übrig, oder Abbruch)."""
        n = len(self.verblieben())
        return n if n > 1 and not bool(self.ergebnis.abgeschnitten[0]) else 0

    def abstand(self) -> float:
        """Erwartete Mehrkosten der gewählten Verteilung gegenüber der besten (exakt)."""
        return float(self.wahr.max() - self.wahr[self.wahl])

    def pruefe(self) -> list[str]:
        """Unabhängige Regelprüfung an der Spur: jede gestrichene Verteilung lag hinter einer aktiven um mehr als W (Summenmaßstab)."""
        fehler = []
        e = self.ergebnis
        for s in e.spur:
            r, aktiv, mittel = s["r"], s["aktiv"], s["mittel"]
            for i in aktiv:
                schlaegt = any(mittel[i] < mittel[l] - KN.kn_grenze(e.S2[i, l], r, e.h2, self.delta) - 1e-9 for l in aktiv if l != i)
                if schlaegt != (i in s["ausgeschieden"]):
                    fehler.append(f"Aussiebregel bei r = {r}, Verteilung {self.namen[i]}")
        if len(e.spur) and self.gleichauf():          # mehrere am Ende: nur erlaubt, wenn alle Grenzen zwischen ihnen null und die Mittel gleich sind
            rest, r, mittel = self.verblieben(), e.spur[-1]["r"], e.spur[-1]["mittel"]
            offen = any(KN.kn_grenze(e.S2[i, o], r, e.h2, self.delta) > 1e-9 for i in rest for o in rest if o != i)
            if offen or len({float(mittel[i]) for i in rest}) > 1:
                fehler.append("der Lauf endet mit mehr als einer Verteilung")
        return fehler

    def verdikt(self):
        gut = bool(M.gute_menge(self.wahr, self.delta)[self.wahl])
        ist_beste = bool(self.wahr[self.wahl] >= self.wahr.max() - M.TOL)
        return VD.verdikt_lauf(self.laeufe, self.runden, self.namen[self.wahl], ist_beste, self.abstand(), gut, self.delta,
                               bool(self.ergebnis.abgeschnitten[0]), self.frisch, self.gleichauf())


def streichungen(lauf: Lauf) -> list[dict]:
    """Je Streichung eines KN-Laufs: bei welchem r, wer, gegen wen (die Verteilung mit der größten Überschreitung), Rückstand der Mittel, Grenze W,
    Varianz der Paardifferenz aus der ersten Stufe, danach noch dabei und die bis dahin verbrauchten Läufe aller Verteilungen."""
    e = lauf.ergebnis
    zeilen = []
    bisher, r_vorher = 0, 0
    for s in e.spur:
        r, aktiv, mittel = s["r"], s["aktiv"], s["mittel"]
        bisher += len(aktiv) * (r - r_vorher)
        r_vorher = r
        for v in s["ausgeschieden"]:
            ueber = {a: (mittel[a] - mittel[v]) - float(KN.kn_grenze(e.S2[v, a], r, e.h2, lauf.delta)) for a in aktiv if a != v}
            gegen = max(ueber, key=ueber.get)
            zeilen.append({"r": r, "gestrichen": lauf.namen[v], "gegen": lauf.namen[gegen], "rueckstand": float(mittel[gegen] - mittel[v]),
                           "grenze": float(KN.kn_grenze(e.S2[v, gegen], r, e.h2, lauf.delta)), "varianz": float(e.S2[v, gegen]),
                           "dabei": len(aktiv) - len(s["ausgeschieden"]), "laeufe_bisher": bisher})
    return zeilen


def ein_lauf(delta, n0: int, gemeinsam: bool, seed: int, frisch: bool = False) -> Lauf:
    v = vorrat()
    if frisch:
        q = F.quelle(seed, gemeinsam)
    else:
        q = W.ziehquelle(v.ertrag(), seed, gemeinsam)
    e = KN.kn(q, 1, v.k, float(delta), n0, C.ALPHA, max_r=C.PRIM_MAX_R, spur=True)
    return Lauf(float(delta), n0, gemeinsam, frisch, v.namen, v.wahrheit_ertrag(), e, q.schichten if frisch else None)


def kern_live(delta, n0: int, seed: int, M_: int = C.LIVE_M) -> dict:
    """KN an der Anlage wie sie ist, M_ Wiederholungen je Schema aus dem Vorrat."""
    v = vorrat()
    aus = {}
    for schema in C.SCHEMATA:
        q = W.ziehquelle(v.ertrag(), seed, schema == "gemeinsam")
        aus[schema] = M.messe("kn", q, v.wahrheit_ertrag(), float(delta), n0, M_, wdh0=1)
    aus["faktor"] = aus["unabhaengig"]["laeufe"] / aus["gemeinsam"]["laeufe"]
    return aus


# --- Experiment 1 und 3: frisch simulierte Zeilen -----------------------------------------------------------------------------------------------------

def _live_laeufe(zeilen: int):
    return C.LIVE_LAUF_OFFSET + np.arange(zeilen, dtype=np.int64)


def paar(name_a: str, name_b: str, seed: int, zeilen: int = C.LIVE_ZEILEN) -> dict:
    """`zeilen` frisch simulierte Schichten zweier Verteilungen mit gemeinsamen Zufallszahlen (je Zweck)."""
    a, b = verteilung_aus_name(name_a), verteilung_aus_name(name_b)
    kosten = S.simuliere(_live_laeufe(zeilen), [a, b], seed, "je_zweck")["kosten"]
    x, y = kosten[:, 0], kosten[:, 1]
    vx, vy = float(x.var(ddof=1)), float(y.var(ddof=1))
    vd = float((x - y).var(ddof=1))
    gleich = name_a == name_b
    rho = 1.0 if gleich else float(np.corrcoef(x, y)[0, 1])
    f = None if gleich or vd == 0.0 else (vx + vy) / vd
    return {"x": x, "y": y, "rho": rho, "var_x": vx, "var_y": vy, "var_diff": vd, "faktor": f, "gleich": gleich}


def modus_live(modus: str, seed: int, zeilen: int = C.LIVE_ZEILEN) -> dict:
    """Korrelationen aller Verteilungspaare aus frisch simulierten Schichten einer Stromregel (unverschoben)."""
    kosten = S.simuliere(_live_laeufe(zeilen), vorrat().verteilungen, seed, modus)["kosten"]
    korr = W.paar_korrelationen(kosten)
    return {"korr": korr, "median": float(np.median(korr)), "min": float(korr.min()), "max": float(korr.max()), "zeilen": zeilen}


# --- Experiment 2 -------------------------------------------------------------------------------------------------------------------------------------

def n0_fuer(lage: str, delta, schema: str, verfahren: str, art: str) -> int:
    return C.N0_STANDARD if art == "std" else abstimmung(lage, delta, schema, verfahren)["n0"]


def einzel_laeufe(lage: str, delta, art: str, seed: int, verfahren=C.VERFAHREN) -> list[dict]:
    """Je Verfahren und Schema eine einzelne Auswahl aus dem Vorrat."""
    ertrag, wahr = lage_daten(lage, delta)
    namen = vorrat().namen
    zeilen = []
    for v in verfahren:
        eintrag = {"verfahren": v}
        for schema in C.SCHEMATA:
            n0 = n0_fuer(lage, delta, schema, v, art)
            q = W.ziehquelle(ertrag, seed, schema == "gemeinsam")
            kw = {"max_r": C.PRIM_MAX_R} if v == "kn" else {}
            e = M.laufe(v, q, 1, len(wahr), float(delta), n0, **kw)
            w = int(e.wahl[0])
            eintrag[schema] = {"laeufe": int(e.laeufe[0]), "wahl": namen[w], "richtig": bool(wahr[w] >= wahr.max() - M.TOL),
                               "gut": bool(M.gute_menge(wahr, float(delta))[w]), "n0": n0}
        zeilen.append(eintrag)
    return zeilen


def live_faktor(lage: str, delta, art: str, verfahren: str, seed: int, M_: int = C.LIVE_M) -> dict:
    """M_ Wiederholungen eines Verfahrens live, beide Schemata."""
    ertrag, wahr = lage_daten(lage, delta)
    aus = {}
    for schema in C.SCHEMATA:
        n0 = n0_fuer(lage, delta, schema, verfahren, art)
        q = W.ziehquelle(ertrag, seed, schema == "gemeinsam")
        aus[schema] = M.messe(verfahren, q, wahr, float(delta), n0, M_)
    aus["faktor"] = aus["unabhaengig"]["laeufe"] / aus["gemeinsam"]["laeufe"]
    return aus


# --- Experiment 4 -------------------------------------------------------------------------------------------------------------------------------------

def lage_schluessel(lage: str, zuordnung: str) -> str:
    """'natur' bzw. die Zuordnung bei der konstruierten Lage."""
    return "natur" if lage == "natur" else zuordnung


def e4_zellen(schluessel: str, delta, art: str) -> dict:
    """{verfahren: {schema: Zelle, 'faktor': ...}} der vorgerechneten Werte einer Lage."""
    aus = {}
    for v in C.VERFAHREN:
        aus[v] = {s: zelle(schluessel, delta, s, v, art) for s in C.SCHEMATA}
        aus[v]["faktor"] = faktor(schluessel, delta, v, art)
    return aus


def heatmap_daten() -> dict:
    v = vorrat()
    return {"namen": v.namen, "var": W.differenz_varianz_matrix(v.kosten), "eps": pool_kennzahlen()["eps"],
            "mittel": L.mittlere_differenzvarianz(v)}


# --- Experiment 5 -------------------------------------------------------------------------------------------------------------------------------------

def e5_live(rho: float, seed: int, M_: int = C.E5_LIVE_M) -> dict:
    """Rinott und NSGS bei k = 2, live: erste Stufe ausdrücklich, zweite Stufe als gemeinsam normale Summen."""
    aus = {}
    mu = L.faktor_mittel(2, C.SYNTH_DELTA)
    for v in ("rinott", "nsgs"):
        wahl, laeufe = L.zweistufig_faktor(v, M_, 2, C.SYNTH_DELTA, rho, C.SYNTH_N0, seed)
        aus[v] = {"x": int(np.sum(mu[wahl] >= mu.max() - M.TOL)), "M": M_, "laeufe": float(laeufe.mean())}
    return aus


