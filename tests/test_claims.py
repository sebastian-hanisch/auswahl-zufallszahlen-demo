"""Jede Zahl der README (und der festen App-Texte) wird nachgerechnet. Exakte Werte werden neu gerechnet; gemessene Werte werden aus der eingefrorenen Tabelle
gelesen, deren Prüflauf eine Teilmenge neu rechnet (tests/test_daten.py). Zufallsabhängige Live-Werte stehen als Band."""

import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pytest

import azz_beispiele as BSP
import azz_constants as C
import azz_evaluation as ev
import azz_kn as KN
import azz_messung as M
import azz_vehikel as V
import azz_verdikte as VD
import azz_vorrat as W
from azz_format import anteil, ganz, kurz, zahl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
README = (ROOT / "README.md").read_text(encoding="utf-8")
README_FLACH = re.sub(r"\s+", " ", README)
APP = (ROOT / "app.py").read_text(encoding="utf-8")
TAB = ev.tabellen()
K = ev.pool_kennzahlen()


def steht(*teile):
    for t in teile:
        assert re.sub(r"\s+", " ", t) in README_FLACH, t


def f(x, s=2):
    return zahl(x, s)


def p(x, s=1):
    return f(100 * x, s)


def fak(lage, d, v, art):
    return ev.faktor(lage, d, v, art)


def z(lage, d, s, v, art):
    return ev.zelle(lage, d, s, v, art)


def pcs(lage, d, s, v, art):
    c = z(lage, d, s, v, art)
    return c["x"] / c["M"]


def spanne(werte, s=2):
    return f"{f(min(werte), s)} bis {f(max(werte), s)}"


# --- Modell und Vorrat ----------------------------------------------------------------------------------------------------------------------------
def test_exakte_kosten_und_schiefe():
    w = {s: V.wahrheit(s) for s in [(3, 3, 4), (2, 4, 4), (2, 3, 5)]}
    steht(f"beste (3,3,4) mit {f(w[3, 3, 4], 3)}", f"(2,4,4) mit +{f(w[2, 4, 4] - w[3, 3, 4], 3)} und (2,3,5) mit +{f(w[2, 3, 5] - w[3, 3, 4], 3)}")
    steht(f"Schiefe von (3,3,4): {f(K['schiefe_334'], 1)}")
    steht(f"besten Verteilungen liegen {f(K['abstand_zweite'], 3)} auseinander")


def test_vorrat_kennzahlen():
    steht(f"{f(W.DATEI.stat().st_size / 1e6, 1)} MB", f"Verschiebung {f(K['verschiebung_max'])} Kosteneinheiten bei {K['verschiebung_name']}",
          f"Streuungen ({f(K['streuung_min'], 1)} bis {f(K['streuung_max'], 1)})")
    steht(f"| {f(K['min'], 3)} bis {f(K['max'], 4)}, Median {f(K['median'], 3)}, keine negativ |")
    assert K["negativ"] == 0 and K["paare"] == 105
    steht(f"Korrelation {f(K['rho_beste'], 3)}, Streuungen {f(K['s_334'], 1)} und {f(K['s_244'], 1)}; die Varianz der Differenz ist {f(K['faktor_beste'], 1)}-mal kleiner")


def test_sphaerizitaet():
    steht(f"reicht von {f(K['diff_min'], 1)} bis {ganz(K['diff_max'])} (Verhältnis {ganz(K['diff_verhaeltnis'])}), Greenhouse-Geisser-ε = {f(K['eps'], 3)}")


def test_sphaerizitaet_ist_auch_ohne_kopplung_verletzt():
    """Unabhängig ist Var(X_i − X_l) = s_i² + s_l²; bei Streuungen von 23,8 bis 56,6 sind diese Summen sehr verschieden."""
    s2 = np.sort(ev.vorrat().kosten.var(axis=0, ddof=1))
    assert (s2[-1] + s2[-2]) / (s2[0] + s2[1]) > 4


def test_drei_lkw():
    zw, lk = BSP.tabelle()
    steht(f"A braucht unter beiden Regeln {ganz(zw['a']['lkw_minuten'])} Lkw-Minuten (Austritte 15, 16, 20)",
          f"„je Zweck“ gibt {ganz(zw['b']['lkw_minuten'])} Lkw-Minuten, „je Lkw“ {ganz(lk['b']['lkw_minuten'])}")


def test_seeds():
    steht("getrennte Seeds (1001, 2002, 3003, 4004, 5005), der Vorrat den Seed 30")
    assert (C.ABSTIMM_SEED, C.MESS_SEED, C.FRISCH_SEED, C.SYNTH_SEED, C.GLEICH_SEED, W.VORRAT_SEED) == (1001, 2002, 3003, 4004, 5005, 30)


def test_raster_und_wiederholungen():
    assert M.RASTER == (5, 10, 20, 40, 80, 160, 320, 640, 1280) and M.ERWEITERUNG == (2560, 5120)
    for a in TAB["abstimmung"].values():
        assert a["n0"] <= 5120
    for d in C.DELTA_LKW:
        assert z("natur", d, "gemeinsam", "kn", "std")["M"] == 2000
        assert z("natur", d, "gemeinsam", "nsgs", "std")["M"] == 4000
    assert z("natur", 2, "gemeinsam", "rinott", "std")["M"] == 2000 and z("natur", 2, "unabhaengig", "nm_sph", "std")["M"] == 2000
    assert z("groesste", 5, "gemeinsam", "nm_sph", "std")["M"] == 10_000


def test_wiederholungen_beim_abstimmen_und_gleich_verteilt():
    import azz_make_tables as T

    assert T.m_abstimmen("kn") == 200 and {T.m_abstimmen(v) for v in M.ZWEISTUFIG} == {2000}
    steht("zweistufige Verfahren 2 000 Wiederholungen der ersten Stufe, KN 200 Auswahlen")
    steht("(20 000 Wiederholungen)", "Je Stromregel 20 000 Schichten")
    assert {TAB["gleich"][m]["M"] for m in C.MODI} == {20_000}


# --- Kernaussage und Tabelle ----------------------------------------------------------------------------------------------------------------------
def test_kn_faktoren_der_kernaussage():
    abg = [fak("natur", d, "kn", "abg") for d in C.DELTA_LKW]
    std = [fak("natur", d, "kn", "std") for d in C.DELTA_LKW]
    steht(f"{f(min(abg), 1)}- bis {f(max(abg), 1)}-mal weniger Läufe als KN mit", f"mit n0 = 20 für alle {f(min(std))}- bis {f(max(std))}-mal")
    steht(f"(δ = {max(C.DELTA_LKW)} bis {min(C.DELTA_LKW)}, n0 je Schema abgestimmt")
    pg = [p(pcs("natur", d, "gemeinsam", "kn", "abg")) for d in C.DELTA_LKW]
    pu = [p(pcs("natur", d, "unabhaengig", "kn", "abg")) for d in C.DELTA_LKW]
    steht(f"PCS gemeinsam {' / '.join(pg)} %, unabhängig {' / '.join(pu)} %")


def test_keine_schlechte_wahl_an_der_anlage_wie_sie_ist():
    gesehen, auswahlen, schlecht = set(), 0, 0
    for d in C.DELTA_LKW:
        for s in C.SCHEMATA:
            for v in C.VERFAHREN:
                for art in C.ARTEN:
                    c = z("natur", d, s, v, art)
                    if (d, s, v, c["n0"]) not in gesehen:
                        gesehen.add((d, s, v, c["n0"]))
                        auswahlen += c["M"]
                        schlecht += c["M"] - c["y"]
    assert schlecht == 0
    steht(f"kam in keiner der {ganz(auswahlen)} vorgerechneten Auswahlen dieser Anlage vor")


def test_tabelle_wer_nutzt_die_korrelation():
    namen = {"kn": "KN", "nsgs": "NSGS (außerhalb der Voraussetzung)", "rinott": "Rinott (außerhalb der Voraussetzung)",
             "nm_sph": "NM-sph (Voraussetzung verletzt)", "nm_bonf": "NM-bonf"}
    for v, name in namen.items():
        zellen = [f"{ganz(z('natur', d, 'gemeinsam', v, 'abg')['laeufe'])} ({f(fak('natur', d, v, 'abg'))})" for d in C.DELTA_LKW]
        steht(f"| {name} | " + " | ".join(zellen) + " |")
    steht("| KN **unabhängig** | " + " | ".join(ganz(z("natur", d, "unabhaengig", "kn", "abg")["laeufe"]) for d in C.DELTA_LKW) + " |")


def test_standardzeile_n0_20():
    kn = " / ".join(ganz(z("natur", d, "gemeinsam", "kn", "std")["laeufe"]) for d in C.DELTA_LKW)
    teile = {v: " / ".join(f(fak("natur", d, v, "std")) for d in C.DELTA_LKW) for v in C.VERFAHREN}
    steht(f"KN {kn} Läufe (Faktor {teile['kn']}); NSGS Faktor {teile['nsgs']}", f"NM-sph {teile['nm_sph']}; NM-bonf {teile['nm_bonf']}.")
    assert {f(fak("natur", d, "rinott", "std")) for d in C.DELTA_LKW} == {"0,99"}
    steht("Rinott 0,99;")


def test_rinott_und_nsgs_an_der_anlage_und_in_der_ungunstigen_lage():
    alle = [fak(lage, d, "rinott", art) for lage, d in C.alle_lagen() for art in C.ARTEN]
    steht(f"**Rinott:** {spanne(alle)}, an der Anlage wie sie ist und in der ungünstigsten Lage")
    nsgs = [fak("natur", d, "nsgs", "abg") for d in C.DELTA_LKW]
    std = [fak("natur", d, "nsgs", "std") for d in C.DELTA_LKW]
    steht(f"abgestimmt {spanne(nsgs)} (bei δ = 10 teurer, {f(nsgs[0])}; bei δ = 5 und 2 fast gleich, {f(nsgs[1])} und {f(nsgs[2])}); mit n0 = 20 teurer, {spanne(std)}")


def _lfc(v, art, d):
    return [fak(zz, d, v, art) for zz in C.ZUORDNUNGEN]


def test_ungunstige_lage_kn_und_nsgs():
    kn_abg = _lfc("kn", "abg", 5) + _lfc("kn", "abg", 2)
    kn_std = _lfc("kn", "std", 5) + _lfc("kn", "std", 2)
    steht(f"KN abgestimmt {f(min(kn_abg), 1)}- bis {f(max(kn_abg), 1)}-mal, mit n0 = 20 {f(min(kn_std), 1)}- bis {f(max(kn_std), 1)}-mal")
    n5, n2, ns = _lfc("nsgs", "abg", 5), _lfc("nsgs", "abg", 2), _lfc("nsgs", "std", 5) + _lfc("nsgs", "std", 2)
    assert min(n5) >= C.SPART_WENIG and min(n2) >= C.SPART_WENIG
    steht(f"bei δ = 5 {f(min(n5))}- bis {f(max(n5))}-fach, bei δ = 2 {f(min(n2))}- bis {f(max(n2))}-fach; mit n0 = 20 {spanne(ns)}")


def test_tabelle_ungunstige_lage():
    def bereich(werte):
        return f(min(werte)) if f(min(werte)) == f(max(werte)) else f"{f(min(werte))}–{f(max(werte))}"

    for v, name in (("kn", "KN"), ("nsgs", "NSGS (außerhalb)"), ("rinott", "Rinott (außerhalb)"), ("nm_sph", "NM-sph"), ("nm_bonf", "NM-bonf")):
        std = _lfc(v, "std", 5) + _lfc(v, "std", 2)
        steht(f"| {name} | {bereich(_lfc(v, 'abg', 5))} / {bereich(_lfc(v, 'abg', 2))} | {bereich(std)} |")


def test_nsgs_bei_gleichem_n0():
    verh = []
    for zz in C.ZUORDNUNGEN:
        for d in C.DELTA_LFC:
            g = TAB["abstimmung"][f"{zz}|{d}|gemeinsam|nsgs"]["laeufe_je_n0"]
            u = TAB["abstimmung"][f"{zz}|{d}|unabhaengig|nsgs"]["laeufe_je_n0"]
            verh += [u[n] / g[n] for n in g if n in u]
    steht(f"reicht das Verhältnis von {f(min(verh))} bis {f(max(verh))}")
    bei640 = [TAB["abstimmung"][f"{zz}|2|unabhaengig|nsgs"]["laeufe_je_n0"]["640"] / TAB["abstimmung"][f"{zz}|2|gemeinsam|nsgs"]["laeufe_je_n0"]["640"]
              for zz in C.ZUORDNUNGEN]
    steht(f"Bei gleichem n0 = 640 in beiden Schemata ist der alte Wert wiederzufinden ({f(min(bei640))} bis {f(max(bei640))})")


def test_marken_in_der_ungunstigen_lage():
    unter = {(v, s): [] for v in C.VERFAHREN for s in C.SCHEMATA}
    anzahl = 0
    for v in C.VERFAHREN:
        for s in C.SCHEMATA:
            for zz in C.ZUORDNUNGEN:
                for d in C.DELTA_LFC:
                    for art in C.ARTEN:
                        c = z(zz, d, s, v, art)
                        anzahl += 1
                        if c["x"] / c["M"] < VD.marke(c["M"]):
                            unter[v, s].append((zz, d, art, c["x"] / c["M"]))
    assert anzahl == 5 * 2 * 12
    for v in ("kn", "rinott", "nsgs", "nm_bonf"):
        assert unter[v, "gemeinsam"] == [] and unter[v, "unabhaengig"] == []
    gem = unter["nm_sph", "gemeinsam"]
    assert [(g[0], g[1], g[2]) for g in gem] == [("groesste", 5, "std"), ("groesste", 2, "std")]
    steht("gemeinsam in 2 von 12 Zellen darunter", f"{p(gem[0][3], 2)} % bei δ = 5 und {p(gem[1][3], 2)} % bei δ = 2",
          f"({p(gem[0][3], 2)} % und {p(gem[1][3], 2)} %)",
          f"abgestimmt ({p(pcs('groesste', 5, 'gemeinsam', 'nm_sph', 'abg'), 2)} % und {p(pcs('groesste', 2, 'gemeinsam', 'nm_sph', 'abg'), 2)} %)")
    unab = unter["nm_sph", "unabhaengig"]
    assert [(g[0], g[1], g[2]) for g in unab] == [("groesste", 5, "abg")]
    kleinster = min(pcs(zz, d, "gemeinsam", "nm_sph", a) for zz in C.ZUORDNUNGEN for d in C.DELTA_LFC for a in C.ARTEN)
    steht(f"unabhängig liegt NM-sph in (b) bei δ = 5 abgestimmt darunter ({p(unab[0][3], 2)} % bei 4 000 Wiederholungen)",
          f"kleinster gemeinsamer Wert hier {p(kleinster, 2)} %")


def test_die_drei_zuordnungen():
    assert [ev.bester_name(zz, 5) for zz in C.ZUORDNUNGEN] == ["(3,3,4)", "(3,2,5)", "(4,3,3)"]
    steht("die wahre beste (3,3,4), (b) die mit der größten mittleren Differenzvarianz (3,2,5), (c) die mit der kleinsten (4,3,3)")


def test_nm_und_rinott_laeufe_haengen_nicht_an_den_mitteln():
    """Dieselbe erste Stufe (gleicher Seed), nur andere Mittel: Wiederholung für Wiederholung dieselben Läufe, an der Anlage wie sie ist und in jeder
    Zuordnung der ungünstigsten Lage."""
    for v in ("nm_sph", "nm_bonf", "rinott"):
        for d in C.DELTA_LFC:
            reihen = []
            for lage in ("natur",) + C.ZUORDNUNGEN:
                ertrag, _ = ev.lage_daten(lage, d)
                reihen.append(M.laeufe_stufe1(v, W.ziehquelle(ertrag, 99, True), 100, 15, float(d), 20))
            for r in reihen[1:]:
                assert np.array_equal(r, reihen[0]), (v, d)
    for v in ("nm_sph", "nm_bonf", "rinott"):
        for art in C.ARTEN:
            for d in C.DELTA_LFC:
                a = {f(fak(zz, d, v, art)) for zz in C.ZUORDNUNGEN}
                assert len(a) == 1, (v, art, d, a)


# --- NM gegen KN, Güte --------------------------------------------------------------------------------------------------------------------------------
def test_nm_gegen_kn():
    def verh(v, art):
        return [z("natur", d, "gemeinsam", v, art)["laeufe"] / z("natur", d, "gemeinsam", "kn", art)["laeufe"] for d in C.DELTA_LKW]

    s, b = verh("nm_sph", "abg"), verh("nm_bonf", "abg")
    ss, bs = verh("nm_sph", "std"), verh("nm_bonf", "std")
    steht(f"NM-sph braucht abgestimmt das {f(s[0], 1)}-, {f(s[1], 1)}- und {f(s[2], 1)}-Fache von KN (mit n0 = 20 das {f(min(ss), 1)}- bis {f(max(ss), 1)}-Fache)",
          f"NM-bonf das {f(b[0], 1)}-, {f(b[1], 1)}- und {f(b[2], 1)}-Fache (mit n0 = 20 das {f(min(bs), 1)}- bis {f(max(bs), 1)}-Fache)")
    sechs = [(d, a) for d in C.DELTA_LKW for a in C.ARTEN]
    assert all(z("natur", d, "gemeinsam", "nm_sph", a)["laeufe"] > z("natur", d, "unabhaengig", "kn", a)["laeufe"] for d, a in sechs)
    ab = [z("natur", d, "gemeinsam", "nm_sph", "abg")["laeufe"] / z("natur", d, "unabhaengig", "kn", "abg")["laeufe"] for d in C.DELTA_LKW]
    steht(f"abgestimmt das {f(min(ab), 1)}- bis {f(max(ab), 1)}-Fache")
    steht(f"(δ = 2, abgestimmt: KN {p(pcs('natur', 2, 'gemeinsam', 'kn', 'abg'))} %, NM-sph {p(pcs('natur', 2, 'gemeinsam', 'nm_sph', 'abg'))} %, "
          f"NM-bonf {p(pcs('natur', 2, 'gemeinsam', 'nm_bonf', 'abg'))} %)")


def test_guete_ist_nicht_gleich():
    u, g = z("natur", 5, "unabhaengig", "rinott", "abg"), z("natur", 5, "gemeinsam", "rinott", "abg")
    steht(f"{f(u['eoc'], 3)} unabhängig gegen {f(g['eoc'], 3)} gemeinsam")
    steht(", ".join(f"{C.VERFAHREN_NAMEN[v]} {p(pcs('natur', 2, 'gemeinsam', v, 'abg'))} %" for v in ("kn", "nsgs", "rinott", "nm_sph", "nm_bonf")))


# --- Stromregeln ---------------------------------------------------------------------------------------------------------------------------------------
def test_tabelle_stromregeln():
    namen = {"unabhaengig": "Unabhängige Läufe", "ein_strom": "Ein Strom für alles", "ankuenfte_eigen": "Nur Ankünfte eigen", "je_zweck": "**Je Zweck**",
             "je_lkw": "Je Lkw"}
    for m, name in namen.items():
        g = ev.gleich_faktoren(m)
        fg = " / ".join(f(v, 2) if v < 9.95 else f(v, 1) for v in (g["n_pgs"], g["n_eoc"]))
        steht(f"| {name} | {f(ev.modus_korrelation(m)['median'], 3)} | {f(ev.modus_faktor(m, 5, 'kn', 'abg'))} / {f(ev.modus_faktor(m, 2, 'kn', 'abg'))} | {fg} |")


def _modus_spanne(m, v):
    w = [ev.modus_faktor(m, d, v, a) for d in C.DELTA_LKW for a in C.ARTEN]
    return min(w), max(w)


def test_ein_strom_und_je_lkw():
    kn = _modus_spanne("ein_strom", "kn")
    sph, bonf = _modus_spanne("ein_strom", "nm_sph"), _modus_spanne("ein_strom", "nm_bonf")
    g = ev.gleich_faktoren("ein_strom")
    steht(f"KN {f(kn[0])}- bis {f(kn[1])}-fach, NM-bonf bis {f(bonf[1])}-fach, bei gleich verteiltem Budget {f(g['n_pgs'])}- bis {f(g['n_eoc'])}-fach")
    steht(f"KN bei {f(kn[0])} bis {f(kn[1])}, NM-sph bei {f(sph[1])}, NM-bonf bei {f(bonf[0])} bis {f(bonf[1])}")
    assert f(sph[0]) == f(sph[1])
    steht(f"(KN bei δ = 5 und 2: {f(ev.modus_faktor('je_lkw', 5, 'kn', 'abg'))} und {f(ev.modus_faktor('je_lkw', 2, 'kn', 'abg'))})")
    a = ev.gleich_faktoren("ankuenfte_eigen")
    assert 10 <= min(a.values()) and max(a.values()) < 11.5
    steht("rund das 10- bis 11-Fache")
    basis = ev.gleich_faktoren("unabhaengig")
    steht(f"ergeben zwei unabhängige Ziehungen gegeneinander in derselben Rechnung schon {f(basis['n_pgs'])} und {f(basis['n_eoc'])}",
          f"vergleicht zwei unabhängige Ziehungen miteinander und ergibt schon {f(basis['n_pgs'])} und {f(basis['n_eoc'])}")


def test_rinott_gewinnt_in_keiner_stromregel():
    w = [ev.modus_faktor(m, d, "rinott", a) for m in C.MODI for d in C.DELTA_LKW for a in C.ARTEN]
    assert len(w) == 30 and max(w) < C.SPART_WENIG and min(w) >= C.MEHR
    steht(f"in allen 30 Zellen zwischen {f(min(w))} und {f(max(w))}")


def test_gleich_verteilt_schichten():
    g = TAB["gleich"]
    u, zw = g["unabhaengige_ziehung"], g["je_zweck"]
    steht(f"unabhängig {u['n_pgs']} (PGS(2)) und {u['n_eoc']} (Mehrkosten), „je Zweck“ {zw['n_pgs']} und {zw['n_eoc']}", f"bei n = {zw['n_pgs']}")
    assert 1 / zw["n_pgs"] == pytest.approx(0.09, abs=0.005)


# --- Experiment 5 --------------------------------------------------------------------------------------------------------------------------------------
def test_tabelle_synthetisch():
    for k in C.SYNTH_K:
        for rho in C.SYNTH_RHO:
            werte = [p(ev.synth(k, rho, v)["x"] / ev.synth(k, rho, v)["M"], 2) for v in ("rinott", "nsgs", "nm_sph", "nm_bonf", "kn")]
            steht(f"| {k}, {kurz(rho).replace('-', '−')} | " + " | ".join(werte) + " |")


def test_synthetische_wiederholungen():
    steht("(zweistufige Verfahren 200 000, KN 40 000 Wiederholungen")
    for k in C.SYNTH_K:
        for r in C.SYNTH_RHO:
            for v in C.VERFAHREN:
                assert ev.synth(k, r, v)["M"] == (40_000 if v == "kn" else 200_000)


def test_synthetisch_wer_verfehlt_deutlich_und_wer_knapp_aber_messbar():
    deutlich, knapp, nicht_messbar = [], [], []
    for k in C.SYNTH_K:
        for rho in C.SYNTH_RHO:
            for v in C.VERFAHREN:
                zelle = ev.synth(k, rho, v)
                x = zelle["x"] / zelle["M"]
                urteil = VD.urteil_marke(x, zelle["M"])
                if x < C.E5_KLAR:
                    assert urteil == "verfehlt"
                    deutlich.append((k, rho, v))
                elif urteil == "verfehlt":
                    knapp.append((k, rho, v, x))
                elif urteil == "nicht_messbar":
                    nicht_messbar.append((k, rho, v))
    assert set(deutlich) == {(2, -0.5, "rinott"), (2, -0.5, "nsgs"), (2, -0.9, "rinott"), (2, -0.9, "nsgs"),
                             (10, -0.25, "nm_sph"), (10, -0.5, "nm_sph"), (10, -0.9, "nm_sph")}
    assert {z_[:3] for z_ in knapp} == {(2, -0.25, "rinott"), (10, -0.5, "rinott"), (10, -0.5, "nsgs"), (10, -0.9, "rinott"), (10, -0.9, "nsgs")}
    assert nicht_messbar == []                       # „Die übrigen Zellen der Tabelle liegen nicht unter 95 %.“
    uebrige = [w for *_, w in knapp[1:]] if knapp[0][:3] == (2, -0.25, "rinott") else None
    steht(f"Rinott bei k = 2, ρ = −0,25 ({p(knapp[0][3], 2)} %)", f"({p(min(uebrige), 2)} bis {p(max(uebrige), 2)} %)",
          "Die übrigen Zellen der Tabelle liegen nicht unter 95 %.")
    steht(f"bei 200 000 Wiederholungen unter {p(VD.marke(200_000), 2)} %", f"bei 40 000 unter {p(VD.marke(40_000), 2)} %")
    steht("(unter 94 %: zwei Varianten, ρ = −0,5 und −0,9")
    for v in ("rinott", "nsgs"):
        assert {(k, r) for k, r, w in deutlich if w == v} == {(2, -0.5), (2, -0.9)}
    assert all(ev.synth(k, r, v)["x"] / ev.synth(k, r, v)["M"] > 0.95 for k in C.SYNTH_K for r in C.SYNTH_RHO for v in ("kn", "nm_bonf"))
    steht("KN und NM-bonf lagen in allen acht Zellen über 95 %")
    steht(f"bei ρ = −0,9: {p(ev.synth(2, -0.9, 'rinott')['x'] / 200_000, 2)} % und {p(ev.synth(2, -0.9, 'nsgs')['x'] / 200_000, 2)} %)")


# --- frische Gegenprobe ------------------------------------------------------------------------------------------------------------------------------
def test_tabelle_frisch():
    abw, zp, n, gut = [], [], 0, True
    for s, v, d, _ in C.FRISCH_ZELLEN:
        c = ev.frisch_vergleich(s, v, d)
        fr, vr = c["frisch"], c["vorrat"]
        assert fr["n0"] == vr["n0"]
        steht(f"| {C.VERFAHREN_NAMEN[v]} {C.SCHEMA_NAMEN[s]}, {d} | {ganz(fr['laeufe'])} / {ganz(vr['laeufe'])} | {p(fr['x'] / fr['M'])} / {p(vr['x'] / vr['M'])} % | {ganz(fr['M'])} |")
        abw.append(c["abweichung_laeufe"])
        zp.append(abs(c["z_pcs"]))
        n += fr["M"]
        gut &= fr["y"] == fr["M"]
    assert gut
    steht(f"um höchstens {f(100 * max(abw), 1)} % ab, die PCS um höchstens {f(max(zp), 1)} gemeinsame Standardfehler", f"in allen {ganz(n)} frischen Auswahlen")
    kn = ev.frisch_zelle("unabhaengig", "kn", 5)["laeufe"] / ev.frisch_zelle("gemeinsam", "kn", 5)["laeufe"]
    steht(f"bei δ = 5 {f(kn)} (Vorrat {f(fak('natur', 5, 'kn', 'abg'))})")
    steht(f"PCS von NM-bonf frisch gegen Vorrat:** früher 2,1 Standardfehler Abstand, hier {f(abs(ev.frisch_vergleich('gemeinsam', 'nm_bonf', 5)['z_pcs']), 1)}")


def test_pcs_frisch_gegen_vorrat_in_punkten():
    diff = []
    for s, v, d, _ in C.FRISCH_ZELLEN:
        c = ev.frisch_vergleich(s, v, d)
        diff.append(abs(c["frisch"]["x"] / c["frisch"]["M"] - c["vorrat"]["x"] / c["vorrat"]["M"]))
    steht(f"um bis zu {f(100 * max(diff), 1)} Prozentpunkte ab")


def test_pruefumfang_der_frischen_gegenprobe():
    werkzeug = (ROOT / "tools" / "azz_make_tables.py").read_text(encoding="utf-8")
    daten = (ROOT / "tests" / "test_daten.py").read_text(encoding="utf-8")
    assert 'r = frisch_stueck("gemeinsam", "kn", 5, f["n0"], 0, 10)' in werkzeug and 'T.frisch_stueck("gemeinsam", "kn", 5, f["n0"], 0, 6)' in daten
    steht("rechnet davon nur die ersten 10 Wiederholungen der Zelle „KN gemeinsam, 5“ neu, `tests/test_daten.py` die ersten 6")


def test_umfang_der_frischen_gegenprobe():
    ms = [m for _, _, _, m in C.FRISCH_ZELLEN]
    steht(f"hat {ganz(min(ms))} bis {ganz(max(ms))} Wiederholungen je Zelle und nur eine Zelle je Verfahren (KN drei)")
    verfahren = [v for _, v, _, _ in C.FRISCH_ZELLEN]
    assert verfahren.count("kn") == 3 and all(verfahren.count(v) == 1 for v in C.VERFAHREN if v != "kn")


def test_korrekturen_gegenueber_frueheren_rechnungen():
    abg = [fak("natur", d, "kn", "abg") for d in C.DELTA_LKW]
    std = [fak("natur", d, "kn", "std") for d in C.DELTA_LKW]
    steht(f"abgestimmt {f(min(abg), 1)}- bis {f(max(abg), 1)}-fach statt 3,2- bis 6,5-fach; mit n0 = 20 bis {f(max(std), 1)}- statt 8,0-fach")
    g = ev.gleich_faktoren("je_zweck")
    steht(f"{f(g['n_pgs'], 1)}- und {f(g['n_eoc'], 1)}-fach statt 14,3- und 13,5-fach")


def test_raender_der_abstimmung():
    je = TAB["abstimmung"]["natur|2|unabhaengig|nm_bonf"]
    assert je["n0"] == 5120 and je["rand"]
    a, b = je["laeufe_je_n0"]["2560"], je["laeufe_je_n0"]["5120"]
    steht(f"sanken die Läufe von 2 560 auf 5 120 noch um {f(100 * (1 - b / a), 1)} %")
    nsgs = [k for k, v in TAB["abstimmung"].items() if v["rand"] and k.endswith("|nsgs")]
    assert nsgs == ["groesste|2|gemeinsam|nsgs", "kleinste|2|gemeinsam|nsgs"]
    for key in nsgs:
        zz, d, s, v = key.split("|")
        assert 2 * 5120 * 15 > z(zz, int(d), s, v, "abg")["laeufe"]
    raender = {k for k, v in TAB["abstimmung"].items() if v["rand"]}
    assert raender - set(nsgs) == {f"{lage}|2|unabhaengig|nm_bonf" for lage in ("natur",) + C.ZUORDNUNGEN}


def test_raender_der_abstimmung_in_den_stromregeln():
    rand = {(m, k): e["abstimmung"]["n0"] for m in C.MODI for k, e in TAB["modi"][m].items() if "|" in k and e["abstimmung"]["rand"]}
    assert rand == {("unabhaengig", "2|nm_sph"): 5120, ("unabhaengig", "2|nm_bonf"): 5120, ("ein_strom", "2|nm_bonf"): 5120}
    steht("liegen bei δ = 2 drei weitere Zellen bei 5 120: NM-sph und NM-bonf mit „Unabhängige Läufe“, NM-bonf mit „Ein Strom für alles“")


def test_tabellengroesse():
    steht(f"`data/azz_tabellen.json`, {ganz((ROOT / 'data' / 'azz_tabellen.json').stat().st_size / 1000)} KB;")


# --- Live-Werte als Band ----------------------------------------------------------------------------------------------------------------------------
def test_live_kernfrage_im_band_der_vorgerechneten_werte():
    live = ev.kern_live(5, 20, C.DEFAULT_SEED)
    assert 0.8 * fak("natur", 5, "kn", "std") < live["faktor"] < 1.25 * fak("natur", 5, "kn", "std")


def test_live_paar_und_korrelationen():
    d = ev.paar("(3,3,4)", "(2,4,4)", C.DEFAULT_SEED)
    assert 7 < d["faktor"] < 14 and 0.85 < d["rho"] < 0.95
    for m, lo, hi in (("ein_strom", -0.02, 0.2), ("je_zweck", 0.7, 0.9), ("unabhaengig", -0.08, 0.08)):
        assert lo < ev.modus_live(m, C.DEFAULT_SEED)["median"] < hi


def test_live_e5_nahe_am_vorgerechneten():
    live = ev.e5_live(-0.9, C.DEFAULT_SEED)
    for v in ("rinott", "nsgs"):
        assert abs(live[v]["x"] / live[v]["M"] - ev.synth(2, -0.9, v)["x"] / 200_000) < 0.01


# --- feste App-Texte -------------------------------------------------------------------------------------------------------------------------------------
def test_feste_zahlen_der_app():
    assert "In B überholt Lkw 2: An der Rampe ist die Reihenfolge 2, 3, 1." in APP
    assert BSP.rechne("B", "je_zweck")["rampenfolge"] == [2, 3, 1]
    assert "zweistufige Verfahren 200 000, KN 40 000 Wiederholungen" in APP
    assert C.LIVE_M == 200 and C.E5_LIVE_M == 20_000 and "20 000 Wiederholungen für Rinott und NSGS" in APP
    assert KN.PUFFER == 64


def test_anteil_format_ist_stabil():
    assert anteil(0.5) == "50,0 %" and p(0.9405, 2) == "94,05"


def test_testzahl_in_der_readme():
    """Ob die Zahl zur Suite passt, prüft `readme_test_counts.py` im Website-Repo; hier nur, dass eine Zahl dasteht."""
    assert re.search(r"(\d+) Tests \(`pytest tests/ -q`", README)


# --- Modell, Regeln und Festlegungen -------------------------------------------------------------------------------------------------------------------
APP_FLACH = re.sub(r"\s+", " ", re.sub(r'"\s*\n\s*f?"', "", APP))        # aneinandergehängte Zeichenketten zusammenziehen


def in_app(*teile):
    for t in teile:
        assert re.sub(r"\s+", " ", t) in APP_FLACH, t


def test_modell_der_anlage():
    assert (V.C1, V.C2, V.C3) == (12, 8, 8) and V.LAMBDA == 18 and V.RATEN == (12.0, 8.0, 6.0) and V.SCHICHT == 8 and V.ABWEISUNG == 3
    alle = V.verteilungen(15)
    assert len(alle) == 15 and all(sum(s) == 10 and min(s) >= 2 for s in alle) and len(set(alle)) == 15
    steht("Plätzen 12, 8 und 8; Ankünfte 18 Lkw je Stunde; je Arbeitskraft 12, 8 und 6 Bedienungen je Stunde (exponentiell)", "8-Stunden-Schicht ab leerem Gate",
          "10 Arbeitskräfte auf die Stufen verteilt, mindestens 2 je Stufe: **15 Verteilungen**", "Lkw-Stunden an der Anlage + 3 × abgewiesene Lkw",
          "an einer simulierten Lkw-Abfertigung mit 15 Varianten", "(15 Verteilungen, je Zweck ein eigener Strom)")
    in_app("8-Stunden-Schicht ab leerem Gate", "Verteilung von 10 Arbeitskräften auf die Stufen, mindestens 2 je Stufe: 15 Verteilungen",
           "Lkw-Stunden an der Anlage + 3 × an der vollen Einfahrt abgewiesene Lkw")


def test_vorrat_form_und_zufallsfehler():
    v = ev.vorrat()
    assert v.kosten.shape == (20_000, 15)
    steht("20 000 Schichten × 15 Verteilungen, „je Zweck“")
    in_app("Vorrat: 20 000 vorgerechnete Schichten, in jeder alle 15 Verteilungen mit denselben Strömen")
    se = v.kosten.std(axis=0, ddof=1) / np.sqrt(len(v.kosten))
    assert se.min() > K["abstand_zweite"] and se.max() < 10 * K["abstand_zweite"]        # „in der Größenordnung des Abstands der zwei besten“
    steht("Ohne Verschiebung läge der Zufallsfehler eines Mittels in der Größenordnung des Abstands der zwei besten")


def test_drei_lkw_eingaben_und_austritte():
    assert BSP.ANKUNFT == (0, 1, 2) and BSP.EINFAHRT == (10, 2, 3) and BSP.RAMPE == (5, 1, 4) and BSP.VARIANTEN == {"A": (1, 1), "B": (2, 1)}
    steht("Ankünfte in Minute 0, 1, 2; Zahlen Einfahrt 10, 2, 3, Rampe 5, 1, 4")
    in_app("Ankünfte in Minute 0, 1, 2; Zahlenfolge Einfahrt 10, 2, 3 und Rampe 5, 1, 4")
    zw, lk = BSP.tabelle()
    assert zw["a"]["austritte"] == lk["a"]["austritte"] == [15.0, 16.0, 20.0] and zw["a"]["lkw_minuten"] == lk["a"]["lkw_minuten"] == 48
    assert BSP.rechne("B", "je_zweck")["rampenfolge"] == BSP.rechne("B", "je_lkw")["rampenfolge"] == [2, 3, 1]
    steht("In B überholt Lkw 2")
    in_app("„Je Zweck“ gibt dann dem ersten Bedienbeginn an der Rampe die 5, „je Lkw“ gibt Lkw 2 seine 1.")
    for regel, dauer in (("je_zweck", 5.0), ("je_lkw", 1.0)):
        spur = ev.S.Spur()
        ev.S.simuliere_kern(np.array([BSP.VARIANTEN["B"]]),
                            BSP.FesteZahlen({ev.S.ANKUNFT: BSP.zwischenankuenfte(), ev.S.EINFAHRT: BSP.EINFAHRT, ev.S.PRUEFUNG: BSP.RAMPE}), regel,
                            lam=1.0, raten=(1.0, 1.0), plaetze=(10, 10), T=500.0, spur=spur)
        b = spur.beginne
        erste = np.flatnonzero(b["stufe"] == 1)[0]
        assert b["lkw"][erste] == 1 and b["dauer"][erste] == dauer              # Lkw 2 (Nummer 1 ab 0)


def test_methodik_alpha_standard_raster_und_abbruch():
    assert C.ALPHA == 0.05 == M.ALPHA and C.ZIEL == 0.95 and C.N0_STANDARD == 20
    steht("| Verfahren | Regel (α = 0,05) |", "t-Quantil zu 1 − α/14", "Standard ist n0 = 20 für alle",
          "n0 je Verfahren und je Schema aus 5, 10, 20, …, 1 280 (liegt die Wahl bei 1 280, auch 2 560 und 5 120)",
          "sobald die Läufe das Dreifache des kleinsten Werts übersteigen")
    assert inspect.signature(M.abstimmen).parameters["abbruch"].default == 3.0
    import azz_nm as NM
    from scipy import stats

    assert NM.konstante("bonf", 15, 20) == pytest.approx(stats.t.ppf(1 - 0.05 / 14, 19), rel=1e-6)


def test_wiederholungen_je_verfahren_beim_messen():
    import azz_make_tables as T

    assert {T.m_messen("natur", v, 5, True) for v in ("nsgs", "rinott", "nm_sph", "nm_bonf")} == {4000} and T.m_messen("natur", "kn", 5, True) == 2000
    assert {T.m_messen("natur", v, 2, False) for v in ("rinott", "nm_bonf", "nm_sph")} == {2000}
    assert T.m_messen("natur", "nm_sph", 2, True) == 4000 and T.m_messen("natur", "nsgs", 2, True) == 4000
    assert T.m_messen("wahr", "nm_sph", 5, True) == 10_000
    steht("Gemessen wird auf einem anderen Seed: KN 2 000 Auswahlen, die übrigen 4 000, bei δ = 2 für Rinott und NM-bonf (und NM-sph unabhängig) 2 000; "
          "NM-sph gemeinsam in der ungünstigsten Lage 10 000.")
    in_app("**Vorgerechnet** (δ = {int(prim_delta)}, je 2 000 Wiederholungen, eigener Zufalls-Seed)")
    assert {z("natur", d, s, "kn", a)["M"] for d in C.DELTA_LKW for s in C.SCHEMATA for a in C.ARTEN} == {2000}


def test_gleich_verteilt_ziele():
    import azz_make_tables as T

    sig = inspect.signature(M.gleichverteilung).parameters
    assert sig["ziel_pgs"].default == 0.95 and sig["ziel_eoc"].default == 0.1 and T.GLEICH_M == 20_000
    steht("gleich verteilt: PGS(2) ≥ 95 % / Mehrkosten ≤ 0,1")
    in_app("nötige Schichten je Verteilung unabhängig ÷ gemeinsam für PGS(2) ≥ 95 % bzw. erwartete Mehrkosten (Opportunitätskosten) ≤ 0,1")


def test_verschiedene_messungen_in_den_zwoelf_zellen():
    verschieden = {}
    for v in C.VERFAHREN:
        for s in C.SCHEMATA:
            zellen = [(zz, d, z(zz, d, s, v, a)["n0"]) for zz in C.ZUORDNUNGEN for d in C.DELTA_LFC for a in C.ARTEN]
            assert len(zellen) == 12
            verschieden[v, s] = len(set(zellen))
    assert verschieden.pop(("kn", "gemeinsam")) == 9 and set(verschieden.values()) == {12}
    assert sum(z(zz, d, "gemeinsam", "kn", "abg")["n0"] == C.N0_STANDARD for zz in C.ZUORDNUNGEN for d in C.DELTA_LFC) == 3
    steht("bei KN gemeinsam sind es 9 verschiedene Messungen, weil in drei Zellen n0 = 20 abgestimmt wurde, also die Standardeinstellung")


def test_konstruierte_lage_und_synthetik_festlegungen():
    import azz_lagen as L

    assert L.BASIS_KOSTEN == 100 and C.DELTA_LFC == (5, 2)
    for d in C.DELTA_LFC:
        _, wahr = ev.lage_daten("groesste", d)
        assert sorted(-wahr)[:2] == [100, 100 + d] and np.sum(-wahr == 100) == 1
    steht("eine Verteilung kostet 100, die übrigen 100 + δ", "Spannen über (a) bis (c), δ = 5 und 2")
    in_app("eine Verteilung kostet 100, alle anderen 100 + δ")
    assert C.SYNTH_DELTA == 0.5 and C.SYNTH_N0 == 20 and C.SYNTH_K == (2, 10) and C.SYNTH_RHO == (0.0, -0.25, -0.5, -0.9)
    steht("Beste δ = 0,5 vorn, Streuung 1, n0 = 20")
    kov = L.faktor_kovarianz(4, -0.5)
    assert np.allclose(np.diag(kov), 1) and np.allclose(kov[0, 1:], -0.5) and kov[1, 2] == pytest.approx(0.5)


def test_stromregeln_festlegungen():
    assert len(C.MODI) == 5 and len(C.DELTA_LKW) * len(C.ARTEN) * len(C.MODI) == 30
    in_app("Fünf Stromregeln im Vergleich", "δ = 10, 5, 2 und beide n0-Arten")
    assert {len(TAB["modi"][m]) >= 15 for m in C.MODI} == {True}


def test_live_umfaenge_in_den_app_texten():
    import azz_frisch as F

    assert C.LIVE_M == 200 and C.E5_LIVE_M == 20_000 and C.LIVE_ZEILEN == 500 and F.BLOCK == 100 and (C.E1_ZEILEN_MIN, C.E1_ZEILEN_MAX) == (100, 500)
    in_app("Frische Schichten werden in Blöcken zu 100 simuliert", "je Block 100 Schichten einer Verteilung", "je 200 Wiederholungen für KN und NSGS",
           "500 Schichten aller 15 Verteilungen werden simuliert", "20 000 Wiederholungen für Rinott und NSGS", "je Stromregel 20 000 Schichten")


def test_heatmap_untergrenze_und_k():
    in_app('delta=f"1 bei Sphärizität, mindestens {zahl(1 / 14, 3)}"')
    assert zahl(1 / 14, 3) == "0,071" and ev.vorrat().k == 15
    assert W.greenhouse_geisser(np.outer(np.arange(1.0, 16.0), np.arange(1.0, 16.0))) == pytest.approx(1 / 14)


def test_grenzen_tabelle_der_app():
    deutlich = {r for r in C.SYNTH_RHO for v in ("rinott", "nsgs") if ev.synth(2, r, v)["x"] / ev.synth(2, r, v)["M"] < C.E5_KLAR}
    assert deutlich == {-0.5, -0.9}
    in_app("Experiment 5: k = 2, ρ = −0,5 und −0,9", "Eine Anlage, 15 Verteilungen")
    steht("**Eine Anlage, 15 Verteilungen.**", "bei δ = 10, 5, 2 nicht prüfen")
    assert min(C.DELTA_LKW) > K["abstand_zweite"]


def test_preset_hilfe_nennt_die_wirklichen_werte():
    kl = C.PRESETS["Kleines δ"]
    assert (kl["prim_delta"], kl["e2_delta"], kl["e3_delta"], kl["e4_delta"]) == (2, 2, 2, 2) and "e1_delta" not in kl
    assert C.PRESET_HELP["Kleines δ"].startswith("δ = 2 im Lauf oben, in der Kernfrage und in den Experimenten 2 bis 4")
    assert C.PRESETS["Standard (δ = 5, gemeinsam)"]["prim_delta"] == 5 and C.PRESETS["Ungünstigste Lage"]["e4_zuordnung"] == "groesste"


def test_frisch_schluesselraum_satz():
    assert C.SEED_MAX == 999_999 and C.FRISCH_SEED == 3003 and W.VORRAT_SEED == 30
    steht("Für keinen wählbaren Seed (0 bis 999 999)", "auch nicht mit 30 oder 3003 (`tests/test_schluesselraeume.py`")


def test_ganze_saetze_mit_delta_n0_und_zaehlweise():
    """Die Sätze, deren Zahlen oben einzeln geprüft sind, stehen hier mit ihrer Bezugsmenge (δ, n0, Wiederholungen, Zellenzahl)."""
    assert C.DELTA_LKW == (10, 5, 2) and C.N0_STANDARD == 20 and K["paare"] == 105
    abg = {s: " / ".join(p(pcs("natur", d, s, "kn", "abg")) for d in C.DELTA_LKW) for s in C.SCHEMATA}
    steht(f"KN, abgestimmt, δ = 10 / 5 / 2: PCS gemeinsam {abg['gemeinsam']} %, unabhängig {abg['unabhaengig']} %",
          "drei Zuordnungen der besten, δ = 5 und 2): KN abgestimmt",
          "an der Anlage wie sie ist und in der ungünstigsten Lage, abgestimmt wie mit n0 = 20",
          "(Abstimm-Läufe, 2 000 Wiederholungen der ersten Stufe)",
          "in keiner Zelle unter 95 % − 3 Standardfehler (je 12 Zellen gemeinsam und unabhängig",
          f"n0 = 20: {p(pcs('groesste', 5, 'gemeinsam', 'nm_sph', 'std'), 2)} % bei δ = 5 und {p(pcs('groesste', 2, 'gemeinsam', 'nm_sph', 'std'), 2)} % bei δ = 2",
          "alle 105 Paare im Vorrat", "| (3,3,4) gegen (2,4,4) | Korrelation", "| Verfahren | δ = 10 | δ = 5 | δ = 2 |", "Mit n0 = 20 für alle: KN",
          "In allen sechs Zellen (δ = 10, 5, 2, beide Einstellungen)", "bei δ = 5, abgestimmt, 0,0", "Bei δ = 2 liegt die PCS gemeinsam bei",
          "(1 bei Sphärizität)", "| Stromregel | Korrelation Median | KN abgestimmt, δ = 5 / 2 |", "Über δ = 10, 5, 2 und beide Einstellungen",
          f"ändert ein Schritt bei n = {TAB['gleich']['je_zweck']['n_pgs']} den Faktor um etwa {f(100 / TAB['gleich']['je_zweck']['n_pgs'], 0)} %",
          "| Verfahren | Faktor abgestimmt, δ = 5 / 2 | Faktor mit n0 = 20 |",
          "verfehlt die Marke 95 % − 3 SE (10 000 Wiederholungen) gemeinsam nur in Zuordnung (b) mit n0 = 20",
          "NM-bonf unabhängig bei δ = 2 bei 5 120", "NSGS gemeinsam in zwei Zellen der ungünstigsten Lage bei 5 120",
          "**Deutlich** verfehlen (PCS unter 94 %): Rinott und NSGS bei k = 2 mit ρ = −0,5 und −0,9, NM-sph bei k = 10 mit negativer Korrelation.",
          "Rinott und NSGS bei k = 10 mit ρ = −0,5 und −0,9", "**Verfehlt** heißt eine PCS mehr als 3 Standardfehler eines Anteils von 95 % unter 95 %",
          "sind in allen 15 Verteilungen bitgleich", "(über 20 000 Ereignisse)")
    orakel = (ROOT / "tests" / "test_oracle_synchron.py").read_text(encoding="utf-8")
    assert "assert ereignisse > 20_000" in orakel


def test_keine_gleichen_spalten_und_grenze_waechst_mit_der_varianz():
    d = W.differenz_varianz_matrix(ev.vorrat().kosten)
    assert d[np.triu_indices(15, 1)].min() > 0 and K["max"] < 1
    steht(f"Im Vorrat dieser Demo gibt es keine zwei gleichen Spalten (größte Korrelation {f(K['max'], 4)})")
    s2 = np.linspace(0.0, 500.0, 501)
    for r in (2, 20, 200):
        assert np.all(np.diff(KN.kn_grenze(s2, r, 30.0, 5.0)) >= 0)            # ein kleineres S² gibt keine größere Grenze W
    in_app("alle {K['paare']} Paare im Vorrat positiv korreliert", "gibt keine größere Grenze W")


def test_feste_saetze_der_app_zu_zusage_und_namen():
    assert C.ZIEL == 0.95 == C.E5_MARKE
    in_app("Zugesagt wird die PCS ≥ 95 %, **wenn die beste mindestens δ vorn liegt**", "Im Vorrat korrelieren (3,3,4) und (2,4,4) mit",
           "Verfehlt heißt mehr als 3 Standardfehler eines Anteils von 95 % unter 95 % (wie in Experiment 4)",
           "nötige Schichten je Verteilung unabhängig ÷ gemeinsam für PGS(2) ≥ 95 %", "zweistufige Verfahren 200 000, KN 40 000 Wiederholungen",
           "Schiefe der Kosten von (3,3,4)")
    assert 'f"{zahl(K[\'schiefe_334\'], 1)}' in APP or "zahl(K['schiefe_334'], 1)" in APP


def test_python_versionen():
    ci = next((ROOT / ".github" / "workflows").glob("*.yml")).read_text(encoding="utf-8")
    assert 'python-version: "3.12"' in ci
    steht("mit Python 3.14 angelegt; die CI läuft mit Python 3.12")


def test_frische_gegenprobe_und_korrekturen_restliche_zahlen():
    lfc = [fak(zz, 2, "nsgs", "abg") for zz in C.ZUORDNUNGEN]
    steht(f"Mit erweitertem Raster (bis 5 120) **spart** es abgestimmt {f(min(lfc))}- bis {f(max(lfc))}-fach")
    kn = _modus_spanne("ein_strom", "kn")
    g = ev.gleich_faktoren("ein_strom")
    steht(f"hier KN {f(kn[0])}- bis {f(kn[1])}, gleich verteilt {f(g['n_pgs'])} bis {f(g['n_eoc'])} und NM-bonf bis {f(_modus_spanne('ein_strom', 'nm_bonf')[1])}")
    assert M.RASTER[-1] == 1280 and M.ERWEITERUNG[-1] == 5120
