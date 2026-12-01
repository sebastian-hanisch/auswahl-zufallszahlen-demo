"""Jede Variante weicht auf mindestens einer Instanz von jeder anderen ab (Stromregeln, Verfahren, Schemata, Lagen)."""

import itertools

import numpy as np

import azz_constants as C
import azz_lagen as L
import azz_messung as M
import azz_synchron as S
import azz_vehikel as V
import azz_vorrat as W


def test_jede_stromregel_gibt_andere_schichten():
    aus = {m: S.simuliere(np.arange(20), V.verteilungen(15), 4, m)["kosten"] for m in S.MODI}
    for a, b in itertools.combinations(S.MODI, 2):
        assert not np.array_equal(aus[a], aus[b]), (a, b)
    assert tuple(C.MODI) == S.MODI


def test_jedes_verfahren_gibt_andere_laeufe():
    v = W.lade()
    q = W.ziehquelle(v.ertrag(), 12, True)
    laeufe = {n: M.laufe(n, q, 20, 15, 5.0, 20).laeufe.tolist() for n in M.VERFAHREN}
    for a, b in itertools.combinations(M.VERFAHREN, 2):
        assert laeufe[a] != laeufe[b], (a, b)


def test_gemeinsam_und_unabhaengig_ziehen_anders():
    v = W.lade()
    a = M.laufe("kn", W.ziehquelle(v.ertrag(), 1, True), 20, 15, 5.0, 20).laeufe
    b = M.laufe("kn", W.ziehquelle(v.ertrag(), 1, False), 20, 15, 5.0, 20).laeufe
    assert not np.array_equal(a, b)


def test_die_drei_zuordnungen_der_ungunstigsten_lage_sind_verschieden_und_die_mittel_stimmen():
    v = W.lade()
    idx = [L.zuordnung_index(v, z) for z in L.ZUORDNUNGEN]
    assert len(set(idx)) == 3 and v.namen[idx[0]] == "(3,3,4)"
    mdv = L.mittlere_differenzvarianz(v)
    assert idx[1] == int(mdv.argmax()) and idx[2] == int(mdv.argmin())
    for z, i in zip(L.ZUORDNUNGEN, idx):
        ertrag, wahr = L.unguenstig(v, z, 2.0)
        assert int(wahr.argmax()) == i and sorted(set(np.round(wahr, 9))) == [-102.0, -100.0]
        assert np.allclose(ertrag.mean(axis=0), wahr)
        assert np.allclose(np.cov(ertrag.T), np.cov(v.kosten.T))                       # Streuungen und Kovarianzen bleiben
    with __import__("pytest").raises(ValueError):
        L.zuordnung_index(v, "nein")


def test_nm_fassungen_weichen_ab_k_3_voneinander_ab_und_fallen_bei_k_2_zusammen():
    q = L.FaktorQuelle(2, 0.5, -0.5, 6)
    a, b = M.laufe("nm_sph", q, 50, 2, 0.5, 20), M.laufe("nm_bonf", q, 50, 2, 0.5, 20)
    assert np.array_equal(a.N, b.N) and np.array_equal(a.wahl, b.wahl)
    q = L.FaktorQuelle(5, 0.5, -0.5, 6)
    a, b = M.laufe("nm_sph", q, 50, 5, 0.5, 20), M.laufe("nm_bonf", q, 50, 5, 0.5, 20)
    assert not np.array_equal(a.N, b.N)
