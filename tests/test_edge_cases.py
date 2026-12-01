"""Randfälle und Gegenproben für Absolutaussagen: identische Spalten, ein einziger Überlebender, k = 2, und was an der Kopplung hängt und was nicht."""

import numpy as np
import pytest

import azz_kn as KN
import azz_konstanten as K
import azz_nsgs as NS
import azz_quellen as Q
import azz_rinott as RI
import azz_synchron as S
import azz_vorrat as W


def test_identische_spalten_kn_endet_nach_der_ersten_stufe_und_waehlt_zufaellig():
    """Bei zwei identischen Spalten ist S² = 0, alle Grenzen sind null und die Summen exakt gleich: Die Aussiebregel streicht keine. Die Grenzen sind aber
    geschlossen, KN ist also nach der ersten Stufe fertig und wählt unter Gleichstand zufällig (kein Abbruch). Im Vorrat dieser Demo gibt es keine zwei
    gleichen Spalten."""
    ertrag = np.repeat(np.random.default_rng(1).normal(size=(50, 1)), 2, axis=1)
    q = W.ziehquelle(ertrag, 3, True)
    e = KN.kn(q, 200, 2, 1.0, 5, max_r=40)
    assert not e.abgeschnitten.any() and (e.N == 5).all()
    assert 0.3 < e.wahl.mean() < 0.7


def _lauf(ertrag, wahr, delta=1.0, n0=5):
    import azz_evaluation as EV

    e = KN.kn(W.ziehquelle(ertrag, 3, True), 1, ertrag.shape[1], delta, n0, max_r=40, spur=True)
    return EV.Lauf(delta, n0, True, False, [f"V{i}" for i in range(ertrag.shape[1])], np.asarray(wahr, dtype=float), e)


def test_lauf_im_gleichstand_besteht_die_regelpruefung_und_wird_als_zufallswahl_gemeldet():
    import azz_visualization as VZ

    ertrag = np.repeat(np.random.default_rng(1).normal(size=(50, 1)), 3, axis=1)
    lauf = _lauf(ertrag, [0.0, 0.0, 0.0])
    assert lauf.gleichauf() == 3 and lauf.runden == 5 and lauf.pruefe() == []
    art, text = lauf.verdikt()
    assert art == "info" and "3 Verteilungen lagen am Ende exakt gleichauf" in text and "Zufall" in text
    assert VZ.konkurrent(lauf) != lauf.wahl and VZ.build_kn_verlauf(lauf).data


def test_regelpruefung_meldet_ein_ende_mit_mehreren_wenn_die_mittel_verschieden_sind():
    ertrag = np.repeat(np.random.default_rng(1).normal(size=(50, 1)), 2, axis=1)
    lauf = _lauf(ertrag, [0.0, 0.0])
    lauf.ergebnis.spur[-1]["mittel"][1] += 1.0
    assert any("mehr als einer Verteilung" in f for f in lauf.pruefe())


def test_gewoehnlicher_lauf_meldet_keinen_gleichstand():
    ertrag = np.random.default_rng(3).normal(size=(50, 2)) + np.array([0.0, 20.0])
    lauf = _lauf(ertrag, [0.0, 20.0])
    assert lauf.gleichauf() == 0 and lauf.pruefe() == [] and "gleichauf" not in lauf.verdikt()[1]


def test_identische_spalten_hinter_einer_besseren_dritten_beenden_kn_gewoehnlich():
    """Gegenprobe zum Test darüber: Zwei gleiche Spalten streichen einander nicht; scheiden beide gegen eine bessere dritte aus, endet KN ohne Abbruch."""
    z = np.random.default_rng(1).normal(size=(50, 1))
    ertrag = np.hstack([z, z, z + 50.0 + np.random.default_rng(2).normal(size=(50, 1))])
    e = KN.kn(W.ziehquelle(ertrag, 3, True), 200, 3, 1.0, 5, max_r=10_000)
    assert not e.abgeschnitten.any() and (e.wahl == 2).all() and (e.N[:, 0] == e.N[:, 1]).all()


def test_nsgs_ein_einziger_ueberlebender_bekommt_keine_zweite_stufe():
    mu = np.array([10.0, 0.0, 0.0])
    q = Q.NormalQuelle(mu, 1.0, 5)
    e = NS.nsgs(q, 20, 3, 1.0, 10)
    assert (e.verblieben == 1).all() and (e.N == 10).all() and (e.wahl == 0).all()


def test_gleiche_verteilung_zweimal_simulieren_ergibt_dieselben_schichten_gemeinsam():
    a = S.simuliere(np.arange(10), [(3, 3, 4), (3, 3, 4)], 2, "je_zweck")["kosten"]
    assert np.array_equal(a[:, 0], a[:, 1])


def _erste_stufe(gemeinsam):
    v = W.lade()
    q = W.ziehquelle(v.ertrag(), 21, gemeinsam)
    return Q.block(q, np.arange(1), 15, 0, 20)


def test_rinotts_umfang_haengt_nicht_an_der_paarung_wohl_aber_die_paarvarianzen():
    """Zeilen **einer** Spalte der ersten Stufe vertauschen: Rinotts N_i bleibt gleich, die Varianzen der Paardifferenzen ändern sich."""
    x = _erste_stufe(True).copy()
    y = x.copy()
    y[0, 3] = y[0, 3, np.random.default_rng(0).permutation(20)]
    h = K.rinott_h(15, 20)
    n_x = RI.umfang(RI.kennwerte(x)[1], h, 2.0, 20)
    n_y = RI.umfang(RI.kennwerte(y)[1], h, 2.0, 20)
    assert np.array_equal(n_x, n_y)
    assert not np.allclose(KN.differenz_varianzen(x)[0, 3], KN.differenz_varianzen(y)[0, 3])


def test_nsgs_siebung_haengt_nicht_an_der_paarung_einer_gegebenen_ersten_stufe():
    x = _erste_stufe(True)
    y = x.copy()
    y[0, 5] = y[0, 5, np.random.default_rng(1).permutation(20)]
    t = NS.nsgs_t(15, 20, 0.025)
    for feld in (x, y):
        assert feld.shape == (1, 15, 20)
    mx, sx = RI.kennwerte(x)
    my, sy = RI.kennwerte(y)
    assert np.array_equal(NS.nsgs_streiche(mx, sx, 20, t, 5.0), NS.nsgs_streiche(my, sy, 20, t, 5.0))


def test_nsgs_laeufe_aendern_sich_im_mittel_mit_der_kopplung_rinotts_nicht():
    """Die Siebung sieht die Paarung eines Laufs nicht, aber die Verteilung der Mittel-Unterschiede ändert sich: NSGS braucht im Mittel andere Läufe, Rinott
    nicht (an der Anlage, δ = 5, n0 = 20)."""
    v = W.lade()
    laeufe = {}
    for gemeinsam in (True, False):
        q = W.ziehquelle(v.ertrag(), 33, gemeinsam)
        laeufe["nsgs", gemeinsam] = NS.nsgs(q, 600, 15, 5.0, 20).laeufe
        laeufe["rinott", gemeinsam] = RI.rinott(q, 600, 15, 5.0, 20).laeufe

    def z(a, b):
        return (a.mean() - b.mean()) / np.hypot(a.std(ddof=1), b.std(ddof=1)) * np.sqrt(len(a))

    assert z(laeufe["nsgs", True], laeufe["nsgs", False]) > 4
    assert abs(z(laeufe["rinott", True], laeufe["rinott", False])) < 4


def test_k_eins_wird_abgelehnt():
    with pytest.raises(ValueError):
        KN.kn_h2(1, 10)


def test_simulation_mit_einem_lauf_und_einer_verteilung():
    a = S.simuliere([5], [(1, 1, 8)], 1, "ein_strom")
    assert a["kosten"].shape == (1, 1) and a["kosten"][0, 0] > 0
