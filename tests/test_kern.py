"""Einheiten des Kerns, je mit einer Mini-Instanz von Hand, und die Handbeispiele A, C und D (B steht in tests/test_oracle_synchron.py)."""

import math

import numpy as np
import pytest
from conftest import A_KOSTEN, B_GEPAART, B_VERMISCHT, SIGMA_D, FeldQuelle, mit_kovarianz

import azz_evaluation as ev
import azz_kn as KN
import azz_konstanten as K
import azz_messung as M
import azz_nm as NM
import azz_nsgs as NS
import azz_rinott as RI
import azz_synchron as S
import azz_vorrat as W


# --- Stromregeln und Ereignisse ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("modus,erwartet", [
    ("je_zweck", (S.PRUEFUNG, 4)), ("unabhaengig", (S.PRUEFUNG, 4)), ("je_lkw", (S.PRUEFUNG, 9)),
    ("ankuenfte_eigen", (S.BEDIENUNG, 11)), ("ein_strom", (S.ALLES, 23))])
def test_bedienregel_je_stromregel(modus, erwartet):
    """Stufe Prüfung, dort schon 4 Beginne, insgesamt 11, Lkw Nummer 9, bisher 23 Zahlen verbraucht."""
    assert S.bedienregel(modus, 1, 4, 11, 9, 23) == erwartet


def test_ankunftsregel():
    assert S.ankunftsregel("je_zweck", 7, 30) == (S.ANKUNFT, 7)
    assert S.ankunftsregel("je_lkw", 7, 30) == (S.ANKUNFT, 7)
    assert S.ankunftsregel("ein_strom", 7, 30) == (S.ALLES, 30)


def test_unbekannte_stromregel():
    with pytest.raises(ValueError):
        S.bedienregel("irgendwas", 0, 0, 0, 0, 0)
    with pytest.raises(ValueError):
        S.simuliere_kern(np.array([[1, 1, 1]]), lambda *a: 1.0, "irgendwas")


def test_kann_beginnen_wartender_freie_kraft_und_freier_platz():
    plaetze = (12, 8, 8)
    kraefte = np.array([[3, 3, 4]] * 4)
    q = np.array([[2, 0, 0], [0, 0, 0], [5, 6, 0], [3, 0, 0]])
    besetzt = np.array([[1, 0, 0], [0, 0, 0], [2, 0, 0], [3, 0, 0]])
    # 0: wartet einer, Kraft frei, Platz frei; 1: niemand wartet; 2: Prüfung hat 6 Lkw, 2 Plätze durch laufende Einfahrten vergeben (blockiert); 3: alle Kräfte besetzt
    assert S.kann_beginnen(q, besetzt, kraefte, 0, plaetze).tolist() == [True, False, False, False]
    assert S.kann_beginnen(np.array([[0, 0, 3]]), np.array([[0, 0, 2]]), np.array([[3, 3, 4]]), 2, plaetze).tolist() == [True]


def test_ankunft_an_der_vollen_einfahrt_wird_abgewiesen_und_verbraucht_eine_zwischenankunftszeit():
    z = S._Zustand(np.array([[1, 1, 1], [1, 1, 1]]), (12, 8, 8), False)
    z.q[0, 0] = 12
    S._ankunft(z, np.array([0, 1]), lambda sim, zweck, index: np.full(sim.size, 18.0), "je_zweck", 18.0, (12, 8, 8), None)
    assert z.abgewiesen.tolist() == [1, 0] and z.q[:, 0].tolist() == [12, 1]
    assert z.ankuenfte.tolist() == [1, 1] and z.naechste_ankunft.tolist() == [1.0, 1.0] and z.verbraucht.tolist() == [1, 1]


def test_bedienende_rueckt_den_lkw_weiter():
    z = S._Zustand(np.array([[2, 2, 2]]), (12, 8, 8), True)
    z.q[0] = [2, 0, 1]
    z.besetzt[0] = [1, 0, 1]
    z.ende[0, 0] = 0.5                       # Stufe 0, Arbeitsplatz 0
    z.lkw_im_platz[0, 0] = 7
    S._bedienende(z, np.array([0]), np.array([0]))
    assert z.q[0].tolist() == [1, 1, 1] and z.besetzt[0].tolist() == [0, 0, 1] and math.isinf(z.ende[0, 0])
    assert int(z.entnehmen(np.array([0]), 1)[0]) == 7


def test_varianten_schluessel_und_stroeme():
    assert S.varianten_schluessel((3, 3, 4)) == 334
    q = S.Stroeme(1, [5, 5], [0, 334])
    a, b = q(np.array([0]), 1, np.array([3])), q(np.array([1]), 1, np.array([3]))
    assert a != b
    assert q(np.array([0]), 1, np.array([3])) == S.zieh_exp(S.strom_zustand(1, 5, 1, 0), 3)


# --- Vorrat: gemeinsam und unabhängig, Verschiebung --------------------------------------------------------------------------------------------------
def test_ziehquelle_gemeinsam_zieht_eine_zeile_fuer_alle_unabhaengig_je_variante():
    ertrag = np.arange(1000)[:, None] * 100.0 + np.arange(4)[None, :]
    wdh, var, j = np.zeros(4, int), np.arange(4), np.full(4, 5)
    q = W.ziehquelle(ertrag, 3, True)
    werte = q.aus_start(q.starts(wdh, var), var, j, wdh)
    assert len(set((werte // 100).tolist())) == 1 and (werte % 100).tolist() == [0, 1, 2, 3]
    q = W.ziehquelle(ertrag, 3, False)
    werte = q.aus_start(q.starts(wdh, var), var, j, wdh)
    assert len(set((werte // 100).tolist())) > 1 and (werte % 100).tolist() == [0, 1, 2, 3]


def test_verschiebung_auf_die_wahrheit():
    roh = np.array([[1.0, 10.0], [3.0, 14.0]])
    neu, d = W.verschiebe_auf_wahrheit(roh, [5.0, 11.0])
    assert d.tolist() == [3.0, -1.0] and neu.mean(axis=0).tolist() == [5.0, 11.0]
    assert np.var(neu[:, 0]) == np.var(roh[:, 0])


def test_vorrat_spaltenmittel_sind_exakt_die_wahrheit():
    v = W.lade()
    assert np.allclose(v.kosten.mean(axis=0), v.wahrheit, atol=1e-9)
    assert v.k == 15 and v.namen[v.index((3, 3, 4))] == "(3,3,4)"


# --- Handbeispiel A und D ----------------------------------------------------------------------------------------------------------------------------
def test_handbeispiel_a_grundgleichung():
    sx, sy, rho = 26.2, 23.8, 0.909
    unab, gem = sx ** 2 + sy ** 2, sx ** 2 + sy ** 2 - 2 * rho * sx * sy
    assert unab == pytest.approx(1252.88, abs=0.005) and gem == pytest.approx(119.27, abs=0.05)
    assert unab / gem == pytest.approx(10.5, abs=0.05)


def test_handbeispiel_d_sphaerizitaet():
    x = mit_kovarianz(SIGMA_D, 50).T[None]                          # (1, 3, 50) mit exakt dieser Stichprobenkovarianz
    paare = KN.differenz_varianzen(x)[0][np.triu_indices(3, 1)]
    assert paare == pytest.approx([2.0, 8.0, 8.0])
    assert NM.nm_pooled_var(x)[0] == pytest.approx(6.0)
    assert NM.nm_bonf_var(x)[0] == pytest.approx(8.0)
    assert W.greenhouse_geisser(SIGMA_D) == pytest.approx(9 / 13)
    assert W.greenhouse_geisser(4 * np.eye(3)) == pytest.approx(1.0)
    assert math.sqrt(6 / 8) == pytest.approx(0.866, abs=5e-4)


def test_differenz_varianz_matrix_und_korrelationen():
    x = mit_kovarianz(SIGMA_D, 40)
    d = W.differenz_varianz_matrix(x)
    assert d[0, 1] == pytest.approx(2.0) and d[0, 2] == pytest.approx(8.0) and d[1, 1] == pytest.approx(0.0, abs=1e-9)
    assert W.paar_korrelationen(x) == pytest.approx([0.75, 0.0, 0.0], abs=1e-9)


# --- Handbeispiel C: dieselben fünf Werte, zwei Paarungen ---------------------------------------------------------------------------------------------
def _quelle_c(b, laenge=500):
    """Erträge = minus Kosten; ab dem sechsten Lauf wiederholen beide ihr Mittel 13 bzw. 15 (die „Spielannahme“, dass die mittlere Differenz 2 bleibt)."""
    ya = [-v for v in A_KOSTEN] + [-13.0] * (laenge - 5)
    yb = [-v for v in b] + [-15.0] * (laenge - 5)
    return FeldQuelle(np.array([[ya, yb]]))


def test_handbeispiel_c_kennzahlen():
    for b, vd in ((B_GEPAART, 1.0), (B_VERMISCHT, 49.5)):
        x = np.array([[[-v for v in A_KOSTEN], [-v for v in b]]], float)
        m, s2 = RI.kennwerte(x)
        assert m[0].tolist() == [-13.0, -15.0] and s2[0].tolist() == [21.0, 28.5]
        assert KN.differenz_varianzen(x)[0, 0, 1] == pytest.approx(vd)
        assert NM.nm_pooled_var(x)[0] == pytest.approx(vd) and NM.nm_bonf_var(x)[0] == pytest.approx(vd)     # k = 2: beide Fassungen gleich


def test_handbeispiel_c_kn_gepaart_scheidet_b_sofort_aus_vermischt_erst_bei_r_86():
    h2 = KN.kn_h2(2, 5)
    eta = h2 / 8
    assert eta == pytest.approx((math.sqrt(10) - 1) / 2) and h2 == pytest.approx(8.649, abs=5e-4)
    assert KN.kn_grenze(1.0, 5, h2, 1.0) == pytest.approx(0.365, abs=5e-4)
    assert KN.kn_grenze(49.5, 5, h2, 1.0) == pytest.approx(42.31, abs=0.01)
    gepaart = KN.kn(_quelle_c(B_GEPAART), 1, 2, 1.0, 5)
    assert gepaart.wahl[0] == 0 and gepaart.N[0].tolist() == [5, 5]
    vermischt = KN.kn(_quelle_c(B_VERMISCHT), 1, 2, 1.0, 5)
    assert vermischt.wahl[0] == 0 and vermischt.N[0].tolist() == [86, 86]
    assert KN.kn_grenze(49.5, 429, h2, 1.0) == 0.0 and KN.kn_grenze(49.5, 428, h2, 1.0) > 0.0


def test_handbeispiel_c_rinott_und_nsgs_sehen_die_paarung_nicht():
    h = K.rinott_h(2, 5)
    assert h == pytest.approx(3.107, abs=2e-3)
    for b in (B_GEPAART, B_VERMISCHT):
        q = _quelle_c(b)
        r = RI.rinott(q, 1, 2, 1.0, 5)
        assert r.N[0].tolist() == [203, 276] and r.laeufe[0] == 479
        t = NS.nsgs_t(2, 5, 0.025)
        assert t == pytest.approx(2.7764, abs=5e-4)
        assert NS.nsgs_weiten(np.array([21.0, 28.5]), 5, t)[0, 1] == pytest.approx(8.736, abs=2e-3)
        assert NS.nsgs_streiche(np.array([-13.0, -15.0]), np.array([21.0, 28.5]), 5, t, 1.0).tolist() == [True, True]


def test_nm_umfang_und_konstanten():
    assert NM.nm_umfang(6.0, 2.0, 1.0, 5) == 24 and NM.nm_umfang(0.5, 2.0, 1.0, 5) == 5
    assert NM.nm_g(2, 5) == pytest.approx(NM.nm_bonf_t(2, 5), abs=1e-8)
    assert NM.nm_g(15, 20) < NM.nm_bonf_t(15, 20)
    for bad in ((1, 5), (3, 1)):
        with pytest.raises(ValueError):
            NM.nm_g(*bad)
    with pytest.raises(ValueError):
        NM.konstante("xyz", 3, 5)


def test_gute_menge_zaehlt_weniger_als_delta():
    assert M.gute_menge([0.0, -0.5, -1.0, -2.0], 1.0).tolist() == [True, True, False, False]


def test_zaehlung():
    class E:
        wahl = np.array([0, 1, 2, 0])
        laeufe = np.array([10, 20, 30, 40])

    z = M.zaehlung(E(), [0.0, -0.5, -2.0], 1.0)
    assert (z["laeufe"], z["x"], z["y"], z["M"]) == (25.0, 2, 3, 4)
    assert z["eoc"] == pytest.approx((0.5 + 2.0) / 4)


def test_laeufe_der_ersten_stufe_gleich_den_laeufen_des_ganzen_verfahrens():
    v = W.lade()
    for verfahren in M.ZWEISTUFIG:
        q = W.ziehquelle(v.ertrag(), 8, True)
        a = M.laeufe_stufe1(verfahren, q, 30, 15, 5.0, 20)
        b = M.laufe(verfahren, q, 30, 15, 5.0, 20).laeufe
        assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        M.laeufe_stufe1("kn", q, 2, 15, 5.0, 20)


def test_abstimmen_erweitert_das_raster_nur_am_oberen_rand():
    v = W.lade()
    q = W.ziehquelle(v.ertrag(), 1001, False)
    a = M.abstimmen("rinott", q, 15, 2.0, 100, raster=(10, 20, 40), erweiterung=(80, 160))
    assert list(a["laeufe_je_n0"]) == ["10", "20", "40", "80", "160"] and a["n0"] == 160 and a["rand"]
    b = M.abstimmen("rinott", q, 15, 20.0, 100, raster=(10, 80, 640), erweiterung=(1280,))
    assert "1280" not in b["laeufe_je_n0"]


def test_gleichverteilung_erstes_n_ab_dem_durchgehend_erfuellt():
    ertrag = np.array([[0.0, -10.0], [0.0, -10.0]])                  # die erste ist immer besser
    r = M.gleichverteilung(ertrag, True, np.array([0.0, -10.0]), 2.0, 5, 20, 1)
    assert r["n_pgs"] == 1 and r["n_eoc"] == 1 and r["pgs"].tolist() == [1.0] * 5


# --- die Spur eines Laufs ------------------------------------------------------------------------------------------------------------------------------
def test_streichungen_zaehlen_die_laeufe_und_nennen_eine_ueberschreitung():
    lauf = ev.ein_lauf(5, 20, True, 4711)
    z = ev.streichungen(lauf)
    assert len(z) == 14 and z[-1]["dabei"] == 1
    assert z[-1]["laeufe_bisher"] == lauf.laeufe
    assert all(x["rueckstand"] > x["grenze"] for x in z)
    assert not lauf.pruefe()


def test_pruefe_erkennt_eine_falsche_streichung():
    lauf = ev.ein_lauf(5, 20, False, 3)
    lauf.ergebnis.spur[0]["ausgeschieden"] = lauf.ergebnis.spur[0]["ausgeschieden"] + [lauf.wahl]
    assert lauf.pruefe()


def test_frischer_lauf_hat_unverschobene_schichten_und_zaehlt_sie():
    lauf = ev.ein_lauf(10, 20, True, 7, frisch=True)
    assert lauf.frisch and lauf.schichten >= lauf.laeufe and not lauf.pruefe()
