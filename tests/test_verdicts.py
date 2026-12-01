"""Verdikte: jede reine Funktion an ihren Schwellen, jeder Zweig, jede Zahl im Text."""

import math

import pytest

import azz_constants as C
import azz_verdikte as VD


@pytest.mark.parametrize("f,klasse", [(1.25, "spart"), (6.5, "spart"), (1.2499, "spart_wenig"), (1.0501, "spart_wenig"), (1.05, "kaum"), (1.0, "kaum"),
                                      (0.95, "kaum"), (0.9499, "mehr"), (0.5, "mehr")])
def test_faktor_klasse_an_den_schwellen(f, klasse):
    assert VD.faktor_klasse(f) == klasse


def test_faktor_text():
    assert VD.faktor_text(1.234) == "1,23" and VD.faktor_text(14.26) == "14,3" and VD.faktor_text(2127.2) == "2 127"


@pytest.mark.parametrize("f,art,wort", [(4.41, "success", "spart"), (1.1, "info", "wenig"), (1.0, "info", "kaum"), (0.88, "warning", "mehr")])
def test_verdikt_verfahren(f, art, wort):
    a, t = VD.verdikt_verfahren("kn", f, 0.55, 0.5)
    assert a == art and wort in t and "PCS gemeinsam 55,0 %" in t and "unabhängig 50,0 %" in t and VD.faktor_text(f) in t
    assert "außerhalb" not in t
    assert "außerhalb der Voraussetzung" in VD.verdikt_verfahren("rinott", f, 0.5, 0.5)[1]
    assert "außerhalb der Voraussetzung" in VD.verdikt_verfahren("nsgs", f, 0.5, 0.5)[1]
    assert "Sphärizität" in VD.verdikt_verfahren("nm_sph", f, 0.5, 0.5)[1]


def test_verdikt_nm_gegen_kn_nennt_die_pcs_beider():
    a, t = VD.verdikt_nm_gegen_kn("nm_bonf", 12000, 0.64, 1000, 0.55)
    assert a == "info" and "12,0-Fache" in t.replace("12,00", "12,0") and "ohne angeglichene PCS (KN 55,0 %, NM-bonf 64,0 %)" in t
    assert "ähnlich viele" in VD.verdikt_nm_gegen_kn("nm_sph", 1100, 0.5, 1000, 0.5)[1]
    assert "**weniger**" in VD.verdikt_nm_gegen_kn("nm_sph", 700, 0.5, 1000, 0.5)[1]


def test_verdikt_e1_alle_zweige():
    assert VD.verdikt_e1(None, "(3,3,4)", "(3,3,4)")[0] == "info" and "Zweimal dieselbe" in VD.verdikt_e1(None, "a", "a")[1]
    assert VD.verdikt_e1(1.5, "a", "b")[0] == "success"
    art, t = VD.verdikt_e1(1.4999, "a", "b")
    assert art == "info" and "ändert die Kopplung wenig" in t
    assert VD.verdikt_e1(0.8, "a", "b")[0] == "info"
    art, t = VD.verdikt_e1(0.79, "a", "b")
    assert art == "warning" and "**mehr**" in t


def test_verdikt_modus_alle_zweige():
    assert VD.verdikt_modus("unabhaengig", 0.0, 0.1, 1.0) == ("info", "Unabhängige Läufe: die Vergleichsbasis, keine Kopplung.")
    a, t = VD.verdikt_modus("ein_strom", 0.1999, 0.281, 1.03)
    assert a == "warning" and "kaum Kopplung" in t and "1,03" in t and "0,281" in t and "praktisch unabhängig" not in t
    a, t = VD.verdikt_modus("ein_strom", 0.2, 0.4, 1.03)
    assert a == "success" and "gekoppelt" in t and "0,200" in t
    assert "Vergleichsbasis" not in VD.verdikt_modus("je_zweck", 0.81, 0.99, 4.0)[1]
    assert "unabhängig mit unabhängig" in VD.verdikt_modus_rinott("unabhaengig", 1.0)[1]
    a, t = VD.verdikt_modus_rinott("je_zweck", 1.0)
    assert a == "info" and "kaum" in t and "Streuungen je Verteilung" in t
    assert VD.verdikt_modus_rinott("je_zweck", 1.3)[0] == "success"
    assert VD.verdikt_modus_rinott("je_zweck", 0.9)[0] == "warning"


def test_marke():
    assert VD.marke(20_000) == pytest.approx(0.95 - 3 * math.sqrt(0.95 * 0.05 / 20_000))
    assert VD.marke(20_000) == pytest.approx(0.9454, abs=5e-5)


def test_verdikt_lage_alle_zweige():
    a, t = VD.verdikt_lage("natur", 0.57, 4000, 0.111, 5)
    assert a == "info" and "nicht zugesagt" in t and "0,111" in t and "57,0 %" in t
    assert "mindestens δ = 5 vorn" in VD.verdikt_lage("natur", 0.99, 4000, 6.0, 5)[1]
    m = VD.marke(10_000)
    a, t = VD.verdikt_lage("konstruiert", m - 1e-6, 10_000, 0.111, 5)
    assert a == "warning" and "verfehlt hier ihre Zusage" in t
    a, t = VD.verdikt_lage("konstruiert", m, 10_000, 0.111, 5)
    assert a == "info" and "kein Beleg" in t


def test_verdikt_lage_andere():
    gut = {"kn": (0.97, 2000), "nsgs": (0.99, 4000), "rinott": (0.99, 4000), "nm_bonf": (0.995, 4000)}
    a, t = VD.verdikt_lage_andere(gut)
    assert a == "info" and "keine Zusage" in t
    a, t = VD.verdikt_lage_andere(dict(gut, kn=(0.90, 2000)))
    assert a == "error" and "nachrechnen" in t and "KN" in t
    a, t = VD.verdikt_lage_andere(dict(gut, rinott=(0.90, 4000)))
    assert a == "warning" and "Rinott" in t


def test_urteil_marke_an_den_grenzen():
    for m in (2_000, 20_000, 200_000):
        grenze = VD.marke(m)
        assert VD.urteil_marke(grenze - 1e-9, m) == "verfehlt" and VD.urteil_marke(grenze, m) == "nicht_messbar"
        assert VD.urteil_marke(0.95 - 1e-9, m) == "nicht_messbar" and VD.urteil_marke(0.95, m) == "erfuellt"
    # dieselbe PCS, andere Wiederholungszahl, anderes Urteil: die Regel hängt am Standardfehler
    assert VD.urteil_marke(0.9475, 200_000) == "verfehlt" and VD.urteil_marke(0.9475, 20_000) == "nicht_messbar"


@pytest.mark.parametrize("verfahren,k,rho,pcs,m,art,wort", [
    ("rinott", 2, -0.9, 0.9020, 200_000, "warning", "setzt unabhängige Varianten voraus"),
    ("nsgs", 10, -0.9, 0.9482, 200_000, "warning", "mehr als 3 Standardfehler unter 95 %"),
    ("nm_sph", 10, -0.9, 0.842, 200_000, "warning", "Sphärizitätsfassung"),
    ("nm_sph", 2, -0.9, 0.93, 200_000, "error", "nachrechnen"),
    ("kn", 10, -0.9, 0.93, 40_000, "error", "nachrechnen"),
    ("nm_bonf", 2, -0.9, 0.93, 200_000, "error", "nachrechnen"),
    ("rinott", 2, 0.0, 0.93, 200_000, "error", "nachrechnen"),
    ("nm_sph", 10, 0.0, 0.93, 200_000, "error", "nachrechnen"),
    ("rinott", 2, -0.25, 0.9470, 20_000, "info", "höchstens 3 Standardfehler"),
    ("kn", 2, -0.25, 0.9490, 40_000, "info", "nicht messbar"),
    ("rinott", 2, -0.25, 0.95, 20_000, "success", "keine Verletzung messbar"),
    ("nsgs", 10, -0.9, 0.96, 200_000, "success", "keine Verletzung messbar")])
def test_verdikt_e5_alle_zweige(verfahren, k, rho, pcs, m, art, wort):
    a, t = VD.verdikt_e5(verfahren, k, rho, pcs, m)
    assert a == art and wort in t and C.VERFAHREN_NAMEN[verfahren].split()[0][:3] in t.replace("Die Sphärizitätsfassung", "NM-sph")
    assert "kein festes Urteil" not in t and "An der Marke" not in t and ganz_format(m) in t or a == "warning" and verfahren == "nm_sph"


def ganz_format(n):
    return f"{n:,}".replace(",", " ")


def test_verdikt_e5_deutlich_nur_unter_94_prozent():
    assert "deutlich (unter 94 %)" in VD.verdikt_e5("rinott", 2, -0.9, 0.9030, 200_000)[1]
    assert "deutlich" not in VD.verdikt_e5("rinott", 10, -0.9, 0.9476, 200_000)[1]


def test_verdikt_e5_nennt_die_vorgerechnete_zelle_nur_wenn_ihr_urteil_abweicht():
    ohne = VD.verdikt_e5("rinott", 2, -0.25, 0.9470, 20_000, (0.9437, 200_000))[1]
    assert "Vorgerechnet mit 200 000 Wiederholungen: 94,37 %, mehr als 3 Standardfehler unter 95 %." in ohne
    gleich = VD.verdikt_e5("rinott", 2, -0.9, 0.9040, 20_000, (0.9030, 200_000))[1]
    assert "Vorgerechnet" not in gleich
    assert "nicht unter 95 %" in VD.verdikt_e5("nsgs", 2, -0.25, 0.9499, 20_000, (0.9543, 200_000))[1]
    assert "höchstens 3 Standardfehler." in VD.verdikt_e5("nsgs", 2, -0.25, 0.9510, 20_000, (0.9495, 2_000))[1]


def test_verdikt_lauf_alle_zweige():
    a, t = VD.verdikt_lauf(300, 25, "(3,3,4)", True, 0.0, True, 5.0)
    assert a == "success" and "die beste" in t and "aus dem Vorrat" in t and "300" in t
    a, t = VD.verdikt_lauf(300, 25, "(2,4,4)", False, 0.111, True, 5.0)
    assert a == "info" and "0,111" in t and "gute Wahl" in t
    a, t = VD.verdikt_lauf(300, 25, "(3,4,3)", False, 29.723, False, 5.0)
    assert a == "warning" and "29,723" in t
    a, t = VD.verdikt_lauf(10**7, 100_000, "(3,3,4)", True, 0.0, True, 5.0, abgebrochen=True)
    assert a == "warning" and "abgebrochen" in t
    assert "frisch simulierten" in VD.verdikt_lauf(1, 1, "x", True, 0.0, True, 1.0, frisch=True)[1]


@pytest.mark.parametrize("f,art", [(4.4, "success"), (1.1, "info"), (1.0, "info"), (0.9, "warning")])
def test_verdikt_kern_nennt_laeufe_und_beide_pcs(f, art):
    a, t = VD.verdikt_kern(f, 344, 1463, 0.55, 0.51, 5, 20, 200)
    assert a == art and "344" in t and "1 463" in t and "55,0 %" in t and "51,0 %" in t and "nicht gleiche Güte" in t
