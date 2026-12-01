"""Frisch simulierte Schichten dürfen für keinen Zufalls-Seed, den die Seitenleiste erlaubt, die Schichten einer vorgerechneten Messung sein.

Der Zustand eines Stroms entsteht aus der Kette (Zufalls-Seed, Bereich, Schichtnummer, Zweck, Variante). Zwei Schichten haben dieselben Ströme, wenn schon die
Kette bis zur Schichtnummer übereinstimmt. Geprüft wird das an Beispielen (die Seeds der vorgerechneten Rechnungen) und für alle Seeds von 0 bis SEED_MAX."""

import sys
from pathlib import Path

import numpy as np
import pytest

import azz_constants as C
import azz_frisch as F
import azz_rng as R
import azz_synchron as S
import azz_vehikel as V
import azz_vorrat as W

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import azz_make_tables as T  # noqa: E402

LAEUFE = np.arange(100)[None, :, None]           # (Wiederholung, Lauf, Variante)
VARIANTEN = np.arange(15)[None, None, :]


def _frische_kosten(seed, gemeinsam):
    """Die Kosten, die der Knopf „frisch simulieren“ in den Läufen 0 bis 99 aller 15 Verteilungen sieht."""
    q = F.quelle(seed, gemeinsam)
    return -q.aus_start(np.zeros(1, dtype=np.uint64), VARIANTEN, LAEUFE, np.zeros(1, dtype=np.int64))[0]


@pytest.mark.parametrize("gemeinsam,modus", [(True, "je_zweck"), (False, "unabhaengig")])
def test_knopf_mit_dem_seed_des_vorrats_liefert_nicht_die_vorratsschichten(gemeinsam, modus):
    """Mit dem Zufalls-Seed 30 (Seed des Vorrats und der Vorräte der Stromregeln) müssen die frischen Schichten andere sein als die Zeilen 0 bis 99."""
    vorrat = W.erzeuge_zeilen(0, 100, modus, W.VORRAT_SEED)
    frisch = _frische_kosten(W.VORRAT_SEED, gemeinsam)
    assert frisch.shape == vorrat.shape == (100, 15)
    assert np.mean(np.isclose(frisch, vorrat, rtol=1e-9, atol=1e-9)) < 0.05


@pytest.mark.parametrize("gemeinsam", [True, False])
def test_knopf_mit_dem_seed_der_gegenprobe_liefert_nicht_deren_schichten(gemeinsam):
    """Mit dem Zufalls-Seed 3003 darf der Knopf nicht die erste Wiederholung der vorgerechneten frischen Gegenprobe nachspielen."""
    gegenprobe = T.frische_quelle(gemeinsam)
    alt = -gegenprobe.aus_start(np.zeros(1, dtype=np.uint64), VARIANTEN, LAEUFE, np.zeros(1, dtype=np.int64))[0]
    neu = _frische_kosten(C.FRISCH_SEED, gemeinsam)
    assert np.mean(np.isclose(neu, alt, rtol=1e-9, atol=1e-9)) < 0.05


def test_gegenprobe_bleibt_im_bereich_der_eingefrorenen_tabellen():
    """Die vorgerechnete Gegenprobe benutzt weiter den Bereich, mit dem die Tabelle erzeugt wurde, und ihren festen Seed."""
    q = T.frische_quelle(True)
    assert (q.seed, q.bereich) == (C.FRISCH_SEED, S.ZWECK_SYNCHRON)
    assert F.quelle(1, True).bereich == F.BEREICH_LIVE != S.ZWECK_SYNCHRON


def test_bereich_geht_in_den_stromzustand_ein():
    laeufe = np.arange(5)
    a = S.Stroeme(7, laeufe, 0).start
    assert np.array_equal(a, S.Stroeme(7, laeufe, 0, bereich=S.ZWECK_SYNCHRON).start)
    assert not np.any(a == S.Stroeme(7, laeufe, 0, bereich=F.BEREICH_LIVE).start)
    assert int(S.Stroeme(7, laeufe, 0, bereich=F.BEREICH_LIVE).start[3, 2]) == int(R.strom_start(7, F.BEREICH_LIVE, 3, 2, 0))


# --- alle wählbaren Seeds -------------------------------------------------------------------------------------------------------------------------

_G_INVERS = np.uint64(pow(0x9E3779B97F4A7C15, -1, 1 << 64))
# vorgerechnet: (Name, Seed, Bereich, kleinste, größte Schichtnummer)
VORGERECHNET = (("Vorrat und Stromregel-Vorräte", W.VORRAT_SEED, S.ZWECK_SYNCHRON, 0, W.ZEILEN - 1),
                ("frische Gegenprobe", C.FRISCH_SEED, S.ZWECK_SYNCHRON, 0, 1000 * F.LAUF_FAKTOR))
# live mit dem Seed der Seitenleiste: (Name, Bereich, kleinste, größte Schichtnummer)
LIVE = (("Knopf frisch simulieren", F.BEREICH_LIVE, 0, C.PRIM_MAX_R + F.BLOCK),
        ("Experimente 1 und 3", S.ZWECK_SYNCHRON, C.LIVE_LAUF_OFFSET, C.LIVE_LAUF_OFFSET + max(C.LIVE_ZEILEN, C.E1_ZEILEN_MAX) - 1))


@pytest.mark.parametrize("live", LIVE, ids=[x[0] for x in LIVE])
def test_kein_waehlbarer_seed_trifft_eine_vorgerechnete_schicht(live):
    """Kette bis zur Schichtnummer: z = strom_start(Seed, Bereich), dann mix(z + (Schicht + 1)·G). Weil mix umkehrbar ist, stimmen zwei Schichten genau dann
    überein, wenn (z_live − z_fest)·G⁻¹ gleich dem Unterschied der Schichtnummern ist. Für alle Seeds 0 bis SEED_MAX liegt dieser Wert außerhalb jedes
    möglichen Unterschieds."""
    _, bereich, live_von, live_bis = live
    seeds = np.arange(C.SEED_MAX + 1, dtype=np.int64)
    z_live = R.strom_start(seeds, bereich)
    for name, seed_fest, bereich_fest, fest_von, fest_bis in VORGERECHNET:
        with np.errstate(over="ignore"):
            d = ((z_live - R.strom_start(seed_fest, bereich_fest)) * _G_INVERS).astype(np.int64)    # mit Vorzeichen
        treffer = (d >= fest_von - live_bis) & (d <= fest_bis - live_von)
        if treffer.any():
            # nur zulässig, wenn derselbe Anfang der Kette (d = 0) mit getrennten Schichtnummern zusammentrifft
            assert np.all(d[treffer] == 0), (name, seeds[treffer][:5])
            assert live_von > fest_bis or live_bis < fest_von, (name, seeds[treffer][:5])


def test_die_probe_erkennt_den_alten_fehler():
    """Gegenprobe der Probe: Im alten Bereich träfe der Seed 30 die Schichten des Vorrats (gleicher Anfang der Kette, überlappende Schichtnummern)."""
    z = R.strom_start(W.VORRAT_SEED, S.ZWECK_SYNCHRON)
    assert int(z) == int(R.strom_start(30, S.ZWECK_SYNCHRON))
    assert np.array_equal(S.strom_zustand(30, np.arange(10), S.ANKUNFT), S.strom_zustand(W.VORRAT_SEED, np.arange(10), S.ANKUNFT))
    assert V.verteilungen(15)[0] == (2, 2, 6)
