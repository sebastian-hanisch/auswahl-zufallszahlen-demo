"""Eingefrorene Dateien: Form, Prüfsummen, Zusammengehörigkeit und eine neu gerechnete Teilmenge."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import azz_constants as C
import azz_evaluation as ev
import azz_vehikel as V
import azz_vorrat as W

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import azz_make_tables as T  # noqa: E402


def test_vorrat_form_pruefsumme_und_wahrheit():
    with np.load(W.DATEI) as d:
        roh, wahr, summe, seed = d["kosten"], d["wahrheit"], str(d["pruefsumme"]), int(d["seed"])
    assert roh.shape == (20_000, 15) and roh.dtype == np.float32 and seed == W.VORRAT_SEED
    assert W.pruefsumme(roh) == summe
    assert np.allclose(wahr, V.wahrheit_alle(V.verteilungen(15)), rtol=0, atol=1e-8)
    assert W.DATEI.stat().st_size < 5e6


def test_neu_gerechnete_zeilen_stimmen_mit_dem_vorrat():
    with np.load(W.DATEI) as d:
        roh = d["kosten"]
    neu = W.erzeuge_zeilen(12_300, 12_400).astype(np.float32)
    assert np.mean(~np.isclose(neu, roh[12_300:12_400], rtol=1e-5, atol=1e-4)) <= 0.002


def test_tabellen_pruefsumme_vorrat_und_schluessel():
    daten = json.loads(T.ZIEL_DATEI.read_text(encoding="utf-8"))
    assert T.inhalt_summe(daten) == daten["pruefsumme"]
    with np.load(W.DATEI) as d:
        assert str(d["pruefsumme"]) == daten["vorrat_pruefsumme"]
    for teil, schluessel in T.erwartete_schluessel().items():
        assert sorted(daten[teil]) == sorted(schluessel), teil
    assert T.ZIEL_DATEI.stat().st_size < 5e6


def test_seeds_getrennt():
    s = [C.ABSTIMM_SEED, C.MESS_SEED, C.FRISCH_SEED, C.SYNTH_SEED, C.GLEICH_SEED, W.VORRAT_SEED, C.DEFAULT_SEED]
    assert len(set(s)) == len(s)
    assert ev.tabellen()["seeds"] == {"abstimm": C.ABSTIMM_SEED, "mess": C.MESS_SEED, "frisch": C.FRISCH_SEED, "synth": C.SYNTH_SEED, "gleich": C.GLEICH_SEED}


@pytest.mark.parametrize("schema,verfahren", [("gemeinsam", "kn"), ("unabhaengig", "nsgs")])
def test_eine_vorgerechnete_zelle_neu(schema, verfahren):
    ertrag, wahr = T.lage_daten("natur", 5)
    key = f"natur|5|{schema}|{verfahren}"
    n0 = ev.tabellen()["abstimmung"][key]["n0"]
    neu = T.zelle(ertrag, wahr, schema == "gemeinsam", verfahren, 5, n0, T.m_messen("natur", verfahren, 5, schema == "gemeinsam"))
    for art in C.ARTEN:
        alt = ev.tabellen()["zellen"][key][art]
        assert neu[art]["laeufe"] == pytest.approx(alt["laeufe"], rel=1e-6)
        assert abs(neu[art]["x"] - alt["x"]) <= 2


def test_frische_probe_neu():
    f = ev.frisch_zelle("gemeinsam", "kn", 5)
    r = T.frisch_stueck("gemeinsam", "kn", 5, f["n0"], 0, 6)
    assert sum(a == b for a, b in zip(r["laeufe"], f["probe"]["laeufe"][:6])) >= 5


@pytest.mark.parametrize("werkzeug", ["azz_make_tables.py", "azz_make_pool.py"])
def test_pruefaufruf_mit_umgeleiteter_cp1252_ausgabe(werkzeug):
    """Windows ohne UTF-8-Modus schreibt eine umgeleitete Ausgabe in cp1252; die Erzeuger geben Zeichen wie δ und ρ aus und dürfen daran nicht abbrechen."""
    umgebung = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONUTF8="0")
    lauf = subprocess.run([sys.executable, str(ROOT / "tools" / werkzeug), "--check"], capture_output=True, env=umgebung, stdin=subprocess.DEVNULL,
                          timeout=600)
    assert lauf.returncode == 0, lauf.stderr.decode("utf-8", "replace")[-2000:]


def test_protokollzeile_ersetzt_nicht_darstellbare_zeichen(monkeypatch):
    """Auch die Protokollzeilen der rechnenden Teile (nicht nur die von --check) dürfen an keinem Zeichen scheitern."""
    puffer = io.BytesIO()
    strom = io.TextIOWrapper(puffer, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", strom)
    T.log("δ = 5, ρ = −0,9", {"Schlüssel": "Läufe"})
    strom.flush()
    assert puffer.getvalue().decode("cp1252").startswith("? = 5, ? = ?0,9 {'Schlüssel': 'Läufe'}")


def test_synthetische_zelle_neu():
    alt = ev.synth(2, -0.9, "rinott")
    neu = T.synth_zelle("rinott", 2, -0.9, 20_000)
    # erste 20 000 von 200 000 Wiederholungen: gleiche Schlüssel, Quote innerhalb von 4 Standardfehlern
    assert abs(neu["x"] / neu["M"] - alt["x"] / alt["M"]) < 4 * np.sqrt(0.1 * 0.9 / 20_000)
    assert neu["laeufe"] == pytest.approx(alt["laeufe"], rel=0.02)


def test_zellen_mit_gleichem_n0_haben_dieselbe_messung():
    for key, z in ev.tabellen()["zellen"].items():
        if z["std"]["n0"] == z["abg"]["n0"]:
            assert z["std"] == z["abg"], key


def test_abstimmung_liegt_auf_dem_raster_und_rand_ist_markiert():
    import azz_messung as M

    for key, a in ev.tabellen()["abstimmung"].items():
        je = {int(n): v for n, v in a["laeufe_je_n0"].items()}
        assert a["n0"] in M.RASTER + M.ERWEITERUNG and a["n0"] == min(je, key=je.get), key
        assert a["rand"] == (a["n0"] in (M.RASTER[0], max(je))), key
