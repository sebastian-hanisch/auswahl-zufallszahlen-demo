"""Presets und Permalink: vollständig, in den Grenzen, Einrasten, aktives Preset."""

import pytest

import azz_constants as C
import azz_presets as P


def test_jedes_preset_setzt_jeden_regler_mit_gueltigem_wert():
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.SETTING_SPECS), name
        for key, wert in preset.items():
            spec = P.SETTING_SPECS[key]
            if spec.options:
                assert wert in spec.options, (name, key, wert)
            else:
                assert spec.lo <= wert <= spec.hi, (name, key, wert)
        assert C.PRESET_HELP.get(name)


def test_presets_sind_paarweise_verschieden():
    werte = [tuple(sorted(p.items())) for p in C.PRESETS.values()]
    assert len(set(werte)) == len(werte)
    assert list(C.PRESETS) == ["Standard (δ = 5, gemeinsam)", "Unabhängig", "Ein Strom für alles", "Ungünstigste Lage", "Kleines δ"]


def test_url_parameter_sind_eindeutig():
    namen = [s.url_param for s in P.SETTING_SPECS.values()]
    assert len(set(namen)) == len(namen)


@pytest.mark.parametrize("key,roh,erwartet", [
    ("prim_delta", "3", 2), ("prim_delta", "99", 10), ("prim_n0", "30", 20), ("prim_n0", "abc", None), ("prim_schema", "quatsch", None),
    ("prim_schema", "unabhaengig", "unabhaengig"), ("seed", "-5", 0), ("seed", "1000000000", C.SEED_MAX), ("e1_zeilen", "50", 100),
    ("e5_rho", "-0.6", -0.5), ("e5_rho", "nan", None), ("e3_modus", "ein_strom", "ein_strom"), ("e1_a", "(9,9,9)", None)])
def test_einrasten(key, roh, erwartet):
    assert P.einrasten(P.SETTING_SPECS[key], roh) == erwartet


def test_standardpaar_sind_die_zwei_besten():
    assert C.STANDARD_PAAR == ("(3,3,4)", "(2,4,4)") and set(C.STANDARD_PAAR) <= set(P.NAMEN) and len(P.NAMEN) == 15
