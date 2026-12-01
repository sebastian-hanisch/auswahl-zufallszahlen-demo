"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben.

Die Hervorhebung ist zustandslos (`aktives_preset` vergleicht jeden Regler aus SETTING_SPECS mit dem Preset). Die Tests stellen sicher, dass
wirklich JEDER Regler der Seite (Seitenleiste und Experimente) dort steht: sonst bliebe das Preset trotz Änderung markiert."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import azz_constants as C
import azz_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")
# Regler, die erst erscheinen, wenn ein anderes Beispiel gewählt ist: (Regler, Wahl, die ihn sichtbar macht)
SICHTBAR = {"e4_zuordnung": ("e4_lage", "konstruiert")}


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    """Button-Typ je Preset-Name (die Preset-Buttons der Seitenleiste)."""
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} wird nicht gezeichnet")


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_beim_start_ist_genau_das_erste_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es_im_naechsten_lauf(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]


def test_jeder_regler_der_seite_steht_in_setting_specs():
    for lage in ("natur", "konstruiert"):
        at = _app()
        at.radio(key="e4_lage").set_value(lage).run()
        assert not at.exception
        schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at, art) if w.key}
        fehlt = schluessel - set(P.SETTING_SPECS)
        assert not fehlt, f"Regler {sorted(fehlt)} fehlen in SETTING_SPECS: ihre Änderung hebt das aktive Preset nicht auf"
        if lage == "konstruiert":
            assert schluessel == set(P.SETTING_SPECS)


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    if state_key in SICHTBAR:
        wahl, wert = SICHTBAR[state_key]
        _regler(at, wahl).set_value(wert).run()
    spec = P.SETTING_SPECS[state_key]
    regler = _regler(at, state_key)
    if spec.options:
        neu = next(o for o in spec.options if o != regler.value)
    else:
        neu = spec.hi if regler.value != spec.hi else spec.lo
    regler.set_value(neu).run()
    assert not at.exception
    erstes = next(iter(C.PRESETS))
    markiert = [n for n, typ in _typen(at).items() if typ == "primary"]
    assert erstes not in markiert
    for n in markiert:                     # markiert ist höchstens ein Preset, das genau diese Einstellung hat
        assert C.PRESETS[n][state_key] == neu
    at.sidebar.button(key=f"preset_{erstes}").click().run()
    assert _typen(at)[erstes] == "primary"


def test_ausgeblendeter_regler_behaelt_seinen_wert():
    at = _app()
    at.radio(key="e4_lage").set_value("konstruiert").run()
    at.selectbox(key="e4_zuordnung").set_value("kleinste").run()
    at.radio(key="e4_lage").set_value("natur").run()
    assert not at.exception and "e4_zuordnung" not in {w.key for w in at.selectbox}
    at.radio(key="e4_lage").set_value("konstruiert").run()
    assert at.selectbox(key="e4_zuordnung").value == "kleinste"
