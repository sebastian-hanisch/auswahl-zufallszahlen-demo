"""Ausblendbare Regler (KEPT): Permalink und Preset legen ihren Wert nur in KEPT ab, nie im Zustand des Reglers. Sonst zeigt der Regler später den
Mindestwert, während die App mit dem gesetzten Wert rechnet (nur im echten Browser sichtbar; der Zustand ist hier die prüfbare Invariante)."""

import pytest
from streamlit.testing.v1 import AppTest

import azz_constants as C
import azz_presets as P


def _load(modul):
    import importlib

    import streamlit as st

    P_ = importlib.import_module(modul)
    P_.load_permalink_settings()
    P_.init_session_state_defaults()
    st.session_state["stale"] = sorted(k for k in P_.KEPT if k in st.session_state)
    st.session_state["kept"] = sorted(v for v in P_.KEPT.values() if v in st.session_state)


def _preset(modul, name):
    import importlib

    import streamlit as st

    P_ = importlib.import_module(modul)
    P_.init_session_state_defaults()
    P_.apply_preset(name)
    st.session_state["stale"] = sorted(k for k in P_.KEPT if k in st.session_state)
    st.session_state["kept"] = sorted(v for v in P_.KEPT.values() if v in st.session_state)
    for key in P_.KEPT:
        P_.seed_widget(key)
    st.session_state["seeded"] = [st.session_state[k] == st.session_state[v] for k, v in P_.KEPT.items()]


def test_permalink_schreibt_fuer_ausblendbare_regler_nur_kept():
    at = AppTest.from_function(_load, args=("azz_presets",))
    for state_key, spec in P.SETTING_SPECS.items():
        if state_key in P.KEPT:
            at.query_params[spec.url_param] = str(spec.default)
    at.run()
    assert not at.exception
    assert at.session_state["stale"] == []
    assert at.session_state["kept"] == sorted(P.KEPT.values())


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_schreibt_nur_kept_und_seed_widget_holt_den_wert_zurueck(name):
    at = AppTest.from_function(_preset, args=("azz_presets", name))
    at.run()
    assert not at.exception
    assert at.session_state["stale"] == []
    assert at.session_state["kept"] == sorted(P.KEPT.values())
    assert all(at.session_state["seeded"])
