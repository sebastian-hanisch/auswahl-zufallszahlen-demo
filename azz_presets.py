"""Permalink (Begrenzen und Einrasten), Presets (Schnellstart in der Seitenleiste) und Zufalls-Seed-Button.

Der Regler für die Zuordnung der besten ist nur in der konstruierten Lage sichtbar (KEPT): Permalink und Preset legen seinen Wert nur in einem eigenen
Schlüssel ab, und `seed_widget` holt ihn unmittelbar vor dem Zeichnen zurück."""

import random
from dataclasses import dataclass

import streamlit as st

import azz_constants as C
import azz_vehikel as V


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple = ()


def _wahl(url, caster, default, options):
    return SettingSpec(url, caster, default, options=tuple(options))


_P = C.PRESETS[next(iter(C.PRESETS))]          # Voreinstellung = erstes Preset
NAMEN = tuple(V.name(s) for s in V.verteilungen(15))

SETTING_SPECS = {
    "prim_schema": _wahl("s", str, _P["prim_schema"], C.SCHEMATA),
    "prim_delta": _wahl("d", int, _P["prim_delta"], C.DELTA_LKW),
    "prim_n0": _wahl("n0", int, _P["prim_n0"], C.PRIM_N0),
    "seed": SettingSpec("seed", int, _P["seed"], 0, C.SEED_MAX),
    "e1_a": _wahl("a", str, _P["e1_a"], NAMEN),
    "e1_b": _wahl("b", str, _P["e1_b"], NAMEN),
    "e1_zeilen": SettingSpec("z1", int, _P["e1_zeilen"], C.E1_ZEILEN_MIN, C.E1_ZEILEN_MAX),
    "e2_delta": _wahl("d2", int, _P["e2_delta"], C.DELTA_LKW),
    "e2_art": _wahl("a2", str, _P["e2_art"], C.ARTEN),
    "e3_modus": _wahl("m3", str, _P["e3_modus"], C.MODI),
    "e3_delta": _wahl("d3", int, _P["e3_delta"], C.DELTA_LKW),
    "e3_art": _wahl("a3", str, _P["e3_art"], C.ARTEN),
    "e4_lage": _wahl("l4", str, _P["e4_lage"], ("natur", "konstruiert")),
    "e4_zuordnung": _wahl("z4", str, _P["e4_zuordnung"], C.ZUORDNUNGEN),
    "e4_delta": _wahl("d4", int, _P["e4_delta"], C.DELTA_LFC),
    "e4_art": _wahl("a4", str, _P["e4_art"], C.ARTEN),
    "e5_rho": _wahl("r5", float, _P["e5_rho"], C.SYNTH_RHO),
    "e5_k": _wahl("k5", int, _P["e5_k"], C.SYNTH_K),
}
PRESET_KEYS = {state_key: state_key for state_key in SETTING_SPECS}        # Preset-Einträge heißen wie die Zustandsschlüssel
KEPT = {"e4_zuordnung": "_kept_e4_zuordnung"}


def wert(state_key):
    """Aktueller Wert eines Reglers, auch wenn er gerade ausgeblendet ist."""
    spec = SETTING_SPECS[state_key]
    if state_key in KEPT:
        return st.session_state.get(state_key, st.session_state.get(KEPT[state_key], spec.default))
    return st.session_state.get(state_key, spec.default)


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in KEPT and state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def seed_widget(state_key):
    """Unmittelbar vor einem ausblendbaren Regler: fehlt sein Zustand, kommt der gemerkte (oder der Standard-)Wert."""
    if state_key not in st.session_state:
        st.session_state[state_key] = st.session_state.get(KEPT[state_key], SETTING_SPECS[state_key].default)


def merke(state_key, value):
    st.session_state[KEPT[state_key]] = value


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def einrasten(spec: SettingSpec, roh):
    """Rohwert (aus der Adresszeile) umwandeln und auf Grenzen bzw. die nächste Option bringen; None, wenn unbrauchbar."""
    try:
        value = spec.caster(roh)
    except (ValueError, TypeError, OverflowError):
        return None
    if isinstance(value, float) and value != value:
        return None
    if spec.options:
        if isinstance(spec.options[0], str):
            return value if value in spec.options else None
        return min(spec.options, key=lambda o: abs(float(o) - float(value)))
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf Grenzen und Optionen gebracht."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            value = einrasten(spec, qp[spec.url_param])
            if value is not None:
                st.session_state[KEPT.get(state_key, state_key)] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params():
    """Die Adresszeile spiegelt die Konfiguration; Einträge in Standardstellung bleiben weg."""
    try:
        for state_key, spec in SETTING_SPECS.items():
            v = wert(state_key)
            if v == spec.default:
                if spec.url_param in st.query_params:
                    del st.query_params[spec.url_param]
            else:
                st.query_params[spec.url_param] = str(v)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        value = C.PRESETS[name][key]
        if state_key in KEPT:
            st.session_state[KEPT[state_key]] = value
            st.session_state.pop(state_key, None)          # der Regler nimmt den Wert aus KEPT, sobald er gezeichnet wird
        else:
            st.session_state[state_key] = value


def aktives_preset():
    """Name des Presets, dessen Werte genau den aktuellen Einstellungen entsprechen, sonst None (zustandslos)."""
    for name, preset in C.PRESETS.items():
        if all(wert(state_key) == preset.get(state_key, spec.default) for state_key, spec in SETTING_SPECS.items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
                  type="primary" if aktiv == name else "secondary")


def randomize_seed():
    st.session_state["seed"] = random.randint(0, C.SEED_MAX)
