"""AppTest: jedes Preset und die Ränder jedes Reglers; die Verdikt-Zeile passt zu den Zahlen daneben."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import azz_constants as C
import azz_evaluation as ev
import azz_presets as P
import azz_verdikte as VD
from azz_format import anteil

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _app(**start) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    for k, v in start.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _meldungen(at) -> list[tuple[str, str]]:
    return [(art, m.value) for art in ("success", "info", "warning", "error") for m in getattr(at, art)]


def _hat(at, art, teil):
    treffer = [t for a, t in _meldungen(at) if a == art and teil in t]
    assert treffer, (art, teil, _meldungen(at))


def _preset(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at


def test_standard_preset_verdikte():
    at = _preset("Standard (δ = 5, gemeinsam)")
    _hat(at, "success", "**KN** spart")
    _hat(at, "success", "Die Differenz von (3,3,4) und (2,4,4) ist gemeinsam")
    _hat(at, "success", "Die Ströme sind gekoppelt")
    _hat(at, "info", "Hier ist die PCS nicht zugesagt")
    _hat(at, "info", "Bei **Rinott** ändern gemeinsame Zufallszahlen die Läufe kaum")
    _hat(at, "warning", "Rinott setzt unabhängige Varianten voraus")          # Experiment 5 mit ρ = −0,9
    _hat(at, "success", "KN: Bei dieser Korrelation ist keine Verletzung messbar")


def test_unabhaengig_preset():
    at = _preset("Unabhängig")
    _hat(at, "info", "Unabhängige Läufe: die Vergleichsbasis, keine Kopplung.")
    assert at.sidebar.radio(key="prim_schema").value == "unabhaengig"
    assert at.metric[0].delta == "unabhängig"


def test_ein_strom_preset_meldet_keine_synchronisierung():
    at = _preset("Ein Strom für alles")
    _hat(at, "warning", "Gleicher Zufalls-Seed, aber kaum Kopplung")
    assert not [t for _, t in _meldungen(at) if "Die Ströme sind gekoppelt" in t]


def test_ungunstige_lage_preset():
    at = _preset("Ungünstigste Lage")
    z = ev.zelle("groesste", 5, "gemeinsam", "nm_sph", at.radio(key="e4_art").value)
    art, text = VD.verdikt_lage("konstruiert", z["x"] / z["M"], z["M"], ev.pool_kennzahlen()["abstand_zweite"], 5)
    _hat(at, art, text)
    assert at.selectbox(key="e4_zuordnung").value == "groesste"
    assert not [t for _, t in _meldungen(at) if "Hier ist die PCS nicht zugesagt" in t]


def test_kleines_delta_preset():
    at = _preset("Kleines δ")
    assert at.select_slider(key="prim_delta").value == 2 and at.select_slider(key="e2_delta").value == 2
    kn = ev.zelle("natur", 2, "gemeinsam", "kn", "abg")
    ku = ev.zelle("natur", 2, "unabhaengig", "kn", "abg")
    art, text = VD.verdikt_verfahren("kn", ku["laeufe"] / kn["laeufe"], kn["x"] / kn["M"], ku["x"] / ku["M"])
    _hat(at, art, text)


def test_kernfrage_zahlen_passen_zur_verdikt_zeile():
    at = _app()
    live = ev.kern_live(5, 20, C.DEFAULT_SEED)
    metriken = {m.label: m for m in at.metric}
    assert metriken["Faktor (unabhängig / gemeinsam)"].value == VD.faktor_text(live["faktor"])
    assert metriken["KN gemeinsam: Läufe je Auswahl"].delta == f"PCS {anteil(live['gemeinsam']['x'] / 200)}"
    assert [t for _, t in _meldungen(at) if VD.faktor_text(live["faktor"]) in t and "δ = 5, n0 = 20" in t]


@pytest.mark.parametrize("key", [k for k, s in P.SETTING_SPECS.items() if s.options])
def test_raender_aller_auswahlregler(key):
    spec = P.SETTING_SPECS[key]
    for wert in (spec.options[0], spec.options[-1]):
        start = {key: wert}
        if key == "e4_zuordnung":
            start = {"e4_lage": "konstruiert", "_kept_e4_zuordnung": wert}
        at = _app(**start)
        assert not at.error, (wert, [e.value for e in at.error])


@pytest.mark.parametrize("a,b,teil", [("(3,3,4)", "(3,3,4)", "Zweimal dieselbe Verteilung"), ("(3,5,2)", "(4,4,2)", "weniger variabel"),
                                      ("(2,2,6)", "(3,5,2)", "")])
def test_experiment_1_raender(a, b, teil):
    at = _app(e1_a=a, e1_b=b)
    assert not at.error
    if teil:
        assert [t for _, t in _meldungen(at) if teil in t]


def test_eckfaelle_kombiniert():
    unten = {"prim_delta": 2, "prim_n0": 10, "prim_schema": "unabhaengig", "e1_zeilen": 100, "e2_delta": 2, "e2_art": "std", "e3_delta": 2,
             "e4_lage": "konstruiert", "e4_delta": 2, "e4_art": "abg", "e5_k": 10, "e5_rho": -0.9, "seed": 0}
    oben = {"prim_delta": 10, "prim_n0": 160, "e1_zeilen": 500, "e2_delta": 10, "e3_delta": 10, "e5_k": 2, "e5_rho": 0.0, "seed": C.SEED_MAX}
    for start in (unten, oben):
        at = _app(**start)
        assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("rho,k", [(r, k) for r in C.SYNTH_RHO for k in C.SYNTH_K])
def test_experiment_5_jede_zelle_hat_fuenf_verdikte(rho, k):
    at = _app(e5_rho=rho, e5_k=k)
    namen = [C.VERFAHREN_NAMEN[v] for v in C.VERFAHREN]
    texte = [t for _, t in _meldungen(at) if any(w in t for w in ("Verletzung messbar", "nicht messbar", "nachrechnen", "setzt unabhängige Varianten voraus; hier",
                                                                  "Sphärizitätsfassung erlaubt"))]
    assert len(texte) == len(namen), texte
    assert not [t for _, t in _meldungen(at) if "kein festes Urteil" in t or "An der Marke" in t]
    assert not at.error, [e.value for e in at.error]


def test_frisch_knopf_und_pdf():
    at = _app()
    at.button(key="frisch_knopf").click().run()
    assert not at.exception and [c.value for c in at.caption if c.value.startswith("Frisch:")]
    at.button(key="pdf_knopf").click().run()
    assert not at.exception and at.session_state["pdf"][1][:4] == b"%PDF"
