# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
"""Gemeinsame Zufallszahlen beim Auswählen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Wer mehrere Varianten eines Systems simuliert, kann ihnen dieselben Zufallszahlen geben. Die Demo zeigt an einer simulierten Lkw-Abfertigung, welche
Auswahlverfahren diese Kopplung in weniger Läufe umsetzen, welche nicht, woran die Synchronisierung hängt und wann die Zusage „das ist die beste“ bricht.

Lauffähig mit: streamlit run app.py
"""

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import pandas as pd
import streamlit as st

import azz_beispiele as BSP
import azz_constants as C
import azz_evaluation as ev
import azz_verdikte as VD
from azz_format import anteil, ganz, kurz, zahl
from azz_layout import dunkles_design, kopf_css
from azz_pdf_export import erstelle_pdf
from azz_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    merke,
    randomize_seed,
    seed_widget,
    sidebar_presets,
    sync_query_params,
    wert,
)
from azz_visualization import (
    build_e4_pcs,
    build_e5,
    build_heatmap,
    build_kn_verlauf,
    build_korrelationen,
    build_laeufe_je,
    build_modus_faktoren,
    build_paar,
    build_sparen,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Gemeinsame Zufallszahlen beim Auswählen – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False, max_entries=32)
def _lauf(delta, n0, gemeinsam, seed):
    return ev.ein_lauf(delta, n0, gemeinsam, seed)


@st.cache_data(show_spinner=False, max_entries=32)
def _kern(delta, n0, seed):
    return ev.kern_live(delta, n0, seed)


@st.cache_data(show_spinner=False, max_entries=64)
def _paar(a, b, seed, zeilen):
    return ev.paar(a, b, seed, zeilen)


@st.cache_data(show_spinner=False, max_entries=32)
def _modus_live(modus, seed):
    return ev.modus_live(modus, seed)


@st.cache_data(show_spinner=False, max_entries=64)
def _einzel(lage, delta, art, seed):
    return ev.einzel_laeufe(lage, delta, art, seed)


@st.cache_data(show_spinner=False, max_entries=64)
def _live_faktor(lage, delta, art, verfahren, seed):
    return ev.live_faktor(lage, delta, art, verfahren, seed)


@st.cache_data(show_spinner=False, max_entries=32)
def _e5_live(rho, seed):
    return ev.e5_live(rho, seed)


def _tabelle(df):
    st.dataframe(df, hide_index=True, width="stretch")


def _verdikt(paar_):
    art, text = paar_
    getattr(st, art)(text)


def _quote(z):
    return anteil(z["x"] / z["M"])


def _gute(z):
    return anteil(z["y"] / z["M"])


K = ev.pool_kennzahlen()
TAB = ev.tabellen()


def _abstand_satz(delta):
    return (f"An der Anlage liegen die zwei besten Verteilungen nur {zahl(K['abstand_zweite'], 3)} auseinander; bei δ = {delta} ist die PCS deshalb "
            "**nicht zugesagt**. Verglichen wird Aufwand, nicht gleiche Güte.")


def _pool_satz():
    return (f"Vorrat: 20 000 vorgerechnete Schichten, in jeder alle 15 Verteilungen mit denselben Strömen (Regel „je Zweck“). Jede Spalte ist **auf die exakte "
            f"Wahrheit verschoben** (größte Verschiebung {zahl(K['verschiebung_max'])} Kosteneinheiten, bei {K['verschiebung_name']}). Gemeinsam heißt: "
            "Lauf j zieht **eine** Zeile für alle; unabhängig: jede Verteilung zieht ihre eigene.")


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in azz_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🎲 Gemeinsame Zufallszahlen beim Auswählen")
st.markdown(
    """
Wer mehrere Varianten eines Systems simuliert, kann ihnen **dieselben Zufallszahlen** geben (englisch **common random numbers**, CRN). Dann sehen alle dieselben
Zufälle; **korrelieren** ihre Ergebnisse dadurch positiv, schwanken die **Differenzen** weniger. Die Frage dieser Demo: **Welche Auswahlverfahren machen daraus weniger Läufe, und was ist ihre Zusage „das ist die
beste“ dann noch wert?** Unten folgen fünf Experimente, der Abschnitt **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/gemeinsame-zufallszahlen-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Zwei Varianten eines Ablaufs vergleicht man am fairsten unter gleichen Bedingungen. In einer Simulation heißt das: Beide bekommen **dieselben Zufallszahlen**, also etwa dieselben Ankünfte. Bewegen sich ihre Ergebnisse dadurch gemeinsam, schwankt der **Unterschied** zwischen ihnen weniger.

Davon hat nicht jedes Auswahlverfahren etwas. Wer die Schwankung der Unterschiede misst, kann mit weniger Läufen auskommen. Wer nur jede Variante für sich betrachtet, merkt davon beim Aufwand nichts. Wichtig ist außerdem, dass jede Zahl demselben Zweck dient. Und manche Zusagen setzen voraus, dass die Varianten **unabhängig** simuliert werden; dann sind sie mit gemeinsamen Zahlen nicht mehr bewiesen.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/gemeinsame-zufallszahlen-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert die Auswahl mit gemeinsamen Zufallszahlen", expanded=True):
    st.markdown(
        """
Die Anlage ist eine **Lkw-Abfertigung** mit drei Stufen (Einfahrt, Prüfung, Laderampe) und begrenzten Plätzen, 8-Stunden-Schicht ab leerem Gate. Eine **Variante**
ist eine Verteilung von 10 Arbeitskräften auf die Stufen, mindestens 2 je Stufe: 15 Verteilungen. Kosten je Schicht = Lkw-Stunden an der Anlage + 3 × an der
vollen Einfahrt abgewiesene Lkw (kleiner ist besser). Ein **Lauf** ist eine Schicht einer Verteilung. Die erwarteten Kosten jeder Verteilung sind exakt bekannt
(instationäre Markov-Kette); so lässt sich zählen, wie oft eine Auswahl richtig liegt.

**Synchronisierung „je Zweck“** (die Regel dieser Demo): Jede Schicht hat vier Zufallsströme: **Ankunft, Einfahrt, Prüfung, Laderampe**.
1. Die j-te Zahl des Ankunftsstroms gibt die j-te Zeit zwischen zwei Ankünften; auch abgewiesene Lkw verbrauchen eine.
2. **Die k-te begonnene Bedienung einer Stufe bekommt die k-te Zahl des Stroms dieser Stufe.** Die Dauer hängt also nicht am Lkw, sondern an der Nummer des
   Bedienbeginns. Nach jedem Ereignis beginnt je Stufe höchstens eine Bedienung, die Nummern sind damit eindeutig.
3. **Gemeinsam:** Der Strom hängt nur an Zufalls-Seed, Schicht und Zweck. **Unabhängig:** zusätzlich an der Verteilung.

**Warum das funktioniert:** Zwei Verteilungen sehen dieselben Ankünfte und dieselbe Folge von Bedienzeiten je Stufe. Ein Tag mit vielen Ankünften ist für beide teuer;
in der Differenz kürzt er sich zum großen Teil heraus: Var(X − Y) = Var X + Var Y − 2·Cov(X, Y). Kleiner wird die Varianz nur bei positiver Kovarianz.
"""
    )
    st.markdown("**Drei Lkw zum Nachrechnen** (zwei Stufen ohne Platzgrenze, Ankünfte in Minute 0, 1, 2; Zahlenfolge Einfahrt 10, 2, 3 und Rampe 5, 1, 4; "
                "Variante A: eine Kraft an der Einfahrt, B: zwei):")
    zeilen_b = []
    for z in BSP.tabelle():
        zeilen_b.append({"Regel": C.MODUS_NAMEN[z["regel"]].replace(" (Regel dieser Demo)", ""),
                         "A: Austritte in Minute": ", ".join(ganz(v) for v in z["a"]["austritte"]), "A: Lkw-Minuten": ganz(z["a"]["lkw_minuten"]),
                         "B: Austritte in Minute": ", ".join(ganz(v) for v in z["b"]["austritte"]), "B: Lkw-Minuten": ganz(z["b"]["lkw_minuten"]),
                         "Differenz A − B": ganz(z["differenz"])})
    _tabelle(pd.DataFrame(zeilen_b))
    st.markdown(
        """
In B überholt Lkw 2: An der Rampe ist die Reihenfolge 2, 3, 1. „Je Zweck“ gibt dann dem ersten Bedienbeginn an der Rampe die 5, „je Lkw“ gibt Lkw 2 seine 1.

**Zwei Wahrscheinlichkeiten** über viele Wiederholungen der ganzen Auswahl: **PCS** (probability of correct selection, Wahrscheinlichkeit, die beste zu wählen) und
**PGS(δ)** (probability of good selection, Wahrscheinlichkeit, eine Verteilung **weniger als δ** hinter der besten zu wählen). **Indifferenzzone** (englisch
indifference zone): Zugesagt wird die PCS ≥ 95 %, **wenn die beste mindestens δ vorn liegt**. δ ist der Unterschied, ab dem er zählt.
"""
    )
    _tabelle(pd.DataFrame(
        [("KN (Kim und Nelson)", "fortlaufend aussieben; die Streuung jeder Paardifferenz aus der ersten Stufe, ohne Nachschätzen", "ja: PCS in der Indifferenzzone; "
          "keine PGS-Zusage"),
         ("Rinott", "zweistufig: N = max(n0, ⌈(h·S/δ)²⌉) aus der Streuung S **je Verteilung**", "nein: setzt unabhängige Varianten voraus (dann PCS in der "
          "Indifferenzzone und PGS(δ) in allen Lagen)"),
         ("NSGS (Nelson, Swann, Goldsman, Song)", "einmal aussieben nach der ersten Stufe aus den Streuungen je Verteilung, dann eine Rinott-Stufe", "nein: setzt "
          "unabhängige Varianten voraus; eine PGS-Zusage schreibt die Demo NSGS auch sonst nicht zu"),
         ("NM-sph (Nelson/Matejcik, Sphärizität)", "zweistufig, **eine** gemeinsame Varianz aller Paardifferenzen; alle bekommen gleich viele Läufe", "ja, aber nur, "
          "wenn alle Paardifferenzen gleich variabel sind (Sphärizität); PCS in der Indifferenzzone"),
         ("NM-bonf (Bonferroni-Fassung)", "zweistufig, die **größte** Varianz einer Paardifferenz; alle bekommen gleich viele Läufe", "ja: PCS in der "
          "Indifferenzzone; diese Auswahlform ist selbst hergeleitet")],
        columns=["Verfahren", "was es macht", "Zusage mit gemeinsamen Zufallszahlen (je Zeile gemeinsam normal)"]))
    st.caption("Die Zusagen gelten für normalverteilte Läufe, die von Lauf zu Lauf unabhängig sind. Die Kosten dieser Anlage sind nicht normal verteilt "
               f"(rechtsschief, Schiefe der Kosten von (3,3,4): {zahl(K['schiefe_334'], 1)}). Alle Verfahren **maximieren** Erträge (Ertrag = minus Kosten); "
               "angezeigt werden Kosten.")

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Der Lauf oben und die Kernfrage**")
    schema = st.radio("Läufe der Verteilungen", C.SCHEMATA, format_func=lambda x: C.SCHEMA_NAMEN[x], key="prim_schema",
                      help="Gemeinsam: Lauf j ist für alle Verteilungen dieselbe Schicht (Regel „je Zweck“). Unabhängig: jede Verteilung eigene Schichten.")
    prim_delta = st.select_slider("δ in Kosten je Schicht", C.DELTA_LKW, key="prim_delta",
                                  help="Unterschied, ab dem er zählt. Die zwei besten Verteilungen liegen nur "
                                       f"{zahl(K['abstand_zweite'], 3)} auseinander.")
    prim_n0 = st.select_slider("n0: Läufe je Verteilung in der ersten Stufe", C.PRIM_N0, key="prim_n0")
    st.number_input("Zufalls-Seed", *bounds("seed"), key="seed", step=1, help="Gilt für den Lauf oben und für alle live gerechneten Experimente.")
    st.button("🎲 Neuen Zufalls-Seed ziehen", width="stretch", on_click=randomize_seed)

seed = int(wert("seed"))
gemeinsam = schema == "gemeinsam"

# --- Der Lauf oben --------------------------------------------------------------------------------------------------------------------------------
st.markdown("## 🎯 Ein Lauf: KN, Runde für Runde")
with st.spinner("Ein KN-Lauf …"):
    lauf = _lauf(int(prim_delta), int(prim_n0), gemeinsam, seed)
fehler = lauf.pruefe()
if fehler:
    st.error("Das Ergebnis verletzt eine Regel des Verfahrens: " + "; ".join(fehler))
m1, m2, m3 = st.columns(3)
m1.metric("Läufe in diesem Lauf (alle Verteilungen)", ganz(lauf.laeufe), delta=C.SCHEMA_NAMEN[schema], delta_color="off")
m2.metric("gewählte Verteilung", lauf.namen[lauf.wahl], delta=f"{zahl(lauf.abstand(), 3)} Kosten hinter der besten", delta_color="off")
m3.metric("meiste Läufe einer Verteilung", ganz(lauf.runden), delta=f"n0 = {int(prim_n0)}", delta_color="off")
_verdikt(lauf.verdikt())
st.plotly_chart(build_kn_verlauf(lauf), width="stretch", key="prim_verlauf")
st.caption("Je Linie der Rückstand einer noch laufenden Verteilung auf das beste laufende Mittel. KN streicht eine Verteilung, sobald sie hinter **irgendeiner** "
           "laufenden um mehr als die Grenze W dieses Paars liegt; W hängt an der Varianz der **Differenzen** aus der ersten Stufe und schrumpft mit r bis auf null. "
           "Die gestrichelte Linie zeigt W für die zuletzt gestrichene gegen die gewählte.")
runden = ev.streichungen(lauf)
with st.expander(f"Runde für Runde: wer wird wann gestrichen? ({len(runden)} Streichungen)"):
    _tabelle(pd.DataFrame([{"r (Läufe je noch dabei)": ganz(z["r"]), "gestrichen": z["gestrichen"], "gegen": z["gegen"], "Rückstand": zahl(z["rueckstand"]),
                            "Grenze W": zahl(z["grenze"]), "Varianz der Differenz (erste Stufe)": zahl(z["varianz"], 1), "danach noch dabei": z["dabei"],
                            "Läufe aller bis hier": ganz(z["laeufe_bisher"])} for z in runden]))
    st.caption("W(r) = max{0, δ/(2r)·(h²·S²/δ² − r)} mit der Varianz S² der Paardifferenzen aus der ersten Stufe. An dieser Anlage sind alle "
               f"{K['paare']} Paare im Vorrat positiv korreliert; gemeinsame Zufallszahlen machen die Varianz der Differenzen deshalb kleiner. Ein kleineres S² "
               "gibt keine größere Grenze W: Bei gleichem Rückstand wird dann nicht später gestrichen. Wie klein S² in einem einzelnen Lauf ausfällt, "
               "schwankt.")
st.plotly_chart(build_laeufe_je(lauf), width="stretch", key="prim_laeufe")
st.caption("Läufe je Verteilung in diesem Lauf (rot: die gewählte). " + _pool_satz())

frisch_key = (int(prim_delta), int(prim_n0), gemeinsam, seed)
if st.button("🧪 Dieselbe Einstellung frisch simulieren (einige Sekunden)", key="frisch_knopf"):
    with st.spinner("Frische Schichten werden in Blöcken zu 100 simuliert (bei δ = 2 unabhängig je nach Zufalls-Seed auch länger als 10 Sekunden) …"):
        st.session_state["frisch"] = (frisch_key, ev.ein_lauf(int(prim_delta), int(prim_n0), gemeinsam, seed, frisch=True))
if st.session_state.get("frisch") and st.session_state["frisch"][0] == frisch_key:
    fl = st.session_state["frisch"][1]
    if fl.pruefe():
        st.error("Das frische Ergebnis verletzt eine Regel des Verfahrens.")
    _verdikt(fl.verdikt())
    st.caption(f"Frisch: {ganz(fl.schichten)} neu simulierte Schichten (je Block 100 Schichten einer Verteilung), unverschoben; gebraucht hat KN davon "
               f"{ganz(fl.laeufe)} Läufe. Ein einzelner Lauf ist keine Messung; die frische Gegenprobe über viele Wiederholungen steht in der Tabelle bei der Kernfrage.")

if st.button("📄 PDF erstellen", key="pdf_knopf"):
    einstellungen = [("Anlage", "Lkw-Abfertigung, 15 Verteilungen"), ("Läufe", C.SCHEMA_NAMEN[schema]), ("delta", kurz(lauf.delta)), ("n0", str(lauf.n0)),
                     ("Zufalls-Seed", str(seed))]
    hinweis = ("Gezogen aus dem Vorrat mit auf die exakte Wahrheit verschobenen Spaltenmitteln. KN sagt die PCS nur zu, wenn die beste mindestens delta vorn "
               "liegt; eine PGS-Zusage gibt es nicht. Ein einzelner Lauf belegt keine Wahrscheinlichkeit.")
    st.session_state["pdf"] = (frisch_key, erstelle_pdf("Gemeinsame Zufallszahlen beim Auswählen: ein KN-Lauf", einstellungen, lauf, hinweis))
if st.session_state.get("pdf") and st.session_state["pdf"][0] == frisch_key:
    st.download_button("📥 PDF herunterladen", st.session_state["pdf"][1], file_name="gemeinsame-zufallszahlen.pdf", mime="application/pdf", key="pdf_download")

# --- Kernfrage -------------------------------------------------------------------------------------------------------------------------------------
st.markdown("## ❓ Kernfrage: Was spart die Kopplung hier?")
with st.spinner(f"{C.LIVE_M} Wiederholungen KN je Schema (etwa 1 Sekunde) …"):
    kern = _kern(int(prim_delta), int(prim_n0), seed)
kg, ku = kern["gemeinsam"], kern["unabhaengig"]
k1, k2, k3 = st.columns(3)
k1.metric("KN gemeinsam: Läufe je Auswahl", ganz(kg["laeufe"]), delta=f"PCS {_quote(kg)}", delta_color="off")
k2.metric("KN unabhängig: Läufe je Auswahl", ganz(ku["laeufe"]), delta=f"PCS {_quote(ku)}", delta_color="off")
k3.metric("Faktor (unabhängig / gemeinsam)", VD.faktor_text(kern["faktor"]), delta=f"PGS {_gute(kg)} / {_gute(ku)}", delta_color="off")
_verdikt(VD.verdikt_kern(kern["faktor"], kg["laeufe"], ku["laeufe"], kg["x"] / kg["M"], ku["x"] / ku["M"], int(prim_delta), int(prim_n0), C.LIVE_M))
ref = []
for art in C.ARTEN:
    g, u = ev.zelle("natur", int(prim_delta), "gemeinsam", "kn", art), ev.zelle("natur", int(prim_delta), "unabhaengig", "kn", art)
    ref.append({"Einstellung": C.ART_NAMEN[art], "n0 gemeinsam / unabhängig": f"{g['n0']} / {u['n0']}", "Läufe gemeinsam": ganz(g["laeufe"]),
                "Läufe unabhängig": ganz(u["laeufe"]), "Faktor": VD.faktor_text(u["laeufe"] / g["laeufe"]), "PCS gemeinsam": _quote(g),
                "PCS unabhängig": _quote(u), "Wiederholungen": ganz(g["M"])})
st.markdown(f"**Vorgerechnet** (δ = {int(prim_delta)}, je 2 000 Wiederholungen, eigener Zufalls-Seed):")
_tabelle(pd.DataFrame(ref))
st.caption(f"Live: {C.LIVE_M} Wiederholungen je Schema mit dem Zufalls-Seed der Seitenleiste. " + _abstand_satz(int(prim_delta)))
with st.expander("Gegenprobe mit frisch simulierten Schichten (vorgerechnet)"):
    zeilen_f = []
    for s_, v_, d_, _ in C.FRISCH_ZELLEN:
        vg = ev.frisch_vergleich(s_, v_, d_)
        f_, p_ = vg["frisch"], vg["vorrat"]
        zeilen_f.append({"Verfahren": C.VERFAHREN_NAMEN[v_], "Läufe": C.SCHEMA_NAMEN[s_], "δ": d_, "n0": f_["n0"], "frisch: Läufe": ganz(f_["laeufe"]),
                         "Vorrat: Läufe": ganz(p_["laeufe"]), "frisch: PCS": f"{_quote(f_)} ({ganz(f_['M'])} Wdh.)", "Vorrat: PCS": _quote(p_),
                         "PCS-Abstand in Standardfehlern": zahl(vg["z_pcs"], 1), "frisch: PGS": _gute(f_)})
    _tabelle(pd.DataFrame(zeilen_f))
    st.markdown("Hier wird jede Schicht neu simuliert, höchstens einmal benutzt und **nicht** auf die Wahrheit verschoben. Die zwei besten Verteilungen liegen "
                "fast gleichauf, deshalb ist die PCS dort empfindlich.")

st.markdown("---")

# --- Experiment 1 --------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 1: Gleiche Schichten, ruhigere Differenz")
namen = ev.vorrat().namen
f1, f2, f3 = st.columns(3)
e1_a = f1.selectbox("Verteilung A", namen, key="e1_a")
e1_b = f2.selectbox("Verteilung B", namen, key="e1_b")
e1_zeilen = f3.slider("Frisch simulierte Schichten", *bounds("e1_zeilen"), step=100, key="e1_zeilen")
with st.spinner("Schichten werden simuliert …"):
    d1 = _paar(e1_a, e1_b, seed, int(e1_zeilen))
e11, e12, e13, e14 = st.columns(4)
e11.metric("Korrelation der Kosten", zahl(d1["rho"], 3))
e12.metric("Streuung der Differenz, gemeinsam", zahl(d1["var_diff"] ** 0.5, 1))
e13.metric("Streuung der Differenz, unabhängig", "–" if d1["gleich"] else zahl((d1["var_x"] + d1["var_y"]) ** 0.5, 1))
e14.metric("Varianzfaktor", "–" if d1["faktor"] is None else VD.faktor_text(d1["faktor"]))
_verdikt(VD.verdikt_e1(d1["faktor"], e1_a, e1_b))
st.plotly_chart(build_paar(d1, e1_a, e1_b), width="stretch", key="e1_streu")
w_a, w_b = (float(ev.vorrat().wahrheit[namen.index(n)]) for n in (e1_a, e1_b))
st.caption(f"Live: {ganz(e1_zeilen)} frisch simulierte Schichten (gemeinsam, unverschoben). Die unabhängige Streuung ist aus den zwei Einzelvarianzen gerechnet "
           f"(Var A + Var B). Exakte erwartete Kosten: {e1_a} {zahl(w_a, 3)}, {e1_b} {zahl(w_b, 3)}. Im Vorrat korrelieren (3,3,4) und (2,4,4) mit "
           f"{zahl(K['rho_beste'], 3)}; die Varianz ihrer Differenz ist gemeinsam {zahl(K['faktor_beste'], 1)}-mal kleiner. Den Mechanismus an anderen "
           "Beispielen zeigen https://github.com/sebastian-hanisch/gekoppelte-ziehungen-demo und https://github.com/sebastian-hanisch/output-analysis-demo.")

st.markdown("---")

# --- Experiment 2 ----------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 2: Wer nutzt die Korrelation?")
st.markdown("Jedes Verfahren läuft an der Anlage **gegen sich selbst**: einmal mit gemeinsamen, einmal mit unabhängigen Läufen, gleiches δ. **Faktor** = Läufe "
            "unabhängig ÷ gemeinsam, je Auswahl über alle Verteilungen summiert, erste Stufe mitgezählt. Er vergleicht den **Aufwand**, nicht gleiche Güte; die PCS "
            "steht daneben. **Abgestimmt** heißt: n0 je Verfahren **und je Schema** auf einem getrennten Zufalls-Seed nach den wenigsten Läufen gewählt.")
c1, c2 = st.columns(2)
e2_delta = c1.select_slider("δ", C.DELTA_LKW, key="e2_delta")
e2_art = c2.radio("Verdikte und Balken für", C.ARTEN, format_func=lambda x: C.ART_NAMEN[x], key="e2_art", horizontal=True)
zellen2 = {v: {s: ev.zelle("natur", int(e2_delta), s, v, e2_art) for s in C.SCHEMATA} for v in C.VERFAHREN}
st.plotly_chart(build_sparen(zellen2), width="stretch", key="e2_balken")
zeilen2 = []
for art in C.ARTEN:
    for v in C.VERFAHREN:
        g, u = ev.zelle("natur", int(e2_delta), "gemeinsam", v, art), ev.zelle("natur", int(e2_delta), "unabhaengig", v, art)
        zeilen2.append({"Einstellung": C.ART_NAMEN[art], "Verfahren": C.VERFAHREN_NAMEN[v], "n0 gem. / unabh.": f"{g['n0']} / {u['n0']}",
                        "Läufe unabhängig": ganz(u["laeufe"]), "Läufe gemeinsam": ganz(g["laeufe"]), "Faktor": VD.faktor_text(u["laeufe"] / g["laeufe"]),
                        "PCS unabh. / gem.": f"{_quote(u)} / {_quote(g)}", "PGS unabh. / gem.": f"{_gute(u)} / {_gute(g)}",
                        "Voraussetzung": C.AUSSERHALB[v] or "erlaubt gemeinsame Zahlen (setzt Normalverteilung voraus; die Kosten sind schief)"})
_tabelle(pd.DataFrame(zeilen2))
for v in C.VERFAHREN:
    g, u = zellen2[v]["gemeinsam"], zellen2[v]["unabhaengig"]
    _verdikt(VD.verdikt_verfahren(v, u["laeufe"] / g["laeufe"], g["x"] / g["M"], u["x"] / u["M"]))
kn_g = zellen2["kn"]["gemeinsam"]
for v in ("nm_sph", "nm_bonf"):
    g = zellen2[v]["gemeinsam"]
    _verdikt(VD.verdikt_nm_gegen_kn(v, g["laeufe"], g["x"] / g["M"], kn_g["laeufe"], kn_g["x"] / kn_g["M"]))
kn_u = zellen2["kn"]["unabhaengig"]
nm_s = zellen2["nm_sph"]["gemeinsam"]
st.caption(f"Zum Vergleich: NM-sph **mit** gemeinsamen Zufallszahlen braucht {ganz(nm_s['laeufe'])} Läufe, KN **ohne** {ganz(kn_u['laeufe'])}. "
           "Vorgerechnet, Wiederholungen je Zelle: "
           + ", ".join(f"{C.VERFAHREN_NAMEN[v]} {ganz(zellen2[v]['gemeinsam']['M'])}" for v in C.VERFAHREN) + ". " + _abstand_satz(int(e2_delta)))
with st.spinner("Eine Auswahl je Verfahren und je 200 Wiederholungen für KN und NSGS (bis zu etwa 2 Sekunden) …"):
    einzel = _einzel("natur", int(e2_delta), e2_art, seed)
    live2 = {v: _live_faktor("natur", int(e2_delta), e2_art, v, seed) for v in ("kn", "nsgs")}
st.markdown("**Live:** eine einzelne Auswahl je Verfahren (eine Auswahl belegt keine Quote):")
_tabelle(pd.DataFrame([{
    "Verfahren": C.VERFAHREN_NAMEN[z["verfahren"]],
    **{f"{C.SCHEMA_NAMEN[s]}: Läufe, Wahl": f"{ganz(z[s]['laeufe'])}, {z[s]['wahl']}" + (" (beste)" if z[s]["richtig"] else "") for s in C.SCHEMATA},
} for z in einzel]))
st.markdown(f"**Live:** {C.LIVE_M} Wiederholungen für KN und NSGS mit dem Zufalls-Seed der Seitenleiste:")
_tabelle(pd.DataFrame([{"Verfahren": C.VERFAHREN_NAMEN[v], "Läufe unabhängig": ganz(d["unabhaengig"]["laeufe"]), "Läufe gemeinsam": ganz(d["gemeinsam"]["laeufe"]),
                        "Faktor": VD.faktor_text(d["faktor"]), "PCS unabh. / gem.": f"{_quote(d['unabhaengig'])} / {_quote(d['gemeinsam'])}"}
                       for v, d in live2.items()]))

st.markdown("---")

# --- Experiment 3 ------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 3: Die Falle ist derselbe Zufalls-Seed")
st.markdown("**Die Falle:** „Wir geben allen Varianten denselben Zufalls-Seed, dann sind sie gekoppelt.“ Das hängt davon ab, **wofür** jede Zahl verbraucht wird. "
            "Fünf Stromregeln im Vergleich:")
_tabelle(pd.DataFrame([{"Stromregel": C.MODUS_NAMEN[m], "was sie tut": C.MODUS_KURZ[m].replace("**", "")} for m in C.MODI]))
d3_1, d3_2, d3_3 = st.columns(3)
e3_modus = d3_1.selectbox("Stromregel", C.MODI, format_func=lambda x: C.MODUS_NAMEN[x], key="e3_modus")
st.caption(C.MODUS_KURZ[e3_modus])
e3_delta = d3_2.select_slider("δ", C.DELTA_LKW, key="e3_delta")
e3_art = d3_3.radio("n0", C.ARTEN, format_func=lambda x: C.ART_NAMEN[x], key="e3_art", horizontal=True)
with st.spinner("500 Schichten aller 15 Verteilungen werden simuliert (bis zu etwa 2 Sekunden) …"):
    ml = _modus_live(e3_modus, seed)
kn_f = ev.modus_faktor(e3_modus, int(e3_delta), "kn", e3_art)
_verdikt(VD.verdikt_modus(e3_modus, ml["median"], ml["max"], kn_f))
_verdikt(VD.verdikt_modus_rinott(e3_modus, ev.modus_faktor(e3_modus, int(e3_delta), "rinott", e3_art)))
st.plotly_chart(build_korrelationen(ml["korr"], e3_modus), width="stretch", key="e3_korr")
st.caption(f"Live: die {len(ml['korr'])} Paarkorrelationen aus {ml['zeilen']} frisch simulierten Schichten je Verteilung (unverschoben), Median "
           f"{zahl(ml['median'], 3)}, von {zahl(ml['min'], 3)} bis {zahl(ml['max'], 3)}.")
st.plotly_chart(build_modus_faktoren({m: ev.modus_faktor(m, int(e3_delta), "kn", e3_art) for m in C.MODI}, e3_modus), width="stretch", key="e3_faktoren")
zeilen3 = []
for m in C.MODI:
    kor = ev.modus_korrelation(m)
    gl = ev.gleich_faktoren(m)
    zeilen3.append({"Stromregel": C.MODUS_NAMEN[m], "Korrelation Median": zahl(kor["median"], 3), "kleinste / größte": f"{zahl(kor['min'], 3)} / {zahl(kor['max'], 3)}",
                    **{f"Faktor {C.VERFAHREN_NAMEN[v]}": VD.faktor_text(ev.modus_faktor(m, int(e3_delta), v, e3_art)) for v in C.VERFAHREN},
                    "gleich verteilt: PGS(2) ≥ 95 %": "–" if gl["n_pgs"] is None else VD.faktor_text(gl["n_pgs"]),
                    "gleich verteilt: Mehrkosten ≤ 0,1": "–" if gl["n_eoc"] is None else VD.faktor_text(gl["n_eoc"])})
_tabelle(pd.DataFrame(zeilen3))
rinott_werte = [ev.modus_faktor(m, d, "rinott", a) for m in C.MODI for d in C.DELTA_LKW for a in C.ARTEN]
st.caption(f"Vorgerechnet (je Stromregel 20 000 Schichten, auf die Wahrheit verschoben; Nenner ist für alle Zeilen dieselbe unabhängige Ziehung aus dem Vorrat "
           f"dieser Demo). **Rinotts Läufe ändern sich kaum:** über alle fünf Stromregeln, δ = 10, 5, 2 und beide n0-Arten lag sein Faktor zwischen "
           f"{zahl(min(rinott_werte), 2)} und {zahl(max(rinott_werte), 2)}. Die zwei rechten Spalten vergleichen ein **gleich verteiltes** Budget ohne Verfahren: "
           "nötige Schichten je Verteilung unabhängig ÷ gemeinsam für PGS(2) ≥ 95 % bzw. erwartete Mehrkosten (Opportunitätskosten) ≤ 0,1. In diesen zwei "
           f"Spalten ergibt die Zeile „Unabhängige Läufe“ (zwei unabhängige Ziehungen gegeneinander) schon {VD.faktor_text(ev.gleich_faktoren('unabhaengig')['n_pgs'])} "
           f"und {VD.faktor_text(ev.gleich_faktoren('unabhaengig')['n_eoc'])}: Unterschiede dieser Größe sind dort nicht als Wirkung der Kopplung zu lesen.")

st.markdown("---")

# --- Experiment 4 ------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 4: Und in der ungünstigsten Lage?")
st.markdown("**Konstruiert:** Die Abweichungen der Schichtkosten jeder Verteilung von ihrer Wahrheit (also Streuungen und Korrelationen) bleiben; nur die Mittel "
            "werden gesetzt: eine Verteilung kostet 100, alle anderen 100 + δ. Dort liegt die beste genau δ vorn, und die PCS-Zusage ist prüfbar. Welche "
            "Verteilung die beste ist, macht für die Sphärizitätsfassung einen Unterschied.")
g1, g2, g3, g4 = st.columns(4)
e4_lage = g1.radio("Lage", ("natur", "konstruiert"), format_func=lambda x: C.LAGE_NAMEN[x], key="e4_lage")
if e4_lage == "konstruiert":
    with g2:
        seed_widget("e4_zuordnung")
        merke("e4_zuordnung", st.selectbox("Welche ist die beste?", C.ZUORDNUNGEN, format_func=lambda x: C.ZUORDNUNG_NAMEN[x], key="e4_zuordnung"))
e4_zuordnung = wert("e4_zuordnung")
e4_delta = g3.radio("δ", C.DELTA_LFC, key="e4_delta", horizontal=True)
e4_art = g4.radio("n0", C.ARTEN, format_func=lambda x: C.ART_NAMEN[x], key="e4_art")
schluessel = ev.lage_schluessel(e4_lage, e4_zuordnung)
beste = ev.bester_name(schluessel, int(e4_delta))
hm = ev.heatmap_daten()
h1, h2, h3 = st.columns(3)
h1.metric("Greenhouse-Geisser-ε", zahl(hm["eps"], 3), delta=f"1 bei Sphärizität, mindestens {zahl(1 / 14, 3)}", delta_color="off")
h2.metric("Varianz der Paardifferenzen", f"{zahl(K['diff_min'], 1)} bis {ganz(K['diff_max'])}", delta=f"Verhältnis {ganz(K['diff_verhaeltnis'])}", delta_color="off")
mittel_beste = float(hm["mittel"][hm["namen"].index(beste)])
h3.metric("beste in dieser Lage", beste, delta=f"mittlere Differenzvarianz {ganz(mittel_beste)} (alle: {ganz(float(hm['mittel'].mean()))})", delta_color="off")
st.plotly_chart(build_heatmap(hm, hm["namen"].index(beste)), width="stretch", key="e4_heatmap")
st.caption("Varianz jeder Paardifferenz im Vorrat (rot gerahmt: die beste dieser Lage). Bei Sphärizität wäre das ganze Feld außerhalb der Diagonale "
           "gleich hell (die Diagonale ist 0).")
z4 = ev.e4_zellen(schluessel, int(e4_delta), e4_art)
st.plotly_chart(build_e4_pcs(z4), width="stretch", key="e4_pcs")
_tabelle(pd.DataFrame([{
    "Verfahren": C.VERFAHREN_NAMEN[v], "Voraussetzung": C.AUSSERHALB[v].replace("an dieser Anlage", "in dieser Lage") or "erlaubt gemeinsame Zahlen (setzt Normalverteilung voraus)",
    "n0 gem. / unabh.": f"{z4[v]['gemeinsam']['n0']} / {z4[v]['unabhaengig']['n0']}",
    "Läufe unabhängig": ganz(z4[v]["unabhaengig"]["laeufe"]), "Läufe gemeinsam": ganz(z4[v]["gemeinsam"]["laeufe"]), "Faktor": VD.faktor_text(z4[v]["faktor"]),
    "PCS gemeinsam": f"{_quote(z4[v]['gemeinsam'])} ({ganz(z4[v]['gemeinsam']['M'])} Wdh.)", "PCS unabhängig": f"{_quote(z4[v]['unabhaengig'])} ({ganz(z4[v]['unabhaengig']['M'])} Wdh.)",
    "PGS gemeinsam": _gute(z4[v]["gemeinsam"]),
} for v in C.VERFAHREN]))
nm_g4 = z4["nm_sph"]["gemeinsam"]
_verdikt(VD.verdikt_lage(e4_lage, nm_g4["x"] / nm_g4["M"], nm_g4["M"], K["abstand_zweite"], int(e4_delta)))
if e4_lage == "konstruiert":
    _verdikt(VD.verdikt_lage_andere({v: (z4[v]["gemeinsam"]["x"] / z4[v]["gemeinsam"]["M"], z4[v]["gemeinsam"]["M"]) for v in C.VERFAHREN if v != "nm_sph"}))
    st.caption("Faktoren in dieser Lage: " + "; ".join(f"{C.VERFAHREN_NAMEN[v]} {VD.faktor_text(z4[v]['faktor'])}" for v in C.VERFAHREN) + ".")
with st.spinner("Eine Auswahl je Verfahren …"):
    einzel4 = _einzel(schluessel, int(e4_delta), e4_art, seed)
st.markdown("**Live:** eine einzelne Auswahl je Verfahren in dieser Lage:")
_tabelle(pd.DataFrame([{
    "Verfahren": C.VERFAHREN_NAMEN[z["verfahren"]],
    **{f"{C.SCHEMA_NAMEN[s]}: Läufe, Wahl": f"{ganz(z[s]['laeufe'])}, {z[s]['wahl']}" + (" (beste)" if z[s]["richtig"] else "") for s in C.SCHEMATA},
} for z in einzel4]))
st.caption("Vorgerechnete Quoten (eigener Zufalls-Seed). Zur Literatur: Nach der Übersicht von Kim und Nelson (Winter Simulation Conference 2007) haben Nelson und "
           "Matejcik (1995) gezeigt, dass Verfahren mit der Sphärizitätsannahme bis k ≤ 20 robust gegen Abweichungen davon sind, unter anderem weil die Annahme so wirkt, als "
           "wären alle Paarkorrelationen gleich ihrem Mittel. Die Originalarbeit ist hier nicht gelesen.")

st.markdown("---")

# --- Experiment 5 ------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 5: Wo die Zusage bricht (konstruiert)")
st.markdown("An der Anlage korrelieren alle Verteilungen positiv. Was, wenn eine Kopplung die beste **gegen** die anderen laufen lässt? **Synthetisch:** normale Läufe "
            f"mit Streuung 1, die beste δ = {kurz(C.SYNTH_DELTA)} vorn, n0 = {C.SYNTH_N0}; ein gemeinsamer Faktor gibt der besten mit jeder anderen die Korrelation ρ, "
            "die anderen untereinander −ρ. Bei k = 2 gibt es nur ein Paar.")
i1, i2 = st.columns(2)
e5_rho = i1.select_slider("ρ: Korrelation der besten mit jeder anderen", C.SYNTH_RHO[::-1], key="e5_rho", format_func=lambda x: zahl(x, 2))
e5_k = i2.radio("Varianten k", C.SYNTH_K, key="e5_k", horizontal=True)
zeilen5 = {}
if e5_k == 2:
    with st.spinner("20 000 Wiederholungen für Rinott und NSGS (etwa 1 Sekunde) …"):
        live5 = _e5_live(float(e5_rho), seed)
else:
    live5 = {}
for v in C.VERFAHREN:
    z = live5.get(v) or ev.synth(int(e5_k), float(e5_rho), v)
    zeilen5[v] = dict(z, art="live" if v in live5 else "vorgerechnet")
_tabelle(pd.DataFrame([{"Verfahren": C.VERFAHREN_NAMEN[v], "PCS": anteil(z["x"] / z["M"], 2), "Standardfehler": anteil((z["x"] / z["M"] * (1 - z["x"] / z["M"]) / z["M"]) ** 0.5, 2),
                        "mittlere Läufe": ganz(z["laeufe"]), "Wiederholungen": ganz(z["M"]), "Herkunft": z["art"]} for v, z in zeilen5.items()]))
for v in C.VERFAHREN:
    z5_, fest5 = zeilen5[v], ev.synth(int(e5_k), float(e5_rho), v)
    _verdikt(VD.verdikt_e5(v, int(e5_k), float(e5_rho), z5_["x"] / z5_["M"], z5_["M"],
                           (fest5["x"] / fest5["M"], fest5["M"]) if z5_["art"] == "live" else None))
st.caption("Eine Regel für alle fünf Urteile: Verfehlt heißt mehr als 3 Standardfehler eines Anteils von 95 % unter 95 % (wie in Experiment 4). Der "
           "Standardfehler hängt an den Wiederholungen; live gerechnete Werte nahe an dieser Marke können je nach Zufalls-Seed anders eingeordnet werden.")
st.info(f"An der Anlage kam keine negative Korrelation vor: von {K['paare']} Paaren im Vorrat {K['negativ']} negativ (kleinste {zahl(K['min'], 3)}).")
st.plotly_chart(build_e5({v: [(r, ev.synth(int(e5_k), r, v)["x"] / ev.synth(int(e5_k), r, v)["M"]) for r in C.SYNTH_RHO] for v in C.VERFAHREN}, float(e5_rho)),
                width="stretch", key="e5_kurve")
st.caption("Kurven vorgerechnet (zweistufige Verfahren 200 000, KN 40 000 Wiederholungen). Die zweite Stufe der zweistufigen Verfahren wird dabei nicht Lauf für "
           "Lauf, sondern als gemeinsam normale Summe gezogen; das ist keine Näherung, sondern die Verteilung dieser Summen.")

st.markdown("---")

# --- Grenzen ---------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Normalverteilte Läufe** | Alle Zusagen setzen sie voraus. Die Kosten der Anlage sind rechtsschief; die Quoten hier sind gemessen, nicht zugesagt. | [schiefe-laeufe-demo](https://github.com/sebastian-hanisch/schiefe-laeufe-demo) |
| **Eine Anlage, 15 Verteilungen** | Die Faktoren gelten für diese Anlage und ihre Streuungen. Andere Anlagen, andere Faktoren; die Kopplung kann auch wenig bringen. | - |
| **Synchronisierung je Zweck** | Ein Strom für alles koppelt fast nichts (Experiment 3). „Je Lkw“ gibt andere Zahlen. | - |
| **Positive Korrelation** | Rinott und NSGS setzen Unabhängigkeit voraus. Bei konstruierter negativer Korrelation verfehlen sie 95 % in manchen Lagen deutlich (Experiment 5: k = 2, ρ = −0,5 und −0,9). | - |
| **Das Modell stimmt** | Gemeinsame Zufallszahlen können das Rauschen eines Vergleichs innerhalb desselben Simulationsmodells verringern (bei positiver Kovarianz); einen Fehler im Eingabemodell beheben sie nicht. | [eingabemodell-auswahl-demo](https://github.com/sebastian-hanisch/eingabemodell-auswahl-demo) |
"""
)
st.markdown("**Nicht gesagt wird:** dass gemeinsame Zufallszahlen in jedem Fall helfen. In einer Aufgabe von "
            "https://github.com/sebastian-hanisch/stichprobenbaum-demo wählen gemeinsame Szenarien häufiger falsch als eigene; das betrifft die Güte der Wahl, "
            "nicht die Zahl der Läufe eines Auswahlverfahrens.")

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/gemeinsame-zufallszahlen-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $k$ Varianten, die in jedem Lauf gemeinsam oder unabhängig simuliert werden, ein Abstand $\delta$ und eine erste Stufe mit $n_0$ Läufen. Gesucht ist die Variante mit dem größten mittleren Ertrag (Kosten zählen als negativer Ertrag). Die Zusagen setzen normalverteilte, von Lauf zu Lauf unabhängige Zeilen voraus; mit gemeinsamen Zufallszahlen müssen die Einträge einer Zeile gemeinsam normal sein. Rinott und NSGS verlangen zusätzlich voneinander unabhängige Varianten.

| Symbol | Bedeutung |
|---|---|
| $k$, $X_{ij}$, $\mu_i$ | Zahl der Varianten; Ertrag der Variante $i$ im Lauf $j$; sein Erwartungswert |
| $\delta$, $\alpha$ | Abstand, ab dem ein Unterschied zählt; zugelassene Fehlerwahrscheinlichkeit, hier $0{,}05$ |
| $n_0$, $r$, $\bar X_i(r)$ | Läufe der ersten Stufe; bisherige Zahl der Läufe; Mittel nach $r$ Läufen |
| $S_{il}^2$, $S_i^2$ | Stichprobenvarianz der Differenzen zweier Varianten bzw. einer Variante für sich (erste Stufe) |
| $\eta$, $h$ | Konstanten; das $h$ von KN und das von Rinott und NSGS sind verschiedene Zahlen |
| $W_{il}(r)$, $W_{il}$ | Streichgrenze: mit $(r)$ bei KN, ohne bei NSGS |
| $t$ | Quantil einer t-Verteilung, bei NSGS und NM-bonf zu verschiedenen Niveaus |
| $N$, $N_i$ | Läufe je Variante insgesamt: bei NM-sph und NM-bonf für alle gleich, bei Rinott je Variante |
| $e_{ij}$, $S^2$, $g$ | NM-sph: Residuen der ersten Stufe, gemeinsame Varianz aller Paardifferenzen und Konstante |
| $\varepsilon$, $\Sigma$ | Greenhouse-Geisser-Maß für die Sphärizität; Kovarianzmatrix der Zeile |
| $F$, $\rho$, $a$, $s_i$, $e_i$ | Experiment 5: gemeinsamer Faktor, eingestellte Korrelation, Ladung mit $a^2 = -\rho$, Vorzeichen ($-1$ bei der besten, sonst $+1$), eigenes Rauschen |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/gemeinsame-zufallszahlen-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Aufgabe.** $k$ Varianten, $X_{ij}$ der Ertrag (minus Kosten) von Variante $i$ im Lauf $j$. Die Zeilen $(X_{1j},\dots,X_{kj})$ sind für verschiedene $j$ unabhängig;
mit gemeinsamen Zufallszahlen dürfen die Einträge **einer** Zeile voneinander abhängen. Ob sie dann korrelieren und mit welchem Vorzeichen, folgt aus den gleichen Zahlen allein nicht.
Gesucht ist die Variante mit dem größten $\mu_i = E[X_{ij}]$. $\alpha = 0{,}05$.

**Grundgleichung.**

$$\operatorname{Var}(X_i - X_l) = \operatorname{Var}X_i + \operatorname{Var}X_l - 2\,\operatorname{Cov}(X_i, X_l)$$

**KN.** Erste Stufe $n_0$ Läufe, $S_{il}^2$ die Stichprobenvarianz der Differenzen $X_{ij} - X_{lj}$ (wird nicht nachgeschätzt),

$$\eta = \tfrac12\left[\left(\tfrac{2\alpha}{k-1}\right)^{-2/(n_0-1)} - 1\right], \qquad h^2 = 2\eta\,(n_0-1)$$

Nach $r$ Läufen scheidet $i$ aus, wenn für ein noch laufendes $l$ gilt $\bar X_i(r) < \bar X_l(r) - W_{il}(r)$ mit

$$W_{il}(r) = \max\left\{0,\ \frac{\delta}{2r}\left(\frac{h^2 S_{il}^2}{\delta^2} - r\right)\right\}$$

KN endet, sobald nur noch eine läuft. Sind alle Grenzen zwischen den laufenden null und trotzdem mehrere übrig, liegen sie exakt gleichauf; dann endet KN ebenfalls, und unter ihnen entscheidet der Zufall (so hier festgelegt; bei stetig verteilten Läufen praktisch nur, wenn ihre Läufe identisch sind).

**Rinott.** $S_i^2$ die Stichprobenvarianz je Variante; $h$ löst Rinotts Doppelintegral (selbst gerechnet, ohne Tabelle):

$$N_i = \max\left(n_0,\ \left\lceil (h S_i/\delta)^2 \right\rceil\right)$$

**NSGS.** Mit $\alpha_0 = \alpha_1 = \alpha/2$ bleibt $i$ nach der ersten Stufe, wenn für alle $l$ gilt $\bar X_i \ge \bar X_l - \max(0, W_{il} - \delta)$ mit

$$W_{il} = t\,\sqrt{(S_i^2 + S_l^2)/n_0}$$

dabei ist $t$ das $(1-\alpha_0)^{1/(k-1)}$-Quantil der t-Verteilung mit $n_0 - 1$ Freiheitsgraden. Die Verbliebenen bekommen den Rinott-Umfang mit $h$ zu $1-\alpha_1$.

**NM-sph.** Aus den Residuen $e_{ij} = X_{ij} - \bar X_{i\cdot} - \bar X_{\cdot j} + \bar X_{\cdot\cdot}$ der ersten Stufe

$$S^2 = \frac{2\sum_{i,j} e_{ij}^2}{(k-1)(n_0-1)}, \qquad N = \max\left(n_0,\ \left\lceil (g S/\delta)^2 \right\rceil\right)$$

$g$ ist das $(1-\alpha)$-Quantil von $\max_{i<k} T_i$, wobei $T$ mehrdimensional t-verteilt mit $(k-1)(n_0-1)$ Freiheitsgraden und Korrelationen $1/2$ ist. Gültig,
wenn $\operatorname{Var}(X_i - X_l)$ für alle Paare gleich ist (Sphärizität).

**NM-bonf** (Auswahlform selbst hergeleitet; das Bonferroni-Quantil setzen nach Hong, Fan und Luo 2021 schon Clark und Yang 1986 ein): $t$ zum Niveau $1 - \alpha/(k-1)$ mit $n_0 - 1$ Freiheitsgraden,

$$N = \max\left(n_0,\ \left\lceil (t\,\max_{i<l} S_{il}/\delta)^2 \right\rceil\right)$$

Warum das für gemeinsam normale Zeilen reicht: $N$ hängt nur an den Stichprobenkovarianzen der ersten Stufe, die von den Stichprobenmitteln unabhängig sind. Bei
gegebenem $N$ ist $\bar X_i(N) - \bar X_b(N)$ normal; liegt die beste $b$ mindestens $\delta$ vor $i$, ist die Wahrscheinlichkeit, dass $i$ sie schlägt, höchstens
$E[\Phi(-t\,S_{ib}/\sigma_{ib})] = \alpha/(k-1)$ (t-Verteilung). Summiert über die $k-1$ anderen Varianten: höchstens $\alpha$.

**Greenhouse-Geisser-$\varepsilon$** mit der Zentrierung $P = I - J/k$ und $M = P\,\Sigma\,P$:

$$\varepsilon = \frac{(\operatorname{tr} M)^2}{(k-1)\,\operatorname{tr}(M^2)}$$

**Experiment 5.** $X_i = \mu_i + s_i a F + \sqrt{1-a^2}\,e_i$ mit $s_{\text{beste}} = -1$, sonst $+1$, $a^2 = -\rho$.

**Literatur** (Lesestufe in der README): Kim und Nelson, Winter Simulation Conference 2007 (gelesen); Goldsman und Nelson, Winter Simulation Conference 1998
(gelesen, NM-sph); Goldsman, Kim und Nelson, Winter Simulation Conference 2005 (teilweise gelesen); Eckman und Henderson, Winter Simulation Conference 2018
und ihr Arbeitspapier zu Zusagen mit fester Sicherheit (beide teilweise gelesen); Hong, Fan und Luo, „Review on Ranking and Selection“, arXiv:2008.00249, 2021
(Abschnitt 3.1 gelesen). Die Originalarbeiten von Rinott (1978), Kim/Nelson (2001), Nelson/Swann/Goldsman/Song (2001), Nelson/Matejcik (1995) und Clark/Yang (1986)
sind nicht gelesen.
        """
    )

sync_query_params()
st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
