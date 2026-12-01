"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import azz_constants as C
import azz_kn as KN
from azz_format import zahl

MAX_PUNKTE = 300                    # Verlauf eines KN-Laufs für die Anzeige ausdünnen


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.22), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _stichprobe(n: int, behalten) -> np.ndarray:
    """Höchstens MAX_PUNKTE Schritte (dazu die in `behalten` genannten)."""
    idx = np.unique(np.round(np.linspace(0, n - 1, min(n, MAX_PUNKTE))).astype(int))
    return np.unique(np.concatenate([idx, np.asarray(sorted(behalten), dtype=int)]))


def konkurrent(lauf) -> int:
    """Die Verteilung, die KN als letzte gestrichen hat (nach Abbruch: eine der übrigen Verbliebenen; bei Ende im Gleichstand: eine, die mit der
    gewählten gleichauf liegt)."""
    gewaehlt = lauf.wahl
    spur = lauf.ergebnis.spur
    if lauf.ergebnis.abgeschnitten[0]:
        rest = [i for i in spur[-1]["aktiv"] if i != gewaehlt]
    elif lauf.gleichauf():
        rest = [i for i in lauf.verblieben() if i != gewaehlt]
    else:
        schritt = next(s for s in reversed(spur) if s["ausgeschieden"])
        rest = schritt["ausgeschieden"]
    return int(rest[0])


def build_kn_verlauf(lauf):
    """Rückstand jeder noch laufenden Verteilung auf das beste laufende Mittel (in Kosten) über r; gestrichelt die Grenze W für die zuletzt gestrichene
    gegen die gewählte."""
    spur = lauf.ergebnis.spur
    gewaehlt, zweite = lauf.wahl, konkurrent(lauf)
    wichtig = [i for i, s in enumerate(spur) if s["ausgeschieden"]]
    idx = _stichprobe(len(spur), wichtig + [0, len(spur) - 1])
    rs = np.array([spur[i]["r"] for i in idx])
    mittel = np.array([spur[i]["mittel"] for i in idx])
    abstand = np.round(np.nanmax(mittel, axis=1, keepdims=True) - mittel, 4)
    fig = go.Figure()
    for v, name in enumerate(lauf.namen):
        hervor = v in (gewaehlt, zweite)
        farbe = C.COLOR_CHOSEN if v == gewaehlt else (C.COLOR["kn"] if v == zweite else C.COLOR_OTHER)
        fig.add_trace(go.Scatter(x=rs, y=abstand[:, v], mode="lines", name=name, line=dict(width=3 if hervor else 1, color=farbe), showlegend=hervor,
                                 hovertemplate=name + ", r = %{x}: Rückstand %{y:.2f}<extra></extra>"))
    raus_x, raus_y, raus_text = [], [], []
    for i in wichtig:
        m = spur[i]["mittel"]
        for v in spur[i]["ausgeschieden"]:
            raus_x.append(spur[i]["r"])
            raus_y.append(float(np.nanmax(m) - m[v]))
            raus_text.append(lauf.namen[v])
    fig.add_trace(go.Scatter(x=raus_x, y=raus_y, mode="markers", name="gestrichen", marker=dict(symbol="x", size=10, color="#444"),
                             customdata=raus_text, hovertemplate="%{customdata} gestrichen bei r = %{x}<extra></extra>"))
    w = KN.kn_grenze(lauf.ergebnis.S2[zweite, gewaehlt], rs, lauf.ergebnis.h2, lauf.delta)
    fig.add_trace(go.Scatter(x=rs, y=np.round(w, 4), mode="lines", name=f"Grenze W: {lauf.namen[zweite]} gegen {lauf.namen[gewaehlt]}",
                             line=dict(dash="dash", color=C.COLOR["kn"], width=2), hovertemplate="r = %{x}: W = %{y:.2f}<extra></extra>"))
    if len(rs) > 1 and rs[-1] > 20 * rs[0]:
        fig.update_xaxes(type="log")
    fig.update_xaxes(title_text="Läufe je noch laufender Verteilung (r)")
    fig.update_yaxes(title_text="Rückstand zum besten Mittel (Kosten)")
    return _base(fig, 380)


def build_laeufe_je(lauf):
    fig = go.Figure(go.Bar(x=lauf.namen, y=lauf.ergebnis.N[0], marker_color=[C.COLOR_CHOSEN if i == lauf.wahl else C.COLOR["kn"] for i in range(len(lauf.namen))],
                           hovertemplate="%{x}: %{y} Läufe<extra></extra>"))
    fig.update_yaxes(title_text="Läufe je Verteilung")
    fig.update_xaxes(type="category")
    return _base(fig, 280)


def build_paar(d, name_a: str, name_b: str):
    """Streudiagramm gepaarter Kosten je Schicht."""
    x, y = np.round(d["x"], 2), np.round(d["y"], 2)
    unten, oben = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
    fig = go.Figure(go.Scatter(x=x, y=y, mode="markers", marker=dict(size=5, color=C.COLOR["kn"], opacity=0.55), name="eine Schicht",
                               hovertemplate=name_a + " %{x:.1f}, " + name_b + " %{y:.1f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[unten, oben], y=[unten, oben], mode="lines", line=dict(color="gray", dash="dot", width=1), name="gleiche Kosten",
                             hoverinfo="skip"))
    fig.update_xaxes(title_text=f"Kosten {name_a}")
    fig.update_yaxes(title_text=f"Kosten {name_b}")
    return _base(fig, 380)


def build_sparen(zellen):
    """zellen: {verfahren: {art: {schema: Zelle}}}. Läufe je Auswahl (log), unabhängig und gemeinsam, je n0-Art."""
    namen = [C.VERFAHREN_NAMEN[v] for v in C.VERFAHREN]
    fig = go.Figure()
    for schema, muster in (("unabhaengig", ""), ("gemeinsam", "")):
        werte = [zellen[v][schema]["laeufe"] for v in C.VERFAHREN]
        quoten = [[100 * zellen[v][schema]["x"] / zellen[v][schema]["M"], 100 * zellen[v][schema]["y"] / zellen[v][schema]["M"],
                   zellen[v][schema]["n0"]] for v in C.VERFAHREN]
        fig.add_trace(go.Bar(x=namen, y=werte, name=C.SCHEMA_NAMEN[schema], marker=dict(color=C.COLOR_SCHEMA[schema], pattern_shape=muster),
                             text=[f"{w:,.0f}".replace(",", " ") for w in werte], textposition="outside", customdata=quoten,
                             hovertemplate="%{x}, " + C.SCHEMA_NAMEN[schema]
                             + ": %{y:,.0f} Läufe, PCS %{customdata[0]:.1f} %, PGS %{customdata[1]:.1f} %, n0 = %{customdata[2]}<extra></extra>"))
    alle = [zellen[v][s]["laeufe"] for v in C.VERFAHREN for s in C.SCHEMATA]
    fig.update_yaxes(title_text="Läufe je Auswahl (log)", type="log", range=[float(np.log10(min(alle)) - 0.4), float(np.log10(max(alle)) + 0.35)])
    fig.update_layout(barmode="group")
    return _base(fig, 360)


def build_korrelationen(korr, modus: str):
    """Verteilung der 105 Paarkorrelationen aus frisch simulierten Schichten."""
    fig = go.Figure(go.Histogram(x=np.round(korr, 4), xbins=dict(start=-0.2, end=1.0001, size=0.05), marker_color=C.COLOR["kn"],
                                 hovertemplate="Korrelation %{x}: %{y} Paare<extra></extra>"))
    fig.add_vline(x=float(np.median(korr)), line=dict(color=C.COLOR_CHOSEN, width=2))
    fig.update_xaxes(title_text="Korrelation der Kosten zweier Verteilungen (rote Linie: Median)", range=[-0.2, 1.02])
    fig.update_yaxes(title_text="Zahl der Paare")
    return _base(fig, 300)


def build_modus_faktoren(faktoren: dict, gewaehlt: str):
    """KN-Faktor je Stromregel."""
    modi = list(faktoren)
    namen = [C.MODUS_NAMEN[m] for m in modi]
    werte = [faktoren[m] for m in modi]
    fig = go.Figure(go.Bar(x=namen, y=np.round(werte, 3), marker_color=[C.COLOR_CHOSEN if m == gewaehlt else C.COLOR["kn"] for m in modi],
                           text=[zahl(w, 2) for w in werte], textposition="outside", hovertemplate="%{x}: KN-Faktor %{y:.2f}<extra></extra>"))
    fig.add_hline(y=1.0, line=dict(color="gray", dash="dash", width=1))
    fig.update_yaxes(title_text="KN: Läufe unabhängig / gemeinsam", range=[0, max(werte) * 1.2 + 0.2])
    return _base(fig, 320)


def build_heatmap(d, beste: int):
    """Varianzen aller Paardifferenzen; die beste der gewählten Lage ist eingerahmt."""
    var = np.round(d["var"], 1)
    namen = d["namen"]
    fig = go.Figure(go.Heatmap(z=var, x=namen, y=namen, colorscale="Viridis", colorbar=dict(title=dict(text="Varianz", side="top")),
                               hovertemplate="%{y} minus %{x}: Varianz %{z:.1f}<extra></extra>"))
    for form in (dict(x0=-0.5, x1=len(namen) - 0.5, y0=beste - 0.5, y1=beste + 0.5), dict(x0=beste - 0.5, x1=beste + 0.5, y0=-0.5, y1=len(namen) - 0.5)):
        fig.add_shape(type="rect", line=dict(color=C.COLOR_CHOSEN, width=2), **form)
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(type="category", tickangle=-60)
    return _base(fig, 520)


def build_e4_pcs(zellen):
    """PCS je Verfahren und Schema mit zwei Standardfehlern; Linie bei 95 %."""
    namen = [C.VERFAHREN_NAMEN[v] for v in C.VERFAHREN]
    fig = go.Figure()
    for schema in ("unabhaengig", "gemeinsam"):
        p = [zellen[v][schema]["x"] / zellen[v][schema]["M"] for v in C.VERFAHREN]
        se = [np.sqrt(q * (1 - q) / zellen[v][schema]["M"]) for q, v in zip(p, C.VERFAHREN)]
        fig.add_trace(go.Bar(x=namen, y=np.round(100 * np.array(p), 2), name=f"PCS {C.SCHEMA_NAMEN[schema]}", marker_color=C.COLOR_SCHEMA[schema],
                             error_y=dict(type="data", array=np.round(200 * np.array(se), 3), thickness=1.2),
                             hovertemplate="%{x}: %{y:.2f} %<extra></extra>"))
    fig.add_hline(y=95.0, line=dict(color="gray", dash="dash", width=1))
    tief = min(100 * zellen[v][s]["x"] / zellen[v][s]["M"] for v in C.VERFAHREN for s in C.SCHEMATA)
    fig.update_yaxes(title_text="PCS in %", range=[max(0.0, min(tief - 5, 90.0)), 101.5])
    fig.update_layout(barmode="group")
    return _base(fig, 340)


def build_e5(werte: dict, rho_aktuell: float):
    """werte: {verfahren: [(rho, pcs)]}; PCS über die Korrelation."""
    fig = go.Figure()
    for v in C.VERFAHREN:
        xs = [zahl(r, 2) for r, _ in werte[v]]
        fig.add_trace(go.Scatter(x=xs, y=np.round([100 * p for _, p in werte[v]], 2), mode="lines+markers", name=C.VERFAHREN_NAMEN[v],
                                 line=dict(color=C.COLOR[v], width=2), hovertemplate=C.VERFAHREN_NAMEN[v] + ", ρ = %{x}: PCS %{y:.2f} %<extra></extra>"))
    fig.add_hline(y=95.0, line=dict(color="gray", dash="dash", width=1))
    akt = zahl(rho_aktuell, 2)
    xs = [zahl(r, 2) for r, _ in werte[C.VERFAHREN[0]]]
    if akt in xs:
        fig.add_vline(x=xs.index(akt), line=dict(color="rgba(228,87,86,0.55)", width=1))
    fig.update_xaxes(title_text="Korrelation der besten mit jeder anderen (ρ)", type="category")
    fig.update_yaxes(title_text="PCS in %")
    return _base(fig, 360)
