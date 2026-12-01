"""Orakel gegen die Definition der Synchronisierung.

Die Referenz unten ist aus dem Modelltext neu geschrieben und teilt mit dem vektorisierten Kern nur den Generator: Sie baut die Anlage mit Lkw als Objekten,
Warteschlangen als Listen und **reservierten** Plätzen („freier, noch nicht vergebener Platz“), leitet den Startzustand jedes Stroms mit Python-Ganzzahlen
selbst ab und liest die Zahlen **nacheinander** aus dem skalaren SplitMix64: Die k-te Zahl eines Stroms ist hier buchstäblich der k-te Aufruf."""

import heapq
import math
from collections import Counter

import numpy as np
import pytest

import azz_beispiele as BSP
import azz_rng as R
import azz_synchron as S
import azz_vehikel as V
import azz_vorrat as W

PLAETZE = (12, 8, 8)
RATEN = (12.0, 8.0, 6.0)
G = 0x9E3779B97F4A7C15
M64 = (1 << 64) - 1


def _mix(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def stromzustand(seed, lauf, zweck, variante):
    z = _mix((seed + G) & M64)
    for schluessel in (31, lauf, zweck, variante):
        z = _mix((z + (schluessel + 1) * G) & M64)
    return z


def referenz(lauf, verteilung, seed, modus):
    """Eine Schicht Ereignis für Ereignis. Zwecke: 0 Ankunft, 1 bis 3 Stufen, 4 gemeinsamer Bedienstrom, 5 ein Strom für alles."""
    variante = verteilung[0] * 100 + verteilung[1] * 10 + verteilung[2] if modus == "unabhaengig" else 0
    stroeme = {}

    def naechste(zweck):
        if zweck not in stroeme:
            stroeme[zweck] = R.SplitMix64(stromzustand(seed, lauf, zweck, variante))
        return -math.log1p(-stroeme[zweck].random())

    je_lkw = {}

    def zahl_je_lkw(stufe, lkw):
        folge = je_lkw.setdefault(stufe, [])
        while len(folge) <= lkw:
            folge.append(naechste(1 + stufe))
        return folge[lkw]

    schlange = [[], [], []]
    belegt = [0, 0, 0]          # Lkw an der Stufe
    reserviert = [0, 0, 0]      # an der Stufe vergebene, noch leere Plätze
    arbeitet = [0, 0, 0]
    ereignisse = []             # Bedienenden: (Zeit, laufende Nummer, Stufe, Lkw)
    t, lkw_zahl, abgewiesen, stunden, nummer = 0.0, 0, 0, 0.0, 0
    k_stufe = [0, 0, 0]
    beginne, ankuenfte = [], []
    zweck_ankunft = 5 if modus == "ein_strom" else 0
    naechste_ankunft = naechste(zweck_ankunft) / 18.0
    je_ereignis = Counter()
    ereignis = -1
    while True:
        t_ende = ereignisse[0][0] if ereignisse else math.inf
        t_neu = min(naechste_ankunft, t_ende)
        if t_neu >= 8.0:
            stunden += sum(belegt) * (8.0 - t)
            break
        stunden += sum(belegt) * (t_neu - t)
        t = t_neu
        ereignis += 1
        if naechste_ankunft <= t_ende:
            voll = belegt[0] + reserviert[0] >= PLAETZE[0]
            ankuenfte.append((t, voll))
            if voll:
                abgewiesen += 1
            else:
                belegt[0] += 1
                schlange[0].append(lkw_zahl)
            lkw_zahl += 1
            naechste_ankunft = t + naechste(zweck_ankunft) / 18.0
        else:
            _, _, s, lkw = heapq.heappop(ereignisse)
            arbeitet[s] -= 1
            belegt[s] -= 1
            if s < 2:
                reserviert[s + 1] -= 1
                belegt[s + 1] += 1
                schlange[s + 1].append(lkw)
        weiter = True
        while weiter:                                       # so lange, bis nichts mehr beginnen kann (ohne die Annahme „höchstens eine je Stufe“)
            weiter = False
            for s in (2, 1, 0):
                if schlange[s] and arbeitet[s] < verteilung[s] and (s == 2 or belegt[s + 1] + reserviert[s + 1] < PLAETZE[s + 1]):
                    lkw = schlange[s].pop(0)
                    if modus in ("je_zweck", "unabhaengig"):
                        x = naechste(1 + s)
                    elif modus == "je_lkw":
                        x = zahl_je_lkw(s, lkw)
                    elif modus == "ankuenfte_eigen":
                        x = naechste(4)
                    else:
                        x = naechste(5)
                    arbeitet[s] += 1
                    if s < 2:
                        reserviert[s + 1] += 1
                    nummer += 1
                    heapq.heappush(ereignisse, (t + x / RATEN[s], nummer, s, lkw))
                    beginne.append((s, k_stufe[s], lkw, x, x / RATEN[s]))
                    k_stufe[s] += 1
                    je_ereignis[(ereignis, s)] += 1
                    weiter = True
    return {"kosten": stunden + 3.0 * abgewiesen, "abgewiesen": abgewiesen, "beginne": beginne, "ankuenfte": ankuenfte,
            "je_ereignis": max(je_ereignis.values()), "endzustand": belegt, "ereignisse": ereignis + 1}


AUSWAHL = [(3, 3, 4), (2, 4, 4), (2, 3, 5), (6, 2, 2), (2, 6, 2), (2, 2, 6), (4, 3, 3)]
LAEUFE = [0, 1, 17, 19_999, 12_345_678_901]


@pytest.mark.parametrize("modus", S.MODI)
def test_vektorisierter_kern_gleich_der_referenz_aus_dem_modelltext(modus):
    spur = S.Spur()
    aus = S.simuliere(LAEUFE, AUSWAHL, 4711, modus, spur=spur)
    b, a = spur.beginne, spur.ankuenfte
    max_je_ereignis = 0
    for r, lauf in enumerate(LAEUFE):
        for v, verteilung in enumerate(AUSWAHL):
            ref = referenz(lauf, verteilung, 4711, modus)
            sim = r * len(AUSWAHL) + v
            assert aus["kosten"][r, v] == pytest.approx(ref["kosten"], rel=1e-12)
            assert aus["abgewiesen"][r, v] == ref["abgewiesen"]
            assert aus["endzustand"][r, v].tolist() == ref["endzustand"]
            meine = [(int(s), int(k), int(lkw), z, d) for s, k, lkw, z, d, wer in
                     zip(b["stufe"], b["k"], b["lkw"], b["zahl"], b["dauer"], b["sim"]) if wer == sim]
            assert [m[:3] for m in meine] == [x[:3] for x in ref["beginne"]]
            assert np.allclose([m[3] for m in meine], [x[3] for x in ref["beginne"]], rtol=1e-12, atol=0)
            assert np.allclose([m[4] for m in meine], [x[4] for x in ref["beginne"]], rtol=1e-12, atol=0)
            zeiten = a["zeit"][a["sim"] == sim]
            assert np.allclose(zeiten, [x[0] for x in ref["ankuenfte"]], rtol=1e-12, atol=0)
            assert a["abgewiesen"][a["sim"] == sim].astype(bool).tolist() == [x[1] for x in ref["ankuenfte"]]
            max_je_ereignis = max(max_je_ereignis, ref["je_ereignis"])
    # die Referenz wiederholt die Prüfung, bis nichts mehr beginnen kann: trotzdem nie zwei Beginne je Stufe und Ereignis
    assert max_je_ereignis == 1


def _spur_je_zweck(modus, laeufe=range(40), seed=99):
    spur = S.Spur()
    vert = V.verteilungen(15)
    aus = S.simuliere(list(laeufe), vert, seed, modus, spur=spur)
    return aus, spur.beginne, spur.ankuenfte, vert, list(laeufe)


def test_definition_je_zweck_die_k_te_begonnene_bedienung_bekommt_die_k_te_zahl_des_stroms_ihrer_stufe():
    """Definition wörtlich: k läuft je Schicht, Verteilung und Stufe in Zeitfolge 0, 1, 2, …, und die benutzte Zahl ist die k-te Ausgabe eines nacheinander
    gelesenen Stroms (Zufalls-Seed, Schicht, Stufe); Dauer = Zahl / Rate."""
    _, b, _, vert, laeufe = _spur_je_zweck("je_zweck")
    folgen = {}
    for r, lauf in enumerate(laeufe):
        for s in range(3):
            strom = R.SplitMix64(stromzustand(99, lauf, 1 + s, 0))
            folgen[(r, s)] = [-math.log1p(-strom.random()) for _ in range(260)]
    geprueft = 0
    for sim in range(len(laeufe) * 15):
        r = sim // 15
        for s in range(3):
            wahl = (b["sim"] == sim) & (b["stufe"] == s)
            zeit, k, zahl, dauer = b["zeit"][wahl], b["k"][wahl], b["zahl"][wahl], b["dauer"][wahl]
            ordnung = np.argsort(zeit, kind="stable")
            assert k[ordnung].tolist() == list(range(wahl.sum()))
            soll = np.array(folgen[(r, s)][: wahl.sum()])
            assert np.allclose(zahl[ordnung], soll, rtol=1e-13, atol=0)
            assert np.array_equal(dauer, zahl / RATEN[s])
            geprueft += int(wahl.sum())
    assert geprueft > 200_000


@pytest.mark.parametrize("modus", ["je_zweck", "je_lkw", "ankuenfte_eigen"])
def test_ankuenfte_sind_in_allen_15_verteilungen_bitgleich(modus):
    _, _, a, _, laeufe = _spur_je_zweck(modus)
    for r in range(len(laeufe)):
        zeiten = [a["zeit"][a["sim"] == r * 15 + v] for v in range(15)]
        for z in zeiten[1:]:
            assert z.tobytes() == zeiten[0].tobytes()


@pytest.mark.parametrize("modus", ["unabhaengig", "ein_strom"])
def test_ankuenfte_unterscheiden_sich_ohne_gemeinsamen_ankunftsstrom(modus):
    _, _, a, _, _ = _spur_je_zweck(modus, range(5))
    assert not np.array_equal(a["zeit"][a["sim"] == 0][:20], a["zeit"][a["sim"] == 1][:20])


def _dauern_je_k(b, sim, stufe, schluessel="k"):
    wahl = (b["sim"] == sim) & (b["stufe"] == stufe)
    return dict(zip(b[schluessel][wahl].tolist(), b["dauer"][wahl].tolist()))


def test_je_zweck_die_dauer_des_k_ten_bedienbeginns_ist_in_allen_verteilungen_bitgleich():
    _, b, _, _, laeufe = _spur_je_zweck("je_zweck", range(10))
    verschiedene_lkw = False
    for r in range(len(laeufe)):
        for s in range(3):
            je = [_dauern_je_k(b, r * 15 + v, s) for v in range(15)]
            for andere in je[1:]:
                gemeinsam = set(je[0]) & set(andere)
                assert gemeinsam and all(je[0][k] == andere[k] for k in gemeinsam)
            # die Dauer hängt nicht am Lkw: derselbe Lkw hat in zwei Verteilungen verschiedene Dauern (wegen Überholen)
            lkw = [_dauern_je_k(b, r * 15 + v, s, "lkw") for v in range(15)]
            verschiedene_lkw |= any(lkw[0][t] != lkw[1][t] for t in set(lkw[0]) & set(lkw[1]))
    assert verschiedene_lkw


def test_je_lkw_die_dauer_haengt_am_lkw_und_nicht_an_der_nummer_des_beginns():
    _, b, _, _, laeufe = _spur_je_zweck("je_lkw", range(10))
    k_verschieden = False
    for r in range(len(laeufe)):
        for s in range(3):
            lkw = [_dauern_je_k(b, r * 15 + v, s, "lkw") for v in range(15)]
            for andere in lkw[1:]:
                assert all(lkw[0][t] == andere[t] for t in set(lkw[0]) & set(andere))
            k = [_dauern_je_k(b, r * 15 + v, s) for v in range(15)]
            k_verschieden |= any(k[0][j] != k[1][j] for j in set(k[0]) & set(k[1]))
    assert k_verschieden


def test_ein_strom_koppelt_die_bedienzeiten_nicht():
    _, b, _, _, _ = _spur_je_zweck("ein_strom", range(3))
    a, c = _dauern_je_k(b, 0, 2), _dauern_je_k(b, 1, 2)
    assert sum(a[k] != c[k] for k in set(a) & set(c)) > 0.8 * len(set(a) & set(c))


def test_hoechstens_ein_bedienbeginn_je_stufe_und_ereignis_an_vielen_ereignissen():
    """Über alle 36 Verteilungen; der Kern beginnt je Stufe und Ereignis höchstens einmal, die Referenz oben prüft, dass mehr auch nie möglich wäre."""
    ereignisse = 0
    for verteilung in V.alle_verteilungen():
        for lauf in (3, 4):
            ref = referenz(lauf, verteilung, 5, "je_zweck")
            assert ref["je_ereignis"] == 1
            ereignisse += ref["ereignisse"]
    assert ereignisse > 20_000


def test_nach_einem_ereignis_kann_nichts_mehr_beginnen_arbeitserhalt():
    """An jedem Zustand nach dem Beginn-Schritt gilt für jede Stufe: kein weiterer Beginn möglich (geprüft über die Referenz mit Schleife bis zum Stillstand,
    deren Kosten mit dem Kern übereinstimmen)."""
    for verteilung in [(1, 1, 8), (8, 1, 1), (1, 8, 1)]:
        aus = S.simuliere([7], [verteilung], 3, "je_zweck")
        assert aus["kosten"][0, 0] == pytest.approx(referenz(7, verteilung, 3, "je_zweck")["kosten"], rel=1e-12)


def test_drei_lkw_je_zweck_und_je_lkw_geben_verschiedene_zahlen():
    zweck, lkw = BSP.tabelle()
    assert zweck["a"]["austritte"] == lkw["a"]["austritte"] == [15.0, 16.0, 20.0]
    assert zweck["a"]["lkw_minuten"] == 48.0 and zweck["a"]["rampenfolge"] == [1, 2, 3]
    assert zweck["b"]["rampenfolge"] == lkw["b"]["rampenfolge"] == [2, 3, 1]
    assert zweck["b"]["austritte"] == [14.0, 8.0, 9.0] and zweck["b"]["lkw_minuten"] == 28.0
    assert lkw["b"]["austritte"] == [15.0, 4.0, 10.0] and lkw["b"]["lkw_minuten"] == 26.0
    assert (zweck["differenz"], lkw["differenz"]) == (20.0, 22.0)


def _positionen(zustaende):
    """Lage jedes Startzustands im SplitMix64-Zyklus: der Zustand ist s + n·G, also n = z·G^(−1) modulo 2^64."""
    invers = pow(G, -1, 1 << 64)
    return sorted((int(z) * invers) & M64 for z in zustaende)


def test_stromzustaende_ueberschneiden_sich_im_genutzten_bereich_nicht():
    """Zwei Ströme überschneiden sich genau dann in den ersten D Zahlen, wenn ihre Lagen im Zyklus weniger als D auseinanderliegen. Geprüft: alle Ströme des
    Vorrats (20 000 Schichten, alle sechs Zwecke), dazu die der unabhängigen Fassung für 2 000 Schichten. D = 2 000 liegt weit über dem Verbrauch."""
    laeufe = np.arange(W.ZEILEN)
    zwecke = np.arange(S.ZWECKE_ANZAHL)
    zustaende = list(S.strom_zustand(W.VORRAT_SEED, laeufe[:, None], zwecke[None, :]).ravel())
    schluessel = np.array([S.varianten_schluessel(v) for v in W.verteilungen()])
    zustaende += list(S.strom_zustand(W.VORRAT_SEED, np.arange(2000)[:, None, None], zwecke[None, None, :4], schluessel[None, :, None]).ravel())
    p = _positionen(zustaende)
    abstaende = [b - a for a, b in zip(p, p[1:])] + [p[0] + (1 << 64) - p[-1]]
    assert len(p) == W.ZEILEN * 6 + 2000 * 15 * 4
    assert min(abstaende) >= 2000


def test_verbrauch_bleibt_weit_unter_der_geprueften_laenge():
    aus = S.simuliere(np.arange(400), V.verteilungen(15), W.VORRAT_SEED, "ein_strom")
    assert int(aus["ankuenfte"].max()) * 4 < 2000


def test_stromzustand_und_exponentialzahl_gleich_der_skalaren_ableitung():
    for seed, lauf, zweck, variante in [(0, 0, 0, 0), (30, 19_999, 3, 0), (4711, 1 << 41, 5, 334)]:
        z = stromzustand(seed, lauf, zweck, variante)
        assert int(S.strom_zustand(seed, lauf, zweck, variante)) == z
        strom = R.SplitMix64(z)
        soll = [-math.log1p(-strom.random()) for _ in range(5)]
        assert np.allclose(S.zieh_exp(np.uint64(z), np.arange(5)), soll, rtol=1e-15, atol=0)


def test_ergebnis_haengt_nicht_an_der_stueckelung_und_nicht_an_der_auswahl_der_verteilungen():
    a = S.simuliere(np.arange(30), V.verteilungen(15), 8, "je_zweck", stueck=7)
    b = S.simuliere(np.arange(30), V.verteilungen(15), 8, "je_zweck")
    assert a["kosten"].tobytes() == b["kosten"].tobytes()
    c = S.simuliere(np.arange(10, 20), [(2, 4, 4)], 8, "je_zweck")
    assert c["kosten"][:, 0].tobytes() == b["kosten"][10:20, V.verteilungen(15).index((2, 4, 4))].tobytes()
