"""Orakel Randverteilungen: Keine Stromregel darf das Gesetz einer einzelnen Verteilung ändern, nur die Kopplung zwischen ihnen.

Geprüft wird jede Stromregel gegen (a) die exakten Erwartungswerte der instationären Markov-Kette (Kosten, abgewiesene Lkw, Lkw-Stunden) und (b) die exakte
**Verteilung** des Zustands am Schichtende, hier aus einem eigenen, aus dem Modelltext aufgebauten Generator mit dem Matrixexponential von scipy."""

import numpy as np
import pytest

import azz_synchron as S
import azz_vehikel as V

VERT = V.verteilungen(15)


@pytest.fixture(scope="module", params=S.MODI)
def stichprobe(request):
    """2 500 frisch simulierte (unverschobene) Schichten je Verteilung."""
    return request.param, S.simuliere(np.arange(2500) + 77_000, VERT, 20240, request.param)


def test_mittlere_kosten_jeder_verteilung_gegen_die_exakte_kette(stichprobe):
    _, a = stichprobe
    wahr = V.wahrheit_alle(VERT)
    k = a["kosten"]
    z = (k.mean(axis=0) - wahr) / (k.std(axis=0, ddof=1) / np.sqrt(k.shape[0]))
    assert np.abs(z).max() < 4.5, z.round(2)


def test_abgewiesene_lkw_und_lkw_stunden_gegen_die_exakte_kette(stichprobe):
    _, a = stichprobe
    exakt = np.array([V.erwartete_integrale(s)[:2] for s in VERT])           # (Lkw-Stunden, abgewiesen)
    for spalte, feld in enumerate((a["lkw_stunden"], a["abgewiesen"].astype(float))):
        se = np.maximum(feld.std(axis=0, ddof=1), 0.05) / np.sqrt(feld.shape[0])
        z = (feld.mean(axis=0) - exakt[:, spalte]) / se
        assert np.abs(z).max() < 4.5, (spalte, z.round(2))


def test_ankuenfte_sind_poissonverteilt(stichprobe):
    """Zahl der Ankünfte in 8 h: Mittel und Varianz 18 · 8 = 144."""
    _, a = stichprobe
    anz = a["ankuenfte"][:, 0].astype(float)
    assert abs(anz.mean() - 144) < 4 * np.sqrt(144 / anz.size)
    assert 0.9 * 144 < anz.var(ddof=1) < 1.1 * 144


def exakter_endzustand(verteilung):
    """p(T) der Kette mit eigenem Aufbau: Zustände (n1, n2, n3), Raten aus dem Modelltext, Matrixexponential auf den Startvektor."""
    sp = pytest.importorskip("scipy.sparse")
    la = pytest.importorskip("scipy.sparse.linalg")
    zustaende = [(a, b, c) for a in range(13) for b in range(9) for c in range(9)]
    nr = {z: i for i, z in enumerate(zustaende)}
    zeilen, spalten, werte = [], [], []

    def kante(von, nach, rate):
        zeilen.extend([nr[nach], nr[von]])
        spalten.extend([nr[von], nr[von]])
        werte.extend([rate, -rate])

    s1, s2, s3 = verteilung
    for z in zustaende:
        a, b, c = z
        if a < 12:
            kante(z, (a + 1, b, c), 18.0)
        r1 = 12.0 * max(0, min(a, s1, 8 - b))
        if r1 > 0:
            kante(z, (a - 1, b + 1, c), r1)
        r2 = 8.0 * max(0, min(b, s2, 8 - c))
        if r2 > 0:
            kante(z, (a, b - 1, c + 1), r2)
        r3 = 6.0 * min(c, s3)
        if r3 > 0:
            kante(z, (a, b, c - 1), r3)
    q = sp.csc_matrix((werte, (zeilen, spalten)), shape=(len(zustaende),) * 2)
    p0 = np.zeros(len(zustaende))
    p0[nr[(0, 0, 0)]] = 1.0
    p = la.expm_multiply(q * 8.0, p0)
    return p.reshape(13, 9, 9)


@pytest.mark.parametrize("modus", S.MODI)
def test_verteilung_des_zustands_am_schichtende_gegen_das_matrixexponential(modus):
    """Die ganze Randverteilung von n1, n2 und n3 am Schichtende, drei Verteilungen, je 8 000 Schichten; jede Zelle mit erwarteter Anzahl >= 10."""
    vert = [(3, 3, 4), (2, 4, 4), (2, 2, 6)]
    aus = S.simuliere(np.arange(8000) + 5_000_000, vert, 515, modus)["endzustand"]
    geprueft = 0
    for v, s in enumerate(vert):
        p = exakter_endzustand(s)
        assert p.sum() == pytest.approx(1.0, abs=1e-9)
        for stufe in range(3):
            rand = p.sum(axis=tuple(i for i in range(3) if i != stufe))
            haeufig = np.bincount(aus[:, v, stufe], minlength=rand.size) / aus.shape[0]
            grob = rand * aus.shape[0] >= 10
            z = (haeufig[grob] - rand[grob]) / np.sqrt(rand[grob] * (1 - rand[grob]) / aus.shape[0])
            assert np.abs(z).max() < 4.5, (s, stufe, z.round(2))
            geprueft += int(grob.sum())
    assert geprueft > 40
