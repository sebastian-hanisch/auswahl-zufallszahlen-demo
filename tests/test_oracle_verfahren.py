"""Orakel für die Verfahren: naive Schleifen auf denselben Beobachtungen, die Konstanten gegen Monte Carlo ihrer definierenden Wahrscheinlichkeit, eine zweite
Formel für die gemeinsame Varianz und die Abkürzung der zweiten Stufe in Experiment 5 gegen ausdrücklich gezogene Läufe."""

import math

import numpy as np
import pytest

import azz_kn as KN
import azz_konstanten as K
import azz_lagen as L
import azz_nm as NM
import azz_nsgs as NS
import azz_quellen as Q
import azz_rinott as RI
import azz_vorrat as W


def _vorrat_quelle(gemeinsam, seed=5):
    v = W.lade()
    return W.ziehquelle(v.ertrag(), seed, gemeinsam)


def _quellen():
    rng = np.random.default_rng(11)
    mu = rng.normal(0, 1.0, 5)
    kor = Q.NormalQuelle(mu, rng.uniform(0.5, 2.0, 5), 3)
    return {"vorrat gemeinsam": (_vorrat_quelle(True), 15, 5.0), "vorrat unabhängig": (_vorrat_quelle(False), 15, 10.0),
            "faktor": (L.FaktorQuelle(6, 0.5, -0.5, 4), 6, 0.5), "normal": (kor, 5, 0.8)}


def naiv_obs(q, m, i, j):
    return float(Q.werte(q, m, i, j))


def naive_kn(q, m, k, delta, n0, alpha=0.05, grenze=100_000):
    eta = 0.5 * ((2 * alpha / (k - 1)) ** (-2 / (n0 - 1)) - 1)
    h2 = 2 * eta * (n0 - 1)
    x = [[naiv_obs(q, m, i, j) for j in range(n0)] for i in range(k)]
    s2 = {}
    for i in range(k):
        for l in range(k):
            d = [x[i][j] - x[l][j] for j in range(n0)]
            md = sum(d) / n0
            s2[i, l] = sum((v - md) ** 2 for v in d) / (n0 - 1)
    summe = [sum(zeile) for zeile in x]
    anzahl = [n0] * k
    aktiv = set(range(k))
    r = n0
    while True:
        weg = set()
        for i in aktiv:
            for l in aktiv:
                if l != i:
                    w = max(0.0, delta / (2 * r) * (h2 * s2[i, l] / delta ** 2 - r))
                    if summe[i] / r < summe[l] / r - w:
                        weg.add(i)
        aktiv -= weg
        if len(aktiv) <= 1 or r >= grenze:
            break
        if all(r >= h2 * s2[i, o] / delta ** 2 for i in aktiv for o in aktiv if o != i):   # alle Grenzen zu: gleichauf, der Zufall wählt
            break                                                                         # welche, ist offen; bei stetigen Läufen nie
        for i in aktiv:
            summe[i] += naiv_obs(q, m, i, r)
            anzahl[i] += 1
        r += 1
    wahl = max(aktiv, key=lambda i: summe[i] / r)
    return wahl, anzahl


@pytest.mark.parametrize("name", ["vorrat gemeinsam", "vorrat unabhängig", "faktor", "normal"])
def test_kn_gleich_der_naiven_schleife(name):
    q, k, delta = _quellen()[name]
    n0 = 10
    e = KN.kn(q, 4, k, delta, n0)
    for m in range(4):
        wahl, anzahl = naive_kn(q, m, k, delta, n0)
        assert (int(e.wahl[m]), e.N[m].tolist()) == (wahl, anzahl)


def naive_nm(q, m, k, delta, n0, fassung, c):
    x = [[naiv_obs(q, m, i, j) for j in range(n0)] for i in range(k)]
    zeile = [sum(x[i]) / n0 for i in range(k)]
    spalte = [sum(x[i][j] for i in range(k)) / k for j in range(n0)]
    gesamt = sum(zeile) / k
    if fassung == "sph":
        quadrate = sum((x[i][j] - zeile[i] - spalte[j] + gesamt) ** 2 for i in range(k) for j in range(n0))
        s2 = 2 * quadrate / ((k - 1) * (n0 - 1))
    else:
        s2 = 0.0
        for i in range(k):
            for l in range(i + 1, k):
                d = [x[i][j] - x[l][j] for j in range(n0)]
                md = sum(d) / n0
                s2 = max(s2, sum((v - md) ** 2 for v in d) / (n0 - 1))
    n = max(n0, math.ceil(c * c * s2 / delta ** 2 * (1 - 1e-12)))
    mittel = [(sum(x[i]) + sum(naiv_obs(q, m, i, j) for j in range(n0, n))) / n for i in range(k)]
    return max(range(k), key=lambda i: mittel[i]), n


@pytest.mark.parametrize("fassung", NM.FASSUNGEN)
@pytest.mark.parametrize("name", ["vorrat gemeinsam", "faktor", "normal"])
def test_nm_gleich_der_naiven_schleife(fassung, name):
    q, k, delta = _quellen()[name]
    delta = delta * (2 if name == "vorrat gemeinsam" else 1)
    n0 = 10
    e = NM.nm(q, 3, k, delta, n0, fassung)
    for m in range(3):
        wahl, n = naive_nm(q, m, k, delta, n0, fassung, e.c)
        assert (int(e.wahl[m]), int(e.N_je[m])) == (wahl, n)
        assert e.laeufe[m] == k * n


def test_gemeinsame_varianz_ist_der_mittelwert_aller_paarvarianzen():
    """Zweiter Rechenweg: Σ_i Σ_j e_ij² = (1/k)·Σ_{i<l} Σ_j (d_ilj − d̄_il)², also S² = Mittel der S²_il über alle Paare."""
    rng = np.random.default_rng(2)
    for _ in range(200):
        k, n0 = int(rng.integers(2, 9)), int(rng.integers(2, 12))
        x = rng.normal(size=(1, k, n0)) @ rng.normal(size=(n0, n0))
        paare = KN.differenz_varianzen(x)[0][np.triu_indices(k, 1)]
        assert NM.nm_pooled_var(x)[0] == pytest.approx(paare.mean(), rel=1e-9)
        assert NM.nm_bonf_var(x)[0] == pytest.approx(paare.max(), rel=1e-12)


@pytest.mark.parametrize("k,n0", [(2, 5), (3, 10), (15, 20), (15, 5)])
def test_g_gegen_monte_carlo_der_definition(k, n0):
    """P(max T_i <= g) = 0,95 für T_i = (sqrt(½)·Z0 + sqrt(½)·Z_i) / sqrt(χ²_ν/ν), ν = (k−1)(n0−1), 2 Mio. Ziehungen."""
    rng = np.random.default_rng(7 * k + n0)
    nu = (k - 1) * (n0 - 1)
    g = NM.nm_g(k, n0)
    treffer = 0
    for _ in range(10):
        m = 200_000
        z0 = rng.standard_normal(m)
        zmax = np.full(m, -np.inf)
        for _i in range(k - 1):
            zmax = np.maximum(zmax, rng.standard_normal(m))
        t = math.sqrt(0.5) * (z0 + zmax) / np.sqrt(rng.chisquare(nu, m) / nu)
        treffer += int(np.sum(t <= g))
    assert abs(treffer / 2e6 - 0.95) < 4.5 * math.sqrt(0.95 * 0.05 / 2e6)


def test_g_quadratur_genau_auch_bei_vielen_freiheitsgraden():
    for k, n0 in [(15, 5), (15, 20), (15, 640), (15, 5120), (2, 20)]:
        nu = (k - 1) * (n0 - 1)
        assert NM.nm_g_wahrscheinlichkeit(NM.nm_g(k, n0), k, nu, 600) == pytest.approx(0.95, abs=1e-8)


def test_rinotts_h_gegen_monte_carlo_der_definition():
    """h so, dass P(Z_i·sqrt(ν(1/X_i + 1/Y)) <= h für alle i) = 0,95 mit Y, X_i ~ χ²_ν, k = 15, n0 = 20."""
    rng = np.random.default_rng(5)
    k, nu = 15, 19
    h = K.rinott_h(k, 20)
    treffer = 0
    for _ in range(10):
        m = 200_000
        y = rng.chisquare(nu, m)
        ok = np.ones(m, bool)
        for _i in range(k - 1):
            ok &= rng.standard_normal(m) * np.sqrt(nu * (1 / rng.chisquare(nu, m) + 1 / y)) <= h
        treffer += int(ok.sum())
    assert abs(treffer / 2e6 - 0.95) < 4.5 * math.sqrt(0.95 * 0.05 / 2e6)


def test_t_quantil_gegen_die_geschlossene_t4_verteilung():
    def t4(t):
        u = t * t / (4 + t * t)
        return 0.5 + 0.75 * math.copysign(math.sqrt(u), t) * (1 - u / 3)

    for p in (0.9, 0.95, 0.975, 0.999):
        assert t4(NS.t_quantil(p, 4)) == pytest.approx(p, abs=1e-10)


def test_t_quantile_gegen_scipy():
    stats = pytest.importorskip("scipy.stats")
    for k, n0 in [(15, 5), (15, 20), (15, 1280), (10, 20), (2, 20)]:
        assert NM.nm_bonf_t(k, n0) == pytest.approx(stats.t.ppf(1 - 0.05 / (k - 1), n0 - 1), abs=1e-8)


@pytest.mark.parametrize("verfahren", ["rinott", "nsgs", "nm_sph", "nm_bonf"])
def test_abkuerzung_der_zweiten_stufe_gegen_ausdruecklich_gezogene_laeufe(verfahren):
    """k = 2 und k = 5, ρ = −0,9: dieselbe erste Stufe, also exakt dieselben Läufe; die PCS beider Wege innerhalb des Zufallsfehlers."""
    for k in (2, 5):
        M, delta, rho, n0 = 4000, 0.5, -0.9, 20
        q = L.FaktorQuelle(k, delta, rho, 321)
        if verfahren == "rinott":
            e = RI.rinott(q, M, k, delta, n0)
        elif verfahren == "nsgs":
            e = NS.nsgs(q, M, k, delta, n0)
        else:
            e = NM.nm(q, M, k, delta, n0, verfahren[3:])
        wahl, laeufe = L.zweistufig_faktor(verfahren, M, k, delta, rho, n0, 321)
        assert np.array_equal(laeufe, e.laeufe)
        p1, p2 = float(np.mean(e.wahl == 0)), float(np.mean(wahl == 0))
        assert abs(p1 - p2) < 4.5 * math.sqrt(2 * 0.1 * 0.9 / M)


def test_abkuerzung_hat_die_richtige_kovarianz():
    """Summen über m_i zusätzliche Läufe: Varianz m_i, Kovarianz min(m_i, m_l)·ρ_il, Mittel m_i·μ_i."""
    extra = np.tile(np.array([[40.0, 100.0, 70.0]]), (200_000, 1))
    s = L.zweite_summen(extra, 3, 0.5, -0.5, 9, np.arange(200_000))
    erwartet = L.faktor_kovarianz(3, -0.5) * np.minimum.outer(extra[0], extra[0])
    assert np.allclose(s.mean(axis=0), extra[0] * L.faktor_mittel(3, 0.5), atol=0.1)
    assert np.allclose(np.cov(s.T), erwartet, atol=1.2)


def test_faktorlage_hat_die_beschriebenen_korrelationen():
    q = L.FaktorQuelle(4, 0.5, -0.5, 1)
    x = Q.block(q, np.arange(100_000), 4, 0, 1)[:, :, 0]
    c = np.corrcoef(x.T)
    soll = L.faktor_kovarianz(4, -0.5)
    assert np.allclose(c, soll, atol=0.012)
    assert np.allclose(x.mean(axis=0), [0.5, 0, 0, 0], atol=0.012)
    assert soll[0, 1] == pytest.approx(-0.5) and soll[1, 2] == pytest.approx(0.5)


@pytest.mark.parametrize("verfahren", ["kn", "nm_bonf"])
def test_zusage_mit_gemeinsamen_zufallszahlen_in_zufaelligen_gueltigen_lagen(verfahren):
    """KN und NM-bonf: gemeinsam normale Zeilen mit beliebiger Kovarianz, beste mindestens δ vorn: PCS nicht unter 95 % − 4 SE."""
    rng = np.random.default_rng(17)
    for lauf in range(12):
        k = int(rng.integers(2, 7))
        a = rng.normal(size=(k, k))
        sigma = a @ a.T / k + 0.05 * np.eye(k)
        mu = -rng.uniform(1.0, 2.0, k)
        mu[0] = 0.0
        delta = 1.0
        wurzel = np.linalg.cholesky(sigma)
        M, J = 600, 20_000

        class Zeilen:
            def starts(self, wdh, var):
                wdh, var = np.broadcast_arrays(np.asarray(wdh), np.asarray(var))
                return np.zeros(wdh.shape, dtype=np.uint64)

            def aus_start(self, start, var, j, wdh=None, w=wurzel, m=mu, kk=k, s=100 + lauf):
                import azz_rng as R

                var, j, wdh = np.broadcast_arrays(np.asarray(var), np.asarray(j), np.asarray(wdh))
                wert = m[var].astype(float)
                for u in range(kk):
                    wert = wert + w[var, u] * R.normal_bei(R.strom_start(s, wdh, u), j)
                return wert

        assert J > 0
        e = KN.kn(Zeilen(), M, k, delta, 10, max_r=J) if verfahren == "kn" else NM.nm(Zeilen(), M, k, delta, 10, "bonf")
        pcs = float(np.mean(e.wahl == 0))
        assert pcs >= 0.95 - 4 * math.sqrt(0.95 * 0.05 / M), (lauf, k, pcs)
