"""Rechnet alle eingefrorenen Messungen der Demo und schreibt `data/azz_tabellen.json`.

    python tools/azz_make_tables.py <Teil> [<Teil> ...]   # Teile rechnen; Teilergebnisse in data/teile/ (ein Aufruf endet an der Zeitgrenze und macht
                                                          # beim nächsten Aufruf weiter, bis er „fertig“ meldet)
    python tools/azz_make_tables.py bauen                 # aus den Teilen data/azz_tabellen.json mit Prüfsumme schreiben
    python tools/azz_make_tables.py --check               # Form, Prüfsumme und eine kleine neu gerechnete Teilmenge

Teile: abstimmung, zellen, modi, gleich, synth, frisch.
Seeds: ABSTIMM_SEED (n0 wählen), MESS_SEED (messen), FRISCH_SEED (frisch simulierte, unverschobene Schichten), SYNTH_SEED (Experiment 5),
GLEICH_SEED (gleich verteiltes Budget). Die Vorräte der anderen Stromregeln (je 20 000 Schichten, Seed wie der Hauptvorrat) liegen nur
vorübergehend in data/teile/."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import azz_constants as C  # noqa: E402
import azz_frisch as F  # noqa: E402
import azz_kn as KN  # noqa: E402
import azz_lagen as L  # noqa: E402
import azz_messung as M  # noqa: E402
import azz_synchron as S  # noqa: E402
import azz_vehikel as V  # noqa: E402
import azz_vorrat as W  # noqa: E402

TEILE = ROOT / "data" / "teile"
ZIEL_DATEI = ROOT / "data" / "azz_tabellen.json"
ZEITGRENZE = float(os.environ.get("AZZ_ZEITGRENZE", "380"))      # Sekunden je Aufruf
START = time.time()
FRISCH_BLOCK_WDH = 25                # so viele Wiederholungen je Teilschritt der frischen Messung (KN: 100)
GLEICH_NMAX = {"gemeinsam": 160, "unabhaengig": 700}
GLEICH_M = 20_000


def log(*a):
    """Eine Protokollzeile. Kann die Ausgabe ein Zeichen nicht darstellen (Windows, umgeleitet in cp1252: etwa δ), wird es ersetzt statt abzubrechen."""
    text = " ".join(str(x) for x in a)
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        kodierung = sys.stdout.encoding or "ascii"
        print(text.encode(kodierung, "replace").decode(kodierung), flush=True)


def zeit_um() -> bool:
    return time.time() - START > ZEITGRENZE


def lade_teil(name) -> dict:
    p = TEILE / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def speichere_teil(name, daten):
    TEILE.mkdir(parents=True, exist_ok=True)
    tmp = TEILE / f"{name}.json.tmp"
    tmp.write_text(json.dumps(daten, ensure_ascii=False), encoding="utf-8")
    tmp.replace(TEILE / f"{name}.json")


# --- Lagen -------------------------------------------------------------------------------------------------------------------------------------
_VORRAT = None


def vorrat():
    global _VORRAT
    if _VORRAT is None:
        _VORRAT = W.lade()
    return _VORRAT


def lage_daten(lage: str, delta):
    """(Erträge (Zeilen, 15), wahre Erträge) für 'natur' oder eine Zuordnung der ungünstigsten Lage."""
    v = vorrat()
    if lage == "natur":
        return v.ertrag(), v.wahrheit_ertrag()
    return L.unguenstig(v, lage, float(delta))


def m_abstimmen(verfahren: str) -> int:
    return 200 if verfahren == "kn" else 2000


def m_messen(lage: str, verfahren: str, delta, gemeinsam: bool) -> int:
    if verfahren == "kn":
        return 2000
    if lage != "natur" and verfahren == "nm_sph" and gemeinsam:
        return 10_000                                  # an dieser Zelle hängt das Verdikt in Experiment 4
    if delta <= 2 and (verfahren in ("rinott", "nm_bonf") or (verfahren == "nm_sph" and not gemeinsam)):
        return 2000
    return 4000


def zelle(ertrag, wahr, gemeinsam: bool, verfahren: str, delta, abst_n0: int, mm: int) -> dict:
    aus = {}
    for art, n0 in (("std", C.N0_STANDARD), ("abg", abst_n0)):
        if art == "abg" and n0 == C.N0_STANDARD:
            aus["abg"] = aus["std"]                      # dieselbe Einstellung, dieselbe Messung
            continue
        q = W.ziehquelle(ertrag, C.MESS_SEED, gemeinsam)
        aus[art] = dict(M.messe(verfahren, q, wahr, float(delta), n0, mm), n0=n0)
    return aus


def teil_abstimmung():
    aus = lade_teil("abstimmung")
    for lage, d in C.alle_lagen():
        ertrag, wahr = lage_daten(lage, d)
        for schema in C.SCHEMATA:
            for verfahren in C.VERFAHREN:
                key = f"{C.zelle_key(lage, d)}|{schema}|{verfahren}"
                if key in aus:
                    continue
                if zeit_um():
                    return False
                t = time.time()
                q = W.ziehquelle(ertrag, C.ABSTIMM_SEED, schema == "gemeinsam")
                aus[key] = M.abstimmen(verfahren, q, 15, float(d), m_abstimmen(verfahren))
                log(key, "n0", aus[key]["n0"], "Rand" if aus[key]["rand"] else "", f"{time.time() - t:.1f} s")
                speichere_teil("abstimmung", aus)
    return True


def teil_zellen():
    abst = lade_teil("abstimmung")
    aus = lade_teil("zellen")
    for lage, d in C.alle_lagen():
        ertrag, wahr = lage_daten(lage, d)
        for schema in C.SCHEMATA:
            for verfahren in C.VERFAHREN:
                key = f"{C.zelle_key(lage, d)}|{schema}|{verfahren}"
                if key in aus:
                    continue
                if zeit_um():
                    return False
                t = time.time()
                aus[key] = zelle(ertrag, wahr, schema == "gemeinsam", verfahren, d, abst[key]["n0"], m_messen(lage, verfahren, d, schema == "gemeinsam"))
                s, a = aus[key]["std"], aus[key]["abg"]
                log(key, f"std {s['laeufe']:.0f} PCS {s['x'] / s['M']:.3f} | abg n0={a['n0']} {a['laeufe']:.0f} PCS {a['x'] / a['M']:.3f}"
                    f" PGS {a['y'] / a['M']:.4f}  {time.time() - t:.0f} s")
                speichere_teil("zellen", aus)
    return True


# --- Stromregeln -------------------------------------------------------------------------------------------------------------------------------
def modus_roh(modus: str):
    """20 000 Schichten × 15 Verteilungen (Kosten) einer Stromregel; 'je_zweck' ist der Hauptvorrat."""
    if modus == "je_zweck":
        with np.load(W.DATEI) as d:
            return d["kosten"].astype(np.float64)
    p = TEILE / f"pool_{modus}.npy"
    if not p.exists():
        TEILE.mkdir(parents=True, exist_ok=True)
        roh = np.concatenate([W.erzeuge_zeilen(a, a + W.BLOCK, modus) for a in range(0, W.ZEILEN, W.BLOCK)]).astype(np.float32)
        np.save(p, roh)
        log("Vorrat", modus, f"{time.time() - START:.0f} s")
    return np.load(p).astype(np.float64)


def modus_vorrat(modus: str):
    wahr = vorrat().wahrheit
    return W.Vorrat(modus_roh(modus), wahr)


def korrelationsmasse(kosten) -> dict:
    k = W.paar_korrelationen(kosten)
    return {"median": float(np.median(k)), "min": float(k.min()), "max": float(k.max()), "negativ": int((k < 0).sum()), "paare": int(k.size)}


def teil_modi():
    aus = lade_teil("modi")
    for modus in C.MODI:
        if zeit_um():
            return False
        mv = modus_vorrat(modus)
        eintrag = aus.get(modus, {"korrelation": korrelationsmasse(mv.kosten), "verschiebung_max": float(np.abs(mv.verschiebung).max())})
        aus[modus] = eintrag
        for d in C.DELTA_LKW:
            for verfahren in C.VERFAHREN:
                key = f"{d:g}|{verfahren}"
                if key in eintrag:
                    continue
                if zeit_um():
                    return False
                t = time.time()
                q = W.ziehquelle(mv.ertrag(), C.ABSTIMM_SEED, True)
                abst = M.abstimmen(verfahren, q, 15, float(d), m_abstimmen(verfahren))
                eintrag[key] = zelle(mv.ertrag(), mv.wahrheit_ertrag(), True, verfahren, d, abst["n0"], m_messen("natur", verfahren, d, True))
                eintrag[key]["abstimmung"] = abst
                log(modus, key, f"std {eintrag[key]['std']['laeufe']:.0f} abg {eintrag[key]['abg']['laeufe']:.0f} n0={abst['n0']} {time.time() - t:.0f} s")
                speichere_teil("modi", aus)
        speichere_teil("modi", aus)
    return True


def teil_gleich():
    """Gleich verteiltes Budget: kleinstes n je Verteilung für PGS(2) >= 0,95 bzw. erwartete Opportunitätskosten <= 0,1."""
    aus = lade_teil("gleich")
    for modus in C.MODI:
        if modus in aus:
            continue
        if zeit_um():
            return False
        t = time.time()
        mv = modus_vorrat(modus)
        schwach = modus in ("unabhaengig", "ein_strom")              # fast ohne Kopplung braucht man so viele Läufe wie unabhängig
        n_max = GLEICH_NMAX["unabhaengig" if schwach else "gemeinsam"]
        r = M.gleichverteilung(mv.ertrag(), True, mv.wahrheit_ertrag(), 2.0, n_max, GLEICH_M, C.GLEICH_SEED, block=100 if schwach else 500)
        aus[modus] = {"n_pgs": r["n_pgs"], "n_eoc": r["n_eoc"], "M": GLEICH_M, "n_max": n_max}
        log(modus, aus[modus], f"{time.time() - t:.0f} s")
        speichere_teil("gleich", aus)
    if "unabhaengige_ziehung" not in aus:
        if zeit_um():
            return False
        t = time.time()
        v = vorrat()
        r = M.gleichverteilung(v.ertrag(), False, v.wahrheit_ertrag(), 2.0, GLEICH_NMAX["unabhaengig"], GLEICH_M, C.GLEICH_SEED + 1, block=100)
        aus["unabhaengige_ziehung"] = {"n_pgs": r["n_pgs"], "n_eoc": r["n_eoc"], "M": GLEICH_M}
        log("unabhängige Ziehung", aus["unabhaengige_ziehung"], f"{time.time() - t:.0f} s")
        speichere_teil("gleich", aus)
    return True


# --- Experiment 5 ------------------------------------------------------------------------------------------------------------------------------
def m_synth(verfahren: str) -> int:
    return 40_000 if verfahren == "kn" else 200_000


def synth_zelle(verfahren: str, k: int, rho: float, mm: int, wdh0: int = 0) -> dict:
    mu = L.faktor_mittel(k, C.SYNTH_DELTA)
    if verfahren == "kn":
        q = L.FaktorQuelle(k, C.SYNTH_DELTA, rho, C.SYNTH_SEED)
        e = KN.kn(q, mm, k, C.SYNTH_DELTA, C.SYNTH_N0, C.ALPHA, wdh0=wdh0)
        wahl, laeufe = e.wahl, e.laeufe
    else:
        wahl, laeufe = L.zweistufig_faktor(verfahren, mm, k, C.SYNTH_DELTA, rho, C.SYNTH_N0, C.SYNTH_SEED, wdh0=wdh0)
    return {"x": int(np.sum(mu[wahl] >= mu.max() - 1e-9)), "M": int(mm), "laeufe": float(laeufe.mean())}


def teil_synth():
    aus = lade_teil("synth")
    for k in C.SYNTH_K:
        for rho in C.SYNTH_RHO:
            for verfahren in C.VERFAHREN:
                key = f"{k}|{rho:g}|{verfahren}"
                if key in aus:
                    continue
                if zeit_um():
                    return False
                t = time.time()
                aus[key] = synth_zelle(verfahren, k, rho, m_synth(verfahren))
                log(key, f"PCS {aus[key]['x'] / aus[key]['M']:.4f} Läufe {aus[key]['laeufe']:.0f} {time.time() - t:.0f} s")
                speichere_teil("synth", aus)
    return True


# --- frische Gegenprobe ------------------------------------------------------------------------------------------------------------------------
def frisch_n0(schema: str, verfahren: str, delta) -> int:
    return lade_teil("abstimmung")[f"natur|{delta:g}|{schema}|{verfahren}"]["n0"] if (TEILE / "abstimmung.json").exists() else \
        json.loads(ZIEL_DATEI.read_text(encoding="utf-8"))["abstimmung"][f"natur|{delta:g}|{schema}|{verfahren}"]["n0"]


def frische_quelle(gemeinsam: bool):
    """Quelle der vorgerechneten Gegenprobe: fester Seed, Bereich des Simulators (nicht der Live-Bereich der App)."""
    return F.FrischQuelle(C.FRISCH_SEED, V.verteilungen(15), gemeinsam=gemeinsam, block=50, bereich=S.ZWECK_SYNCHRON)


def frisch_stueck(schema: str, verfahren: str, delta, n0: int, wdh0: int, anzahl: int) -> dict:
    """Wiederholungen wdh0 .. wdh0+anzahl−1 mit frisch simulierten Schichten: je Wiederholung Läufe, gewählte Variante."""
    q = frische_quelle(schema == "gemeinsam")
    e = M.laufe(verfahren, q, anzahl, 15, float(delta), n0, wdh0=wdh0)
    return {"laeufe": e.laeufe.tolist(), "wahl": e.wahl.tolist(), "schichten": q.schichten}


def frisch_auswerten(roh: dict, delta) -> dict:
    wahr = vorrat().wahrheit_ertrag()
    laeufe = np.array(roh["laeufe"], dtype=np.float64)
    wahl = np.array(roh["wahl"])
    return {"laeufe": float(laeufe.mean()), "se": float(laeufe.std(ddof=1) / np.sqrt(laeufe.size)), "M": int(laeufe.size),
            "x": int(np.sum(wahr[wahl] >= wahr.max() - 1e-9)), "y": int(np.sum(M.gute_menge(wahr, float(delta))[wahl])),
            "eoc": float(np.mean(wahr.max() - wahr[wahl]))}


def teil_frisch():
    aus = lade_teil("frisch")
    for schema, verfahren, d, mm in C.FRISCH_ZELLEN:
        key = f"{schema}|{verfahren}|{d:g}"
        n0 = frisch_n0(schema, verfahren, d)
        eintrag = aus.get(key, {"n0": n0, "delta": d, "schema": schema, "verfahren": verfahren, "ziel": mm,
                                "roh": {"laeufe": [], "wahl": [], "schichten": 0}})
        aus[key] = eintrag
        while len(eintrag["roh"]["laeufe"]) < mm:
            if zeit_um():
                return False
            t = time.time()
            a = len(eintrag["roh"]["laeufe"])
            b = min(FRISCH_BLOCK_WDH if verfahren != "kn" else 100, mm - a)
            r = frisch_stueck(schema, verfahren, d, n0, a, b)
            for name in ("laeufe", "wahl"):
                eintrag["roh"][name] += r[name]
            eintrag["roh"]["schichten"] += r["schichten"]
            speichere_teil("frisch", aus)
            log(key, len(eintrag["roh"]["laeufe"]), "von", mm, f"{time.time() - t:.0f} s")
    return True


TEIL_FUNKTIONEN = {"abstimmung": teil_abstimmung, "zellen": teil_zellen, "modi": teil_modi, "gleich": teil_gleich, "synth": teil_synth,
                   "frisch": teil_frisch}


# --- Zusammenbauen und Prüfen ----------------------------------------------------------------------------------------------------------------------
def inhalt_summe(daten: dict) -> str:
    ohne = {k: v for k, v in daten.items() if k != "pruefsumme"}
    return hashlib.sha256(json.dumps(ohne, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def bauen():
    fehlt = [n for n in TEIL_FUNKTIONEN if not (TEILE / f"{n}.json").exists()]
    if fehlt:
        raise SystemExit(f"Teile fehlen: {fehlt}")
    frisch = {}
    for key, e in lade_teil("frisch").items():
        if len(e["roh"]["laeufe"]) < e["ziel"]:
            raise SystemExit(f"frisch {key} ist nicht fertig")
        frisch[key] = dict(frisch_auswerten(e["roh"], e["delta"]), n0=e["n0"], delta=e["delta"], schema=e["schema"], verfahren=e["verfahren"],
                           schichten=e["roh"]["schichten"], probe={"laeufe": e["roh"]["laeufe"][:10], "wahl": e["roh"]["wahl"][:10]})
    with np.load(W.DATEI) as d:
        vorrat_summe = str(d["pruefsumme"])
    daten = {"vorrat_pruefsumme": vorrat_summe,
             "seeds": {"abstimm": C.ABSTIMM_SEED, "mess": C.MESS_SEED, "frisch": C.FRISCH_SEED, "synth": C.SYNTH_SEED, "gleich": C.GLEICH_SEED},
             "abstimmung": lade_teil("abstimmung"), "zellen": lade_teil("zellen"), "modi": lade_teil("modi"), "gleich": lade_teil("gleich"),
             "synth": lade_teil("synth"), "frisch": frisch}
    daten["pruefsumme"] = inhalt_summe(daten)
    ZIEL_DATEI.write_text(json.dumps(daten, ensure_ascii=False, indent=None, separators=(",", ":")), encoding="utf-8", newline="\n")
    log(f"geschrieben: {ZIEL_DATEI} ({ZIEL_DATEI.stat().st_size / 1e3:.0f} KB)")


def erwartete_schluessel() -> dict:
    zellen = [f"{C.zelle_key(lage, d)}|{s}|{v}" for lage, d in C.alle_lagen() for s in C.SCHEMATA for v in C.VERFAHREN]
    return {"abstimmung": zellen, "zellen": zellen, "synth": [f"{k}|{r:g}|{v}" for k in C.SYNTH_K for r in C.SYNTH_RHO for v in C.VERFAHREN],
            "modi": list(C.MODI), "gleich": list(C.MODI) + ["unabhaengige_ziehung"],
            "frisch": [f"{s}|{v}|{d:g}" for s, v, d, _ in C.FRISCH_ZELLEN]}


def pruefe() -> int:
    fehler = []
    daten = json.loads(ZIEL_DATEI.read_text(encoding="utf-8"))
    if inhalt_summe(daten) != daten["pruefsumme"]:
        fehler.append("Prüfsumme der Tabellen stimmt nicht")
    with np.load(W.DATEI) as d:
        if str(d["pruefsumme"]) != daten["vorrat_pruefsumme"]:
            fehler.append("die Tabellen gehören zu einem anderen Vorrat")
    for teil, schluessel in erwartete_schluessel().items():
        if sorted(daten[teil]) != sorted(schluessel):
            fehler.append(f"Teil {teil}: Schlüssel fehlen oder sind überzählig")
    for lage, d_, schema, verfahren in (("natur", 5, "gemeinsam", "kn"), ("groesste", 5, "gemeinsam", "nm_sph"),
                                        ("natur", 10, "unabhaengig", "nsgs")):
        key = f"{C.zelle_key(lage, d_)}|{schema}|{verfahren}"
        ertrag, wahr = lage_daten(lage, d_)
        q = W.ziehquelle(ertrag, C.ABSTIMM_SEED, schema == "gemeinsam")
        neu_abst = M.abstimmen(verfahren, q, 15, float(d_), m_abstimmen(verfahren))
        if neu_abst["n0"] != daten["abstimmung"][key]["n0"]:
            fehler.append(f"Abstimmung {key}: n0 {neu_abst['n0']} gegen {daten['abstimmung'][key]['n0']}")
        neu = zelle(ertrag, wahr, schema == "gemeinsam", verfahren, d_, daten["abstimmung"][key]["n0"], m_messen(lage, verfahren, d_, schema == "gemeinsam"))
        for art in C.ARTEN:
            alt = daten["zellen"][key][art]
            ok = abs(neu[art]["laeufe"] - alt["laeufe"]) <= 1e-6 * alt["laeufe"] and abs(neu[art]["x"] - alt["x"]) <= 2
            log(key, art, f"Läufe {neu[art]['laeufe']:.1f} / {alt['laeufe']:.1f}, richtige {neu[art]['x']} / {alt['x']}")
            if not ok:
                fehler.append(f"Zelle {key} {art} weicht ab")
    # ein Block einer anderen Stromregel: Korrelation im Band
    block = W.erzeuge_zeilen(0, W.BLOCK, "ein_strom")
    median = float(np.median(W.paar_korrelationen(block)))
    log(f"ein Strom, erste {W.BLOCK} Schichten: Median-Korrelation {median:.3f} (alle 20 000: {daten['modi']['ein_strom']['korrelation']['median']:.3f})")
    if abs(median - daten["modi"]["ein_strom"]["korrelation"]["median"]) > 0.03:
        fehler.append("Stromregel 'ein Strom' weicht ab")
    # Experiment 5: eine zweistufige Zelle neu (Normalzahlen: letzte Binärstelle plattformabhängig)
    neu = synth_zelle("rinott", 2, -0.9, m_synth("rinott"))
    alt = daten["synth"]["2|-0.9|rinott"]
    log(f"synthetisch Rinott k=2 ρ=−0,9: {neu['x']} / {alt['x']}")
    if abs(neu["x"] - alt["x"]) > 5:
        fehler.append("synthetische Zelle weicht ab")
    # frische Schichten: die ersten Wiederholungen der KN-Zelle neu
    f = daten["frisch"]["gemeinsam|kn|5"]
    r = frisch_stueck("gemeinsam", "kn", 5, f["n0"], 0, 10)
    gleich = sum(a == b for a, b in zip(r["laeufe"], f["probe"]["laeufe"]))
    log(f"frisch KN δ = 5: {gleich} von 10 Wiederholungen mit gleichen Läufen")
    if gleich < 9:
        fehler.append("frische Messung weicht ab")
    log("OK" if not fehler else "FEHLER: " + "; ".join(fehler))
    return 1 if fehler else 0


def main(argv):
    if "--check" in argv:
        sys.exit(pruefe())
    if argv == ["bauen"]:
        bauen()
        return
    if not argv or any(a not in TEIL_FUNKTIONEN for a in argv):
        raise SystemExit(__doc__)
    for name in argv:
        if not TEIL_FUNKTIONEN[name]():
            log(f"Zeitgrenze erreicht in „{name}“, bitte erneut aufrufen")
            return
        log(f"{name}: fertig ({time.time() - START:.0f} s)")


if __name__ == "__main__":
    main(sys.argv[1:])
