"""Erzeugt den eingefrorenen Vorrat `data/azz_vorrat.npz` (20 000 gekoppelte Schichten × 15 Verteilungen, Regel „je Zweck“, Kosten als float32) und die
exakte Wahrheit.

    python tools/azz_make_pool.py            # neu erzeugen (unter einer Minute)
    python tools/azz_make_pool.py --check    # Form, Prüfsumme, Wahrheit und neu gerechnete Zeilen (drei Blöcke zu je 100), mit relativer Toleranz"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import azz_vehikel as V  # noqa: E402
import azz_vorrat as W  # noqa: E402

CHECK_STARTS = (0, 7_300, 19_900)
CHECK_LAENGE = 100
TOLERANZ = 1e-5              # relativ (float32, und numpy-Logarithmus kann in der letzten Stelle abweichen)


def erzeuge():
    t0 = time.time()
    wahrheit = V.wahrheit_alle(W.verteilungen())
    roh = np.empty((W.ZEILEN, 15), dtype=np.float32)
    for a in range(0, W.ZEILEN, W.BLOCK):
        roh[a:a + W.BLOCK] = W.erzeuge_zeilen(a, a + W.BLOCK)
        print(f"Zeilen {a + W.BLOCK}  ({time.time() - t0:.0f} s)", flush=True)
    W.DATEI.parent.mkdir(exist_ok=True)
    np.savez_compressed(W.DATEI, kosten=roh, wahrheit=wahrheit, pruefsumme=np.array(W.pruefsumme(roh)), seed=np.array(W.VORRAT_SEED))
    bericht(roh, wahrheit)
    print(f"geschrieben: {W.DATEI} ({W.DATEI.stat().st_size / 1e6:.2f} MB)")


def bericht(roh, wahrheit):
    mittel = roh.astype(np.float64).mean(axis=0)
    se = roh.astype(np.float64).std(axis=0, ddof=1) / np.sqrt(roh.shape[0])
    z = (mittel - wahrheit) / se
    vv = np.abs(mittel - wahrheit)
    korr = W.paar_korrelationen(roh)
    print(f"größte Verschiebung auf die Wahrheit: {vv.max():.4f} (Verteilung {V.name(W.verteilungen()[int(vv.argmax())])}); "
          f"größtes |z| {np.abs(z).max():.2f}; Korrelation Median {np.median(korr):.3f}, kleinste {korr.min():.3f}, größte {korr.max():.3f}")


def pruefe() -> int:
    fehler = []
    with np.load(W.DATEI) as d:
        roh, wahrheit, summe, seed = d["kosten"], d["wahrheit"], str(d["pruefsumme"]), int(d["seed"])
    if roh.shape != (W.ZEILEN, 15) or roh.dtype != np.float32:
        fehler.append(f"Datenform {roh.shape} {roh.dtype}")
    if W.pruefsumme(roh) != summe:
        fehler.append("Prüfsumme stimmt nicht")
    if seed != W.VORRAT_SEED:
        fehler.append("anderer Zufalls-Seed")
    soll = V.wahrheit_alle(W.verteilungen())
    if not np.allclose(soll, wahrheit, rtol=0, atol=1e-8):
        fehler.append("gespeicherte Wahrheit weicht ab")
    for a in CHECK_STARTS:
        neu = W.erzeuge_zeilen(a, a + CHECK_LAENGE).astype(np.float32)
        alt = roh[a:a + CHECK_LAENGE]
        abweich = np.mean(~np.isclose(neu, alt, rtol=TOLERANZ, atol=1e-4))
        print(f"Zeilen {a} bis {a + CHECK_LAENGE - 1}: Anteil abweichender Schichten {abweich:.4f}")
        if abweich > 0.002:
            fehler.append(f"Zeilen ab {a} weichen ab")
    bericht(roh, wahrheit)
    print("OK" if not fehler else "FEHLER: " + "; ".join(fehler))
    return 1 if fehler else 0


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(pruefe())
    erzeuge()
