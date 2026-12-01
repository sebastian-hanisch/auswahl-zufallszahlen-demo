"""Kopierte Dateien stimmen mit ihrer Quelle überein, wenn die Quelle neben dem Repo liegt (sonst übersprungen).

* Die Kernmodule stammen aus auswahlzusage-demo, NSGS aus aussieben-demo. Jede Kopie hat genau eine zusätzliche erste Zeile mit der Herkunft; sonst ist nur
  der Präfix durch `azz_` ersetzt.
* azz_rng.py enthält im oberen Teil die SplitMix64-Vorlage des Website-Repos.
* modul_frisch.py ist eine wörtliche Kopie aus taktik-muster-demo, die Tests dazu mit einem zusätzlichen Aufbau-Test für app.py."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
VORLAGE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
TAKTIK = ROOT.parent / "taktik-muster-demo"
KOPIEN = [("auswahlzusage-demo", "asz_", name) for name in ("rng", "konstanten", "quellen", "rinott", "kn", "vehikel", "format")] + [
    ("aussieben-demo", "sie_", "nsgs")]


def _text(pfad: Path) -> str:
    return pfad.read_text(encoding="utf-8").replace("\r\n", "\n")


@pytest.mark.parametrize("repo,praefix,name", KOPIEN)
def test_kernmodul_ist_eine_kopie_nur_mit_anderem_praefix(repo, praefix, name):
    quelle = ROOT.parent / repo / f"{praefix}{name}.py"
    if not quelle.is_file():
        pytest.skip(f"{repo} liegt nicht neben dem Repo")
    kopf, rest = _text(ROOT / f"azz_{name}.py").split("\n", 1)
    assert kopf == f"# Kopie von {repo}/{praefix}{name}.py; geändert ist nur der Präfix (geprüft in tests/test_kopien.py)."
    assert rest == _text(quelle).replace(praefix, "azz_")


@pytest.mark.skipif(not VORLAGE.is_file(), reason="Vorlage liegt nicht neben dem Repo")
def test_splitmix64_teil_ist_woertlich_die_vorlage():
    marke = "MASK = (1 << 64) - 1"
    vorlage = _text(VORLAGE)
    vorlage = vorlage[vorlage.index(marke):].strip()
    kopie = _text(ROOT / "azz_rng.py")
    kopie = kopie[kopie.index(marke): kopie.index("# --- vektorisierte Fassung")].strip()
    assert kopie == vorlage


@pytest.mark.skipif(not (TAKTIK / "modul_frisch.py").is_file(), reason="taktik-muster-demo liegt nicht neben dem Repo")
def test_modul_frisch_ist_eine_kopie():
    assert (ROOT / "modul_frisch.py").read_bytes().replace(b"\r\n", b"\n") == (TAKTIK / "modul_frisch.py").read_bytes().replace(b"\r\n", b"\n")
    quelle = _text(TAKTIK / "tests" / "test_modul_frisch.py").strip()
    assert _text(ROOT / "tests" / "test_modul_frisch.py").startswith(quelle)
