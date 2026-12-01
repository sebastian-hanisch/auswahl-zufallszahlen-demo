# Kopie von auswahlzusage-demo/asz_format.py; geändert ist nur der Präfix (geprüft in tests/test_kopien.py).
"""Zahlen für die Anzeige: Dezimalkomma, Anteile in Prozent, Tausender mit Leerzeichen."""


def zahl(x: float, stellen: int = 2) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def kurz(x: float, stellen: int = 2) -> str:
    """Wie `zahl`, aber ohne überflüssige Nullen (0,50 -> 0,5; 5,00 -> 5)."""
    s = f"{x:.{stellen}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s.replace(".", ",")


def ganz(n: float) -> str:
    """Ganze Zahl mit Leerzeichen als Tausendertrenner."""
    return f"{int(round(n)):,}".replace(",", " ")


def anteil(p: float, stellen: int = 1) -> str:
    """Anteil in Prozent; sehr nahe an 0 oder 100 % ohne falsche Gewissheit."""
    if p > 1.0 - 0.5 * 10 ** (-stellen - 2):
        return "über " + zahl(100.0 - 10 ** (-stellen), stellen) + " %"
    if 0.0 < p < 0.5 * 10 ** (-stellen - 2):
        return "unter " + zahl(10 ** (-stellen), stellen) + " %"
    return zahl(100.0 * p, stellen) + " %"


def faktor(x: float) -> str:
    """Faktor mit einer Stelle unter 10, sonst ganzzahlig."""
    return zahl(x, 1) if x < 9.95 else ganz(x)
