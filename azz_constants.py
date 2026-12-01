"""Konstanten: Reglerwerte, vorgerechnete Zellen, Zufalls-Seeds, Verdikt-Schwellen, Farben und Presets."""

SEED_MAX, DEFAULT_SEED = 999999, 4711
ALPHA, ZIEL = 0.05, 0.95
N0_STANDARD = 20
LIVE_M = 200                       # Wiederholungen der live gerechneten Auswahlen (KN und NSGS)
LIVE_ZEILEN = 500                  # frische Schichten für Experiment 1 und 3
LIVE_LAUF_OFFSET = 1 << 40         # Schichtnummern der live simulierten Zeilen (nie dieselben wie im Vorrat)
E5_LIVE_M = 20_000                 # Wiederholungen von Rinott und NSGS bei k = 2 in Experiment 5

# --- Zufalls-Seeds der vorgerechneten Messungen: Abstimmen, Messen, frische Schichten und synthetisch sind getrennt ---------------------------
ABSTIMM_SEED = 1001
MESS_SEED = 2002
FRISCH_SEED = 3003
SYNTH_SEED = 4004
GLEICH_SEED = 5005                 # gleich verteiltes Budget

# --- Lagen und vorgerechnete Zellen ------------------------------------------------------------------------------------------------------------
DELTA_LKW = (10, 5, 2)             # natürliche Anlage (Kosten je Schicht)
DELTA_LFC = (5, 2)                 # ungünstigste Lage mit dem Rauschen der Anlage
ZUORDNUNGEN = ("wahr", "groesste", "kleinste")
SCHEMATA = ("gemeinsam", "unabhaengig")
ARTEN = ("std", "abg")
VERFAHREN = ("kn", "nsgs", "rinott", "nm_sph", "nm_bonf")
MODI = ("unabhaengig", "ein_strom", "ankuenfte_eigen", "je_zweck", "je_lkw")

# Experiment 5: synthetisch
SYNTH_DELTA = 0.5
SYNTH_N0 = 20
SYNTH_RHO = (0.0, -0.25, -0.5, -0.9)
SYNTH_K = (2, 10)

# frische Gegenprobe: (Schema, Verfahren, δ, Wiederholungen); n0 = das auf dem Abstimm-Seed gewählte
FRISCH_ZELLEN = (("gemeinsam", "kn", 5, 1000), ("gemeinsam", "kn", 2, 400), ("unabhaengig", "kn", 5, 400),
                 ("gemeinsam", "nsgs", 5, 600), ("gemeinsam", "rinott", 5, 300), ("gemeinsam", "nm_sph", 5, 600),
                 ("gemeinsam", "nm_bonf", 5, 400))


def zelle_key(lage: str, delta) -> str:
    """lage: 'natur' oder die Zuordnung der ungünstigsten Lage."""
    return f"{lage}|{delta:g}"


def alle_lagen():
    """(Lage, δ) aller vorgerechneten Zellen mit allen Verfahren, Schemata und beiden n0-Arten."""
    return [("natur", d) for d in DELTA_LKW] + [(z, d) for z in ZUORDNUNGEN for d in DELTA_LFC]


# --- Beschriftungen -----------------------------------------------------------------------------------------------------------------------------
VERFAHREN_NAMEN = {"kn": "KN", "nsgs": "NSGS", "rinott": "Rinott", "nm_sph": "NM-sph", "nm_bonf": "NM-bonf"}
VERFAHREN_LANG = {"kn": "KN (Kim und Nelson)", "nsgs": "NSGS (Nelson, Swann, Goldsman, Song)", "rinott": "Rinott",
                  "nm_sph": "NM-sph (Nelson/Matejcik, Sphärizität)", "nm_bonf": "NM-bonf (Nelson/Matejcik, Bonferroni)"}
# Kennzeichen, wo ein Verfahren an der Anlage außerhalb seiner Voraussetzungen läuft (leer: nicht)
AUSSERHALB = {"kn": "", "nsgs": "mit gemeinsamen Zahlen außerhalb der Voraussetzung (verlangt unabhängige Varianten)",
              "rinott": "mit gemeinsamen Zahlen außerhalb der Voraussetzung (verlangt unabhängige Varianten)",
              "nm_sph": "Voraussetzung verletzt: Sphärizität gilt an dieser Anlage nicht, auch unabhängig nicht", "nm_bonf": ""}
MODUS_NAMEN = {"unabhaengig": "Unabhängige Läufe", "ein_strom": "Ein Strom für alles", "ankuenfte_eigen": "Nur Ankünfte eigen",
               "je_zweck": "Je Zweck (Regel dieser Demo)", "je_lkw": "Je Lkw"}
MODUS_KURZ = {
    "unabhaengig": "Jede Verteilung hat eigene Ströme (Zufalls-Seed, Schicht, Zweck und Verteilung).",
    "ein_strom": "Alle Verteilungen sehen denselben Zufalls-Seed, aber Ankünfte und Bedienzeiten kommen aus **einem** Strom in Ereignisreihenfolge.",
    "ankuenfte_eigen": "Die Ankünfte haben einen eigenen Strom, alle Bedienzeiten teilen sich einen zweiten in der Reihenfolge der Bedienbeginne.",
    "je_zweck": "Vier Ströme je Schicht: Ankunft, Einfahrt, Prüfung, Rampe. Die k-te begonnene Bedienung einer Stufe bekommt die k-te Zahl des Stroms dieser Stufe.",
    "je_lkw": "Die Bedienzeit hängt am Lkw: Der j-te ankommende Lkw bekommt auf jeder Stufe die j-te Zahl des Stroms dieser Stufe.",
}
SCHEMA_NAMEN = {"gemeinsam": "gemeinsam", "unabhaengig": "unabhängig"}
ART_NAMEN = {"std": "n0 = 20 für alle", "abg": "n0 je Verfahren abgestimmt"}
ZUORDNUNG_NAMEN = {"wahr": "die wahre beste (3,3,4)", "groesste": "die mit der größten Differenzvarianz", "kleinste": "die mit der kleinsten Differenzvarianz"}
LAGE_NAMEN = {"natur": "Wie die Anlage ist", "konstruiert": "Ungünstigste Lage (konstruiert)"}

# --- Reglerwerte -------------------------------------------------------------------------------------------------------------------------------
PRIM_N0 = (10, 20, 40, 80, 160)   # n0 = 5 kostet bei δ = 2 unabhängig rund 3 s für die 200 live gerechneten KN-Wiederholungen
E1_ZEILEN_MIN, E1_ZEILEN_MAX = 100, 500          # frisch simulierte Schichten in Experiment 1 (Rechenzeit linear)
STANDARD_PAAR = ("(3,3,4)", "(2,4,4)")
PRIM_MAX_R = 100_000               # KN bricht eine einzelne Wiederholung nach so vielen Läufen je Variante ab

# --- Verdikt-Schwellen -------------------------------------------------------------------------------------------------------------------------
E1_SPART = 1.5                     # Experiment 1: ab hier „deutlich weniger variabel“
E1_UNTEN = 0.8
SPART = 1.25                       # Faktor >= SPART: „spart“
SPART_WENIG = 1.05                 # darüber: „spart wenig“
MEHR = 0.95                        # darunter: „braucht mehr“; dazwischen „ändert die Läufe kaum“
KOPPLUNG_MINDEST = 0.2             # Median-Korrelation darunter: kaum Kopplung
E5_KLAR = 0.94                     # PCS darunter: klar unter der Marke
E5_MARKE = 0.95

# --- Farben -----------------------------------------------------------------------------------------------------------------------------------
COLOR = {"kn": "#2F6B65", "nsgs": "#f58518", "rinott": "#4c78a8", "nm_sph": "#b279a2", "nm_bonf": "#9d755d"}
COLOR_SCHEMA = {"gemeinsam": "#2F6B65", "unabhaengig": "#a0a0a0"}
COLOR_BEST = "#2F6B65"
COLOR_CHOSEN = "#e45756"
COLOR_OTHER = "rgba(130,130,130,0.75)"


# --- Presets (Schnellstart) ---------------------------------------------------------------------------------------------------------------------
def _preset(**kw):
    basis = {
        "prim_schema": "gemeinsam", "prim_delta": 5, "prim_n0": N0_STANDARD, "seed": DEFAULT_SEED,
        "e1_a": STANDARD_PAAR[0], "e1_b": STANDARD_PAAR[1], "e1_zeilen": E1_ZEILEN_MAX,
        "e2_delta": 5, "e2_art": "abg",
        "e3_modus": "je_zweck", "e3_delta": 5, "e3_art": "abg",
        "e4_lage": "natur", "e4_zuordnung": "groesste", "e4_delta": 5, "e4_art": "std",
        "e5_rho": -0.9, "e5_k": 2,
    }
    basis.update(kw)
    return basis


PRESETS = {
    "Standard (δ = 5, gemeinsam)": _preset(),
    "Unabhängig": _preset(prim_schema="unabhaengig", e3_modus="unabhaengig"),
    "Ein Strom für alles": _preset(e3_modus="ein_strom"),
    "Ungünstigste Lage": _preset(e4_lage="konstruiert"),
    "Kleines δ": _preset(prim_delta=2, e2_delta=2, e3_delta=2, e4_delta=2),
}
PRESET_HELP = {
    "Standard (δ = 5, gemeinsam)": "δ = 5 Kosteneinheiten, KN mit gemeinsamen Zufallszahlen, Regel „je Zweck“.",
    "Unabhängig": "Der Lauf oben zieht für jede Verteilung eigene Schichten (die Vergleichsbasis); Experiment 3 steht auf „Unabhängige Läufe“.",
    "Ein Strom für alles": "Experiment 3 zeigt die Falle: derselbe Zufalls-Seed, aber ein einziger Strom für Ankünfte und Bedienzeiten. Der Lauf oben bleibt bei „je Zweck“.",
    "Ungünstigste Lage": "Experiment 4 zeigt die konstruierte Lage mit dem Rauschen der Anlage; beste ist die Verteilung mit der größten Differenzvarianz.",
    "Kleines δ": "δ = 2 im Lauf oben, in der Kernfrage und in den Experimenten 2 bis 4: kleinerer Abstand, der zählt, also mehr Läufe.",
}
