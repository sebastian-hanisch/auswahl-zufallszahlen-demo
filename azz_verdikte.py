"""Verdikte der App als reine Funktionen: Jedes gibt (Art, Text) zurück; Art ist der Name der Streamlit-Meldung (success, info, warning, error).
Jeder erreichbare Ausgang hat einen eigenen Zweig; die Zahlen im Text kommen aus den Argumenten."""

import math

import azz_constants as C
from azz_format import anteil, ganz, kurz, zahl


def faktor_text(f: float) -> str:
    """Faktor mit zwei Stellen unter 10, mit einer Stelle unter 100, sonst ganzzahlig."""
    if f < 9.995:
        return zahl(f, 2)
    return zahl(f, 1) if f < 99.95 else ganz(f)


def faktor_klasse(f: float) -> str:
    """'spart', 'spart_wenig', 'kaum' oder 'mehr' nach den Schwellen 1,25 / 1,05 / 0,95."""
    if f >= C.SPART:
        return "spart"
    if f > C.SPART_WENIG:
        return "spart_wenig"
    if f >= C.MEHR:
        return "kaum"
    return "mehr"


ART_FUER_KLASSE = {"spart": "success", "spart_wenig": "info", "kaum": "info", "mehr": "warning"}


def klasse_satz(name: str, f: float) -> str:
    """Satzteil zum Faktor (Läufe unabhängig / Läufe gemeinsam)."""
    k = faktor_klasse(f)
    if k == "spart":
        return f"**{name}** spart mit gemeinsamen Zufallszahlen (Faktor {faktor_text(f)})"
    if k == "spart_wenig":
        return f"**{name}** spart mit gemeinsamen Zufallszahlen wenig (Faktor {faktor_text(f)})"
    if k == "kaum":
        return f"Bei **{name}** ändern gemeinsame Zufallszahlen die Läufe kaum (Faktor {faktor_text(f)})"
    return f"**{name}** braucht mit gemeinsamen Zufallszahlen **mehr** Läufe (Faktor {faktor_text(f)})"


# --- Der Lauf oben und die Kernfrage -------------------------------------------------------------------------------------------------------------

def verdikt_lauf(laeufe: int, runden: int, wahl_name: str, ist_beste: bool, abstand: float, gut: bool, delta: float,
                 abgebrochen: bool = False, frisch: bool = False, gleichauf: int = 0):
    """Ein einzelner KN-Lauf. abstand: erwartete Mehrkosten der Gewählten gegenüber der besten (exakt); runden: Läufe der am längsten laufenden Verteilung;
    gleichauf: Zahl der Verteilungen, die am Ende exakt gleichauf lagen (0: nicht der Fall)."""
    if gleichauf and not abgebrochen:
        art, text = verdikt_lauf(laeufe, runden, wahl_name, ist_beste, abstand, gut, delta, False, frisch)
        zufall = (f" Entschieden hat hier der Zufall: {gleichauf} Verteilungen lagen am Ende exakt gleichauf, und alle Grenzen zwischen ihnen waren "
                  "null.")
        return ("info" if art == "success" else art), text + zufall
    quelle = "mit frisch simulierten Schichten" if frisch else "aus dem Vorrat"
    kopf = (f"In diesem Lauf {quelle} wählt KN nach zusammen {ganz(laeufe)} Läufen (bis zu {ganz(runden)} je Verteilung) die Verteilung "
            f"**{wahl_name}**")
    if abgebrochen:
        return "warning", (f"KN wurde nach {ganz(runden)} Läufen je verbliebener Verteilung abgebrochen; gewählt ist das beste Mittel unter den Verbliebenen "
                           f"(**{wahl_name}**).")
    if ist_beste:
        return "success", f"{kopf}: die beste. Ein einzelner Lauf belegt keine Wahrscheinlichkeit."
    if gut:
        return "info", (f"{kopf}. Sie ist nicht die beste, liegt aber {zahl(abstand, 3)} Kosteneinheiten und damit weniger als δ = {kurz(delta)} dahinter "
                        "(gute Wahl).")
    return "warning", f"{kopf}. Sie liegt {zahl(abstand, 3)} Kosteneinheiten hinter der besten, also nicht weniger als δ = {kurz(delta)}."


def verdikt_kern(f: float, laeufe_gem: float, laeufe_unab: float, pcs_gem: float, pcs_unab: float, delta: float, n0: int, M: int):
    """Kernfrage: Was spart die Kopplung bei KN an dieser Einstellung (live gemessen)?"""
    klasse = faktor_klasse(f)
    zahlen = (f"im Mittel {ganz(laeufe_gem)} Läufe mit gemeinsamen und {ganz(laeufe_unab)} mit unabhängigen Läufen "
              f"({M} Wiederholungen, δ = {kurz(delta)}, n0 = {n0}). Das vergleicht den Aufwand, nicht gleiche Güte: PCS gemeinsam {anteil(pcs_gem)}, "
              f"unabhängig {anteil(pcs_unab)}.")
    return ART_FUER_KLASSE[klasse], f"{klasse_satz('KN', f)}: {zahlen}"


# --- Experiment 1 ----------------------------------------------------------------------------------------------------------------------------------

def verdikt_e1(f: float | None, name_a: str, name_b: str):
    """f: (Var A + Var B) / Var(A − B) aus gemeinsam simulierten Schichten; None bei zweimal derselben Verteilung."""
    if name_a == name_b or f is None:
        return "info", f"Zweimal dieselbe Verteilung {name_a}: Die Differenz ist in jeder Schicht 0, es gibt nichts zu vergleichen."
    if f >= C.E1_SPART:
        return "success", f"Die Differenz von {name_a} und {name_b} ist gemeinsam **{faktor_text(f)}-mal** weniger variabel."
    if f >= C.E1_UNTEN:
        return "info", f"Hier ändert die Kopplung wenig ({faktor_text(f)}-fach)."
    return "warning", f"Gemeinsam streut die Differenz **mehr** (Verhältnis unabhängig zu gemeinsam {faktor_text(f)})."


# --- Experiment 2 ----------------------------------------------------------------------------------------------------------------------------------

def verdikt_verfahren(verfahren: str, f: float, pcs_gem: float, pcs_unab: float):
    """Ein Verfahren gegen sich selbst: Läufe unabhängig / gemeinsam."""
    text = f"{klasse_satz(C.VERFAHREN_NAMEN[verfahren], f)}; PCS gemeinsam {anteil(pcs_gem)}, unabhängig {anteil(pcs_unab)}."
    if C.AUSSERHALB[verfahren]:
        text += f" Hinweis: {C.AUSSERHALB[verfahren]}."
    return ART_FUER_KLASSE[faktor_klasse(f)], text


def verdikt_nm_gegen_kn(verfahren: str, laeufe_nm: float, pcs_nm: float, laeufe_kn: float, pcs_kn: float):
    """NM gegen KN, beide mit gemeinsamen Zufallszahlen. Der Aufwand wird verglichen, die PCS wird nicht angeglichen."""
    name = C.VERFAHREN_NAMEN[verfahren]
    v = laeufe_nm / laeufe_kn
    if v >= C.SPART:
        satz = f"{name} braucht gemeinsam das **{faktor_text(v)}-Fache** der Läufe von KN"
    elif v > 1.0 / C.SPART:
        satz = f"{name} und KN brauchen gemeinsam ähnlich viele Läufe (Verhältnis {faktor_text(v)})"
    else:
        satz = f"{name} braucht gemeinsam **weniger** Läufe als KN (Verhältnis {faktor_text(v)})"
    return "info", f"{satz}, ohne angeglichene PCS (KN {anteil(pcs_kn)}, {name} {anteil(pcs_nm)})."


# --- Experiment 3 ----------------------------------------------------------------------------------------------------------------------------------

def verdikt_modus(modus: str, median_rho: float, max_rho: float, kn_faktor: float):
    """median_rho, max_rho: Median und größte der Paarkorrelationen; die Einordnung folgt dem Median (Schwelle KOPPLUNG_MINDEST)."""
    if modus == "unabhaengig":
        return "info", "Unabhängige Läufe: die Vergleichsbasis, keine Kopplung."
    if median_rho < C.KOPPLUNG_MINDEST:
        return "warning", (f"Gleicher Zufalls-Seed, aber kaum Kopplung: Median der Paarkorrelationen {zahl(median_rho, 3)}, die größte eines Paars "
                           f"{zahl(max_rho, 3)}; KN-Faktor {faktor_text(kn_faktor)}.")
    return "success", f"Die Ströme sind gekoppelt (Median {zahl(median_rho, 3)}); KN-Faktor {faktor_text(kn_faktor)}."


def verdikt_modus_rinott(modus: str, f: float):
    if modus == "unabhaengig":
        return "info", f"Rinott zum Vergleich: Faktor {faktor_text(f)} (hier wird unabhängig mit unabhängig verglichen)."
    satz = klasse_satz("Rinott", f)
    if faktor_klasse(f) == "kaum":
        return "info", satz + ". Sein Umfang hängt nur an den Streuungen je Verteilung."
    return ART_FUER_KLASSE[faktor_klasse(f)], satz + "."


# --- Experiment 4 ----------------------------------------------------------------------------------------------------------------------------------

def marke(M: int) -> float:
    """0,95 − 3 Standardfehler eines Anteils von 0,95 aus M Wiederholungen."""
    return C.E5_MARKE - 3.0 * math.sqrt(C.E5_MARKE * (1.0 - C.E5_MARKE) / M)


def verdikt_lage(lage: str, pcs: float, M: int, abstand_beste: float, delta: float):
    """Sphärizitätsfassung (NM-sph) in der gewählten Lage. lage: 'natur' oder 'konstruiert'."""
    if lage == "natur":
        if abstand_beste < delta:
            return "info", (f"Hier ist die PCS nicht zugesagt (die zwei besten liegen {zahl(abstand_beste, 3)} auseinander, weniger als δ = {kurz(delta)}); "
                            f"gemessen für NM-sph: {anteil(pcs)}. Daran lässt sich die Zusage nicht prüfen.")
        return "info", f"Die beste liegt mindestens δ = {kurz(delta)} vorn; NM-sph: PCS {anteil(pcs)}."
    if pcs < marke(M):
        return "warning", f"Die Sphärizitätsfassung verfehlt hier ihre Zusage (PCS {anteil(pcs, 2)} aus {ganz(M)} Wiederholungen); ihre Annahme ist verletzt."
    return "info", ("In dieser Zuordnung ist keine Verfehlung messbar, obwohl die Annahme verletzt ist. Das ist kein Beleg, dass sie gilt. "
                    f"(PCS {anteil(pcs, 2)} aus {ganz(M)} Wiederholungen.)")


def verdikt_lage_andere(zellen: dict):
    """Die vier übrigen Verfahren in der konstruierten Lage. zellen: {verfahren: (pcs, M)}."""
    unter = [v for v, (p, m) in zellen.items() if p < marke(m)]
    mit_zusage = [v for v in unter if v in ("kn", "nm_bonf")]
    if mit_zusage:
        namen = ", ".join(f"{C.VERFAHREN_NAMEN[v]} ({anteil(zellen[v][0], 2)})" for v in mit_zusage)
        return "error", f"Unter der Marke trotz Zusage: nachrechnen. Betroffen: {namen}."
    if unter:
        namen = ", ".join(f"{C.VERFAHREN_NAMEN[v]} ({anteil(zellen[v][0], 2)})" for v in unter)
        return "warning", f"Unter 95 % − 3 SE liegt hier auch {namen}; es setzt unabhängige Varianten voraus."
    liste = ", ".join(f"{C.VERFAHREN_NAMEN[v]} {anteil(p, 1)}" for v, (p, m) in zellen.items())
    return "info", (f"Nicht unter 95 % − 3 SE: {liste}. Für Rinott und NSGS ist das keine Zusage: Sie setzen unabhängige Varianten voraus.")


# --- Experiment 5 ----------------------------------------------------------------------------------------------------------------------------------

def urteil_marke(pcs: float, M: int) -> str:
    """Eine Regel für alle PCS-Verdikte: 'verfehlt', wenn die PCS mehr als 3 Standardfehler unter 95 % liegt (unter `marke(M)`); 'nicht_messbar', wenn sie
    unter 95 % liegt, aber höchstens 3 Standardfehler; sonst 'erfuellt'."""
    if pcs < marke(M):
        return "verfehlt"
    return "nicht_messbar" if pcs < C.E5_MARKE else "erfuellt"


def _abstand_zur_marke(pcs: float, M: int) -> str:
    klar = "deutlich (unter 94 %) und " if pcs < C.E5_KLAR else ""
    return f"{klar}mehr als 3 Standardfehler unter 95 % ({ganz(M)} Wiederholungen)"


def verdikt_e5(verfahren: str, k: int, rho: float, pcs: float, M: int, fest: tuple | None = None):
    """PCS in der synthetischen Faktorlage (beste genau δ vorn). M: Wiederholungen hinter `pcs`. fest: (PCS, M) der vorgerechneten Zelle, wenn `pcs` live
    gerechnet ist; weicht deren Urteil ab, steht es dazu."""
    name = C.VERFAHREN_NAMEN[verfahren]
    wert = anteil(pcs, 2)
    urteil = urteil_marke(pcs, M)
    if urteil == "verfehlt":
        lage = _abstand_zur_marke(pcs, M)
        if rho != 0 and verfahren in ("rinott", "nsgs"):
            art, text = "warning", f"{name} setzt unabhängige Varianten voraus; hier sind sie korreliert, und {name} liegt bei {wert}: {lage}."
        elif rho != 0 and verfahren == "nm_sph" and k > 2:
            art, text = "warning", ("Die Sphärizitätsfassung erlaubt gemeinsame Zufallszahlen, setzt aber gleich variable Paardifferenzen voraus; das gilt hier "
                                    f"nicht, sie liegt bei {wert}: {lage}.")
        else:
            art, text = "error", f"{name} liegt bei {wert}, {lage}: Unter der Marke trotz Zusage: nachrechnen."
    elif urteil == "nicht_messbar":
        art, text = "info", (f"{name}: {wert} liegt unter 95 %, aber höchstens 3 Standardfehler ({ganz(M)} Wiederholungen): Eine Verfehlung ist hier nicht "
                             "messbar.")
    else:
        art, text = "success", f"{name}: Bei dieser Korrelation ist keine Verletzung messbar ({wert}, {ganz(M)} Wiederholungen)."
    if fest is not None and urteil_marke(*fest) != urteil:
        worte = {"verfehlt": "mehr als 3 Standardfehler unter 95 %", "nicht_messbar": "unter 95 %, aber höchstens 3 Standardfehler", "erfuellt": "nicht unter 95 %"}
        text += f" Vorgerechnet mit {ganz(fest[1])} Wiederholungen: {anteil(fest[0], 2)}, {worte[urteil_marke(*fest)]}."
    return art, text
