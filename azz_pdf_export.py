"""PDF der Primäransicht (ein KN-Lauf), mit fpdf2 und den Kernschriften. Zeichen außerhalb von Latin-1 werden ersetzt."""

from fpdf import FPDF

from azz_format import ganz, kurz, zahl

ERSATZ = {"δ": "delta", "σ": "sigma", "α": "alpha", "ρ": "rho", "–": "-", "—": "-", "„": '"', "“": '"', "”": '"', "‚": "'", "‘": "'", "’": "'",
          "€": "EUR", "≤": "<=", "≥": ">=", "→": "->", "…": "...", "⌈": "ceil(", "⌉": ")", "·": "*", "−": "-", "**": ""}


def latin1(text: str) -> str:
    for alt, neu in ERSATZ.items():
        text = text.replace(alt, neu)
    return text.encode("latin-1", "replace").decode("latin-1")


def erstelle_pdf(titel: str, einstellungen: list[tuple[str, str]], lauf, hinweis: str) -> bytes:
    """lauf: azz_evaluation.Lauf."""
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, latin1(titel), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for name, wert in einstellungen:
        pdf.cell(0, 6, latin1(f"{name}: {wert}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 11)
    pdf.multi_cell(0, 6.5, latin1(f"KN wählt {lauf.namen[lauf.wahl]} nach {ganz(lauf.laeufe)} Läufen über alle 15 Verteilungen."), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    breiten = (28, 30, 26)
    pdf.set_font("Helvetica", "B", 9)
    for b, t in zip(breiten, ("Verteilung", "exakte Kosten", "Läufe")):
        pdf.cell(b, 6, latin1(t), border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 9)
    for i, name in enumerate(lauf.namen):
        for b, t in zip(breiten, (name, zahl(float(-lauf.wahr[i]), 3), ganz(lauf.ergebnis.N[0, i]))):
            pdf.cell(b, 5.5, latin1(t), border=1)
        pdf.ln()
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5.5, latin1(f"delta = {kurz(lauf.delta)}, n0 = {lauf.n0}. {hinweis}"))
    return bytes(pdf.output())
