"""Dev-only helper: turn the Markdown sources in data/sample-sources/ into PDFs
in data/documents/, so the demo collection has real multi-page PDFs.

Supports just what our sources use: "# " title, "## " heading, "- " bullets,
plain paragraphs, and "<!-- pagebreak -->" to force a new page (so we control
which content lands on which page, which makes page citations easy to verify).

Run from backend/:  uv run python scripts/build_sample_pdfs.py
"""

from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "data" / "sample-sources"
OUTPUT = ROOT / "data" / "documents"


def build_pdf(source: Path, target: Path) -> int:
    pdf = FPDF(format="A4")
    pdf.set_margins(20, 20, 20)
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    for line in source.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line == "<!-- pagebreak -->":
            pdf.add_page()
        elif line.startswith("# "):
            pdf.set_font("Helvetica", "B", 16)
            pdf.multi_cell(0, 9, line[2:], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(3)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 13)
            pdf.multi_cell(0, 8, line[3:], new_x="LMARGIN", new_y="NEXT")
        elif line.startswith("- "):
            pdf.set_font("Helvetica", "", 11)
            pdf.set_x(pdf.l_margin + 5)
            pdf.multi_cell(0, 6, "- " + line[2:], new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.set_font("Helvetica", "", 11)
            pdf.multi_cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)

    pdf.output(str(target))
    return pdf.page_no()


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for source in sorted(SOURCES.glob("*.md")):
        target = OUTPUT / f"{source.stem}.pdf"
        pages = build_pdf(source, target)
        print(f"{target.name}: {pages} pages")
