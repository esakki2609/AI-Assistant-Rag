from pathlib import Path

import pytest
from fpdf import FPDF

from app.ingestion.loader import load_directory, load_file, unwrap_pdf_lines


# tmp_path is a pytest "fixture": a fresh empty temp folder for each test,
# so tests never depend on (or change) our real documents.
def _make_pdf(path: Path, pages: list[str]) -> None:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        pdf.cell(text=text)
    pdf.output(str(path))


def test_pdf_gives_one_document_per_page_with_page_numbers(tmp_path):
    pdf_path = tmp_path / "policy.pdf"
    _make_pdf(pdf_path, ["First page text", "Second page text"])

    docs = load_file(pdf_path)

    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert "Second page text" in docs[1].page_content
    assert docs[0].metadata["source"] == "policy.pdf"


def test_markdown_gives_one_document_without_page(tmp_path):
    md_path = tmp_path / "matrix.md"
    md_path.write_text("# Approval Matrix\nManager approves.", encoding="utf-8")

    docs = load_file(md_path)

    assert len(docs) == 1
    assert docs[0].metadata == {"source": "matrix.md", "file_type": "md"}


def test_unsupported_file_type_is_rejected(tmp_path):
    bad = tmp_path / "data.xlsx"
    bad.write_bytes(b"not supported")

    with pytest.raises(ValueError, match="Unsupported file type"):
        load_file(bad)


def test_directory_skips_hidden_unsupported_and_empty_files(tmp_path):
    (tmp_path / ".gitkeep").write_text("")
    (tmp_path / "notes.xlsx").write_bytes(b"x")
    (tmp_path / "empty.txt").write_text("   ")
    (tmp_path / "good.txt").write_text("Real content", encoding="utf-8")

    docs = load_directory(tmp_path)

    assert [d.metadata["source"] for d in docs] == ["good.txt"]


def test_unwrap_pdf_lines_joins_wrapped_sentences_but_keeps_structure():
    raw = (
        "ETech - Leave Policy\n"
        "This policy applies to\n"
        "all employees.\n"
        "7. Other Leave\n"
        "- Marriage Leave: 3 days, once during\n"
        "employment.\n"
        "- Bereavement Leave: 5 days."
    )

    assert unwrap_pdf_lines(raw, first_line_is_title=True).splitlines() == [
        "ETech - Leave Policy",  # title is not merged with the next line
        "This policy applies to all employees.",  # wrapped sentence joined
        "7. Other Leave",  # heading kept on its own line
        "- Marriage Leave: 3 days, once during employment.",
        "- Bereavement Leave: 5 days.",
    ]
