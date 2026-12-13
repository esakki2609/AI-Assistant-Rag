from langchain_core.documents import Document

from app.ingestion.chunker import split_documents, title_from_filename

# ~1,500 characters of numbered sentences, so the text must be split into several chunks.
LONG_TEXT = " ".join(f"Sentence number {i} explains a leave rule." for i in range(40))


def _page(text: str, page: int = 2) -> Document:
    return Document(page_content=text, metadata={"source": "02-leave-policy.pdf", "page": page})


def test_title_from_filename():
    assert title_from_filename("02-leave-policy.pdf") == "Leave Policy"
    assert title_from_filename("04-approval-matrix.md") == "Approval Matrix"


def test_chunks_respect_size_limit():
    chunks = split_documents([_page(LONG_TEXT)], chunk_size=300, chunk_overlap=50)

    assert len(chunks) > 1
    for chunk in chunks:
        body = chunk.page_content.split("\n", 1)[1]  # remove the title line we prefixed
        assert len(body) <= 300


def test_metadata_is_kept_and_enriched():
    chunks = split_documents([_page(LONG_TEXT, page=2)], chunk_size=300, chunk_overlap=50)

    for i, chunk in enumerate(chunks):
        assert chunk.metadata["source"] == "02-leave-policy.pdf"
        assert chunk.metadata["page"] == 2  # page survives splitting -> citations work
        assert chunk.metadata["title"] == "Leave Policy"
        assert chunk.metadata["chunk_index"] == i


def test_each_chunk_starts_with_document_title():
    chunks = split_documents([_page(LONG_TEXT)], chunk_size=300, chunk_overlap=50)

    assert all(c.page_content.startswith("Leave Policy\n") for c in chunks)


def test_neighbouring_chunks_overlap():
    chunks = split_documents([_page(LONG_TEXT)], chunk_size=300, chunk_overlap=80)
    first = chunks[0].page_content
    second = chunks[1].page_content.split("\n", 1)[1]

    # The second chunk begins with text that also appears at the end of the first one.
    assert second[:30] in first


PDF_PAGE = """ETech - Leave Policy
Intro paragraph about leave.
6. Maternity and Paternity Leave
- Maternity Leave: 26 weeks of paid leave.
- Paternity Leave: 10 working days.
8. Contact
Contact HR at extension 2100."""


def test_pdf_page_is_split_into_one_chunk_per_section():
    doc = Document(
        page_content=PDF_PAGE,
        metadata={"source": "02-leave-policy.pdf", "file_type": "pdf", "page": 3},
    )

    chunks = split_documents([doc], chunk_size=800, chunk_overlap=150)

    assert [c.metadata.get("section") for c in chunks] == [
        None,  # intro text before the first heading
        "6. Maternity and Paternity Leave",
        "8. Contact",
    ]
    # The heading moves into the header, and its content stays together in one chunk.
    assert chunks[2].page_content == "Leave Policy > 8. Contact\nContact HR at extension 2100."
    assert all(c.metadata["page"] == 3 for c in chunks)


def test_markdown_is_split_at_headings():
    text = (
        "# ETech - Approval Matrix\nIntro.\n\n"
        "## Leave Approvals\n| a | b |\n\n"
        "## Escalation\nAfter 3 days."
    )
    doc = Document(
        page_content=text, metadata={"source": "04-approval-matrix.md", "file_type": "md"}
    )

    chunks = split_documents([doc], chunk_size=800, chunk_overlap=150)

    assert [c.metadata["section"] for c in chunks] == [
        "ETech - Approval Matrix",
        "Leave Approvals",
        "Escalation",
    ]
