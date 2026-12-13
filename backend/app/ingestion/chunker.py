"""Step 2 of ingestion: split loaded Documents into chunks, one SECTION per chunk.

Why chunk at all? We search for the few pieces of text most similar to the question.
A whole page mixes several topics, so its embedding is "blurry"; a chunk about one
topic matches a question much more precisely, and sends less noise to the LLM.

Why by section? Policy documents are organised by topic: one section ("6. Maternity
and Paternity Leave") is one complete answer. Only a section longer than chunk_size
is split further, with the recursive splitter and overlap.
"""

import re
from collections import defaultdict
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Markdown heading: "# Title", "## Section"
MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+\S.*$", re.MULTILINE)
# PDF/TXT heading (formatting is lost, so we rely on numbering): "6. Maternity Leave"
NUMBERED_HEADING = re.compile(r"^\d+\.\s+[A-Z][^.\n]{0,70}$", re.MULTILINE)

# Fallback for long sections: try the most natural boundary first.
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def title_from_filename(filename: str) -> str:
    """'02-leave-policy.pdf' -> 'Leave Policy'."""
    stem = Path(filename).stem
    stem = re.sub(r"^\d+[-_]", "", stem)  # drop the "02-" ordering prefix
    return stem.replace("-", " ").replace("_", " ").title()


def split_sections(text: str, file_type: str) -> list[tuple[str | None, str]]:
    """Split text at headings. Returns (heading, body) pairs; heading is None for
    any text that comes before the first heading (e.g. an intro paragraph)."""
    pattern = MARKDOWN_HEADING if file_type == "md" else NUMBERED_HEADING
    starts = [match.start() for match in pattern.finditer(text)]
    if not starts or starts[0] != 0:
        starts.insert(0, 0)  # keep the text before the first heading too

    sections: list[tuple[str | None, str]] = []
    for start, end in zip(starts, starts[1:] + [len(text)], strict=True):
        block = text[start:end].strip()
        first_line, _, rest = block.partition("\n")
        if pattern.match(first_line):
            heading, body = first_line.lstrip("#").strip(), rest.strip()
        else:
            heading, body = None, block
        if body:  # a heading with no text under it carries no information
            sections.append((heading, body))
    return sections


def split_documents(
    documents: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
    )
    chunks: list[Document] = []
    next_index: dict[str, int] = defaultdict(int)  # chunk counter per source file

    for document in documents:
        source = document.metadata["source"]
        title = title_from_filename(source)
        sections = split_sections(document.page_content, document.metadata.get("file_type", ""))

        for heading, body in sections:
            # Short section -> one chunk. Long section -> split with overlap.
            pieces = [body] if len(body) <= chunk_size else splitter.split_text(body)

            # "Contextual header": a piece saying "apply 2 weeks in advance" doesn't say
            # WHAT to apply for. "Leave Policy > 3. How to Apply for Leave" makes every
            # chunk self-explanatory, for both the embedding (search) and the LLM.
            header = f"{title} > {heading}" if heading else title

            for piece in pieces:
                metadata = {**document.metadata, "title": title}  # keeps source + page
                if heading:
                    metadata["section"] = heading
                # Position of the chunk inside its file. Later used to build a stable ID.
                metadata["chunk_index"] = next_index[source]
                next_index[source] += 1
                chunks.append(Document(page_content=f"{header}\n{piece}", metadata=metadata))

    return chunks
