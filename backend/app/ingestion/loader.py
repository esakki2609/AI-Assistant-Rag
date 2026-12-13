"""Step 1 of ingestion: read files into LangChain `Document` objects.

A Document is just {page_content: str, metadata: dict}. The metadata travels with
the text through chunking, embedding and storage, which is how we can later say
"this answer came from 02-leave-policy.pdf, page 2".

- PDF  -> one Document per page (so we know the page number for citations)
- MD/TXT -> one Document per file (no pages; we cite the file name)
"""

import logging
import re
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}

# A numbered section heading like "6. Maternity and Paternity Leave":
# number + dot, starts with a capital letter, short, and has no full stop.
NUMBERED_HEADING = re.compile(r"^\d+\.\s+[A-Z][^.]{0,70}$")
# A line that clearly starts a new block: a bullet "- " or a numbered item "3. "
BLOCK_START = re.compile(r"^(- |\d+\.\s)")
SENTENCE_END = (".", ":", "!", "?")


def unwrap_pdf_lines(text: str, first_line_is_title: bool = False) -> str:
    """Join lines that a PDF broke only because the line ran out of width.

    pypdf returns *visual* lines: "...once during\\nemployment." We join a line onto
    the previous one unless the previous line is a heading or ends a sentence, or the
    line itself starts a new bullet/numbered item. After this, every line break is a
    real boundary, so the chunker never starts a chunk in the middle of a sentence.
    """
    merged: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if merged:
            previous = merged[-1]
            previous_is_heading = bool(NUMBERED_HEADING.match(previous)) or (
                first_line_is_title and len(merged) == 1
            )
            is_continuation = (
                not previous_is_heading
                and not previous.endswith(SENTENCE_END)
                and not BLOCK_START.match(line)
            )
            if is_continuation:
                merged[-1] = f"{previous} {line}"
                continue
        merged.append(line)
    return "\n".join(merged)


def load_file(path: Path) -> list[Document]:
    """Load one file. Raises ValueError for unsupported file types."""
    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{extension}' for {path.name}")

    if extension == ".pdf":
        return _load_pdf(path)
    return _load_text(path)


def list_supported_files(directory: Path) -> list[Path]:
    """Supported files in a folder, sorted; skips (and logs) anything else."""
    files: list[Path] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue  # skip folders and hidden files like .gitkeep
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            logger.warning("Skipping unsupported file: %s", path.name)
            continue
        files.append(path)
    return files


def load_directory(directory: Path) -> list[Document]:
    """Load every supported file in a folder."""
    documents: list[Document] = []
    for path in list_supported_files(directory):
        documents.extend(load_file(path))
    return documents


def _load_pdf(path: Path) -> list[Document]:
    reader = PdfReader(path)
    pages: list[Document] = []
    # enumerate(..., start=1): humans count pages from 1, not 0
    for page_number, page in enumerate(reader.pages, start=1):
        # Page 1 starts with the document title, which is a heading too.
        text = unwrap_pdf_lines(page.extract_text() or "", first_line_is_title=page_number == 1)
        if not text:
            # Usually a scanned image page: there is no text to extract without OCR.
            logger.warning("No text on %s page %d (scanned image?)", path.name, page_number)
            continue
        pages.append(
            Document(
                page_content=text,
                metadata={"source": path.name, "file_type": "pdf", "page": page_number},
            )
        )
    return pages


def _load_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        logger.warning("Empty file skipped: %s", path.name)
        return []
    file_type = path.suffix.lower().lstrip(".")
    # No "page" key: Chroma metadata cannot store None, so we leave it out instead.
    return [Document(page_content=text, metadata={"source": path.name, "file_type": file_type})]
