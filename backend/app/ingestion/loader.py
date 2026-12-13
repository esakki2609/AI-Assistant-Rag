"""Step 1 of ingestion: read files into LangChain `Document` objects.

A Document is just {page_content: str, metadata: dict}. The metadata travels with
the text through chunking, embedding and storage, which is how we can later say
"this answer came from 02-leave-policy.pdf, page 2".

- PDF  -> one Document per page (so we know the page number for citations)
- MD/TXT -> one Document per file (no pages; we cite the file name)
"""

import logging
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


def load_file(path: Path) -> list[Document]:
    """Load one file. Raises ValueError for unsupported file types."""
    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{extension}' for {path.name}")

    if extension == ".pdf":
        return _load_pdf(path)
    return _load_text(path)


def load_directory(directory: Path) -> list[Document]:
    """Load every supported file in a folder; skip (and log) anything else."""
    documents: list[Document] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue  # skip folders and hidden files like .gitkeep
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            logger.warning("Skipping unsupported file: %s", path.name)
            continue
        documents.extend(load_file(path))
    return documents


def _load_pdf(path: Path) -> list[Document]:
    reader = PdfReader(path)
    pages: list[Document] = []
    # enumerate(..., start=1): humans count pages from 1, not 0
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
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
