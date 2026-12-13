"""Dev helper: load + chunk the documents and print the chunks to the console.

Run from backend/:
    uv run python -m scripts.preview_chunks                # all chunks
    uv run python -m scripts.preview_chunks leave          # only files whose name contains "leave"
    uv run python -m scripts.preview_chunks leave --size 400 --overlap 80   # try other settings
"""

import argparse
from pathlib import Path

from app.core.config import get_settings
from app.ingestion.chunker import split_documents
from app.ingestion.loader import load_directory

settings = get_settings()

parser = argparse.ArgumentParser(description="Preview document chunks")
parser.add_argument("filter", nargs="?", default="", help="part of a file name, e.g. 'leave'")
parser.add_argument("--size", type=int, default=settings.chunk_size)
parser.add_argument("--overlap", type=int, default=settings.chunk_overlap)
args = parser.parse_args()

documents_dir = Path(__file__).resolve().parents[2] / "data" / "documents"
documents = load_directory(documents_dir)
chunks = split_documents(documents, chunk_size=args.size, chunk_overlap=args.overlap)
chunks = [c for c in chunks if args.filter.lower() in c.metadata["source"].lower()]

for c in chunks:
    m = c.metadata
    print("=" * 80)
    print(
        f"{m['source']} | page {m.get('page', '-')} | chunk #{m['chunk_index']} | "
        f"{len(c.page_content)} chars"
    )
    print("-" * 80)
    print(c.page_content)

print("=" * 80)
print(f"{len(chunks)} chunks shown (size={args.size}, overlap={args.overlap})")
