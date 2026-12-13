"""Index the documents into Chroma (only new or changed files).

Run from backend/ (with the venv active):
    python -m scripts.ingest            # incremental: skips unchanged files
    python -m scripts.ingest --force    # re-index everything
"""

import argparse
import logging

from app.core.config import get_settings
from app.embeddings import get_embeddings
from app.ingestion.pipeline import ingest_directory
from app.vectorstore import get_client, get_collection

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # hide one log line per API call

parser = argparse.ArgumentParser(description="Index documents into Chroma")
parser.add_argument("--force", action="store_true", help="re-index every file")
args = parser.parse_args()

settings = get_settings()
collection = get_collection(get_client(settings), settings)
report = ingest_directory(settings, collection, get_embeddings(settings), force=args.force)

print(f"\nIndexed : {len(report.indexed)} files ({sum(report.indexed.values())} chunks)")
print(f"Skipped : {len(report.skipped)} unchanged files")
print(f"Removed : {len(report.removed)} deleted files")
print(f"Collection '{collection.name}' now holds {collection.count()} chunks")
