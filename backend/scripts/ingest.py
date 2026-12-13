"""Index the documents into Chroma.

Run from backend/ (with the venv active):   python -m scripts.ingest
"""

import logging

from app.core.config import get_settings
from app.embeddings import get_embeddings
from app.ingestion.pipeline import ingest_directory
from app.vectorstore import get_client, get_collection

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

settings = get_settings()
collection = get_collection(get_client(settings), settings)
summary = ingest_directory(settings, collection, get_embeddings(settings))

print(f"\nIndexed {sum(summary.values())} chunks from {len(summary)} files")
print(f"Collection '{collection.name}' now holds {collection.count()} chunks")
