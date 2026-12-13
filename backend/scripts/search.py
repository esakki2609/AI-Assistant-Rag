"""Search the indexed chunks by meaning (a preview of Phase 3 retrieval).

Run from backend/ (with the venv active):
    python -m scripts.search "How many sick leaves do I get?"
"""

import sys

from app.core.config import get_settings
from app.embeddings import get_embeddings
from app.vectorstore import get_client, get_collection

question = " ".join(sys.argv[1:]) or "How many sick leaves do I get?"
settings = get_settings()
collection = get_collection(get_client(settings), settings)

# The question is embedded with the SAME model as the chunks (as a query).
query_vector = get_embeddings(settings).embed_query(question)
results = collection.query(query_embeddings=[query_vector], n_results=3)

print(f"Question: {question}\n")
# Chroma returns lists-of-lists (one list per query); we sent one query, so take [0].
for rank, (text, meta, distance) in enumerate(
    zip(results["documents"][0], results["metadatas"][0], results["distances"][0], strict=True),
    start=1,
):
    # Cosine distance: 0 = same meaning, higher = less related. Similarity = 1 - distance.
    print(f"#{rank}  similarity={1 - distance:.3f}  {meta['source']}  page={meta.get('page', '-')}")
    print("    " + text.replace("\n", "\n    ")[:400])
    print()
