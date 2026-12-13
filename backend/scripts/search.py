"""Search the indexed chunks by meaning, using the app's retriever.

Run from backend/ (with the venv active):
    python -m scripts.search "How many sick leaves do I get?"
    python -m scripts.search "hotel limit" --source 03-travel-and-expense-policy.pdf
"""

import argparse

from app.core.config import get_settings
from app.embeddings import get_embeddings
from app.retrieval.retriever import retrieve
from app.vectorstore import get_client, get_collection

parser = argparse.ArgumentParser(description="Search the documents")
parser.add_argument("question", nargs="+")
parser.add_argument("--source", action="append", help="limit to this file (repeatable)")
parser.add_argument("--top-k", type=int, default=None)
args = parser.parse_args()

settings = get_settings()
question = " ".join(args.question)
results = retrieve(
    question,
    collection=get_collection(get_client(settings), settings),
    embeddings=get_embeddings(settings),
    top_k=args.top_k or settings.top_k,
    sources=args.source,
)

print(f"Question: {question}\n")
for rank, chunk in enumerate(results, start=1):
    page = chunk.page if chunk.page is not None else "-"
    print(f"#{rank}  score={chunk.score:.3f}  {chunk.source}  page={page}  {chunk.section or ''}")
    print("    " + chunk.text.replace("\n", "\n    ")[:300])
    print()
