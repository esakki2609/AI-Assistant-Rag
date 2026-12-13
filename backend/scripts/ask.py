"""Ask a question end to end (retrieve -> prompt -> LLM) from the console.

Run from backend/ (with the venv active):
    python -m scripts.ask "I want 7 days of earned leave. When do I apply and who approves?"
"""

import sys
import time

from app.core.config import get_settings
from app.embeddings import get_embeddings
from app.generation.answer import answer_question
from app.generation.llm import get_chat_model
from app.vectorstore import get_client, get_collection

question = " ".join(sys.argv[1:]) or "How many casual leaves do I get per year?"
settings = get_settings()

started = time.perf_counter()
result = answer_question(
    question,
    collection=get_collection(get_client(settings), settings),
    embeddings=get_embeddings(settings),
    llm=get_chat_model(settings),
    top_k=settings.top_k,
)
seconds = time.perf_counter() - started

print(f"Question: {question}\n")
print(f"Answer ({seconds:.1f}s, {settings.llm_provider}/{settings.llm_model}):\n{result.answer}\n")
print("Sources cited:")
for c in result.citations:
    page = f", page {c.page}" if c.page is not None else ""
    print(f"  [{c.number}] {c.source}{page} - {c.section or ''}")
