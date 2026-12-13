"""Score the assistant against a fixed set of questions with known answers (evals/eval_set.json).

Why: "I tried a few questions" is not evidence. A fixed set lets us measure, and re-run
after every change (chunk size, top_k, prompt, model) to see if quality went up or down.

Run from backend/:
    python -m scripts.evaluate --retrieval-only   # fast, no LLM calls: is the right document found?
    python -m scripts.evaluate                    # full: also checks the answers (slow)

Checks per question:
- retrieval: every expected document is in the retrieved chunks
- facts:     the answer contains each expected fact (simple keyword match, case-insensitive)
- cited:     the answer cites at least one expected document
- not-found: out-of-scope questions get the "couldn't find" answer instead of a guess
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from app.core.config import get_settings
from app.generation.answer import LLMUnavailableError, _relevant_chunks, search_queries
from app.rag import build_rag_service

EVAL_DIR = Path(__file__).resolve().parents[1] / "evals"


def has_all_facts(answer: str, must_include: list[list[str]]) -> bool:
    # Each inner list = one fact, written a few acceptable ways ("2 weeks" / "two weeks").
    text = answer.lower()
    return all(any(option.lower() in text for option in fact) for fact in must_include)


def check_retrieval(case: dict, rag, min_score: float) -> dict:
    queries = search_queries(case["question"], case.get("history"))
    chunks = _relevant_chunks(
        queries, rag.collection, rag.embeddings, rag.settings.top_k, None, None
    )
    relevant = [c for c in chunks if c.score >= min_score]
    found_sources = {c.source for c in relevant}
    best = round(chunks[0].score, 3) if chunks else None
    if case.get("expect_not_found"):
        # Informational only: the threshold catches clearly off-topic questions; the prompt
        # rule catches on-topic-sounding ones (e.g. "work from home") that pass it.
        return {"retrieval": not relevant, "best_score": best}
    return {
        "retrieval": set(case["expected_sources"]) <= found_sources,
        "best_score": best,
        "retrieved": sorted(found_sources),
    }


def check_answer(case: dict, rag) -> dict:
    started = time.perf_counter()
    try:
        result = rag.answer(case["question"], history=case.get("history"))
    except LLMUnavailableError as error:
        return {"passed": False, "error": str(error)}
    seconds = round(time.perf_counter() - started, 1)

    if case.get("expect_not_found"):
        checks = {"not_found": not result.found}
    else:
        cited = {c.source for c in result.citations}
        checks = {
            "found": result.found,
            "facts": has_all_facts(result.answer, case["must_include"]),
            "cited": bool(cited & set(case["expected_sources"])),
        }
    return {"passed": all(checks.values()), **checks, "seconds": seconds, "answer": result.answer}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true", help="skip LLM calls")
    parser.add_argument("--only", help="run a single case by id")
    parser.add_argument("--delay", type=float, default=4, help="seconds between LLM calls")
    args = parser.parse_args()

    settings = get_settings()
    rag = build_rag_service(settings)
    cases = json.loads((EVAL_DIR / "eval_set.json").read_text(encoding="utf-8"))
    if args.only:
        cases = [c for c in cases if c["id"] == args.only]

    results = []
    for i, case in enumerate(cases):
        row = {"id": case["id"], "type": case.get("type", "single-document")}
        row |= check_retrieval(case, rag, settings.min_relevance_score)
        if not args.retrieval_only:
            if i:
                time.sleep(args.delay)  # stay under the free tier's requests-per-minute limit
            row |= check_answer(case, rag)
        results.append(row)

        mark = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
        if case.get("expect_not_found"):
            # Not a pass/fail: shows WHICH layer rejected it (threshold or prompt rule).
            stage = "threshold" if row["retrieval"] else "prompt   "
            line = f"{case['id']:<32} caught by {stage}  (best {row['best_score']})"
        else:
            line = (
                f"{case['id']:<32} retrieval {mark(row['retrieval'])}  (best {row['best_score']})"
            )
        if not args.retrieval_only:
            line += f"   answer {mark(row['passed'])}  {row.get('seconds', '-')}s"
        print(line)
        if not args.retrieval_only and not row["passed"]:
            print(f"    -> {row.get('error') or row['answer']}")

    answerable = [r for r in results if r["type"] != "not-found"]
    print(
        f"\nRetrieval hit rate: {sum(r['retrieval'] for r in answerable)}/{len(answerable)}"
        " answerable questions found all expected documents"
    )
    if not args.retrieval_only:
        print(f"Answers passed:     {sum(r['passed'] for r in results)}/{len(results)}")
        out = EVAL_DIR / "last_results.json"
        out.write_text(
            json.dumps(
                {
                    "run_at": datetime.now().isoformat(timespec="seconds"),
                    "model": settings.llm_model,
                    "top_k": settings.top_k,
                    "min_relevance_score": settings.min_relevance_score,
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved details to {out.relative_to(EVAL_DIR.parent)}")


if __name__ == "__main__":
    main()
