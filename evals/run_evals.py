import json
import sys
import time
from pathlib import Path

from app import config
from app.ingestion import get_vectorstore
from app.rag import NOT_FOUND, ask, get_retriever, page_of

QUESTIONS_PATH = Path(__file__).parent / "questions.json"
RESULTS_PATH = Path(__file__).parent / "results.json"
RERANK_DELAY_SECONDS = 6  # trial Cohere key has a low per-minute limit


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def distinct_pages(docs, n: int = 3) -> list[str]:
    """First n distinct pages, in ranking order."""
    pages: list[str] = []
    for d in docs:
        page = str(page_of(d))
        if page not in pages:
            pages.append(page)
        if len(pages) == n:
            break
    return pages


def search(question: str, collection: str, use_rerank: bool) -> list:
    """One retrieval call; rerank asks for 6 so distinct pages have room."""
    return get_retriever(collection, use_rerank, top_n=6).invoke(question)


def hit_at_3(pages: list[str], expected: list[int | str]) -> bool:
    return bool(set(pages) & {str(p) for p in expected})


def evaluate_retrieval(
    questions: list[dict], collection: str, use_rerank: bool
) -> dict[str, float]:
    """Return hit@3 over chunks and over distinct pages, for answerable questions."""
    answerable = [q for q in questions if q["answerable"]]
    chunk_hits = page_hits = 0
    for q in answerable:
        docs = search(q["question"], collection, use_rerank)
        chunk_pages = [str(page_of(d)) for d in docs[:3]]
        chunk_hits += hit_at_3(chunk_pages, q["expected_pages"])
        page_hits += hit_at_3(distinct_pages(docs), q["expected_pages"])
        if use_rerank:
            time.sleep(RERANK_DELAY_SECONDS)
    total = len(answerable)
    return {
        "hit_at_3": chunk_hits / total if total else 0.0,
        "hit_at_3_distinct_pages": page_hits / total if total else 0.0,
    }


def evaluate_refusals(questions: list[dict], collection: str) -> float:
    """Return the share of unanswerable questions answered with NOT_FOUND."""
    unanswerable = [q for q in questions if not q["answerable"]]
    refused = 0
    for q in unanswerable:
        result = ask(q["question"], collection_name=collection)
        refused += result["answer"].strip() == NOT_FOUND
        time.sleep(RERANK_DELAY_SECONDS)
    return refused / len(unanswerable) if unanswerable else 0.0


def save_run(run: dict) -> None:
    """Append one run to results.json (a list of runs)."""
    runs = []
    if RESULTS_PATH.exists():
        existing = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        if isinstance(existing, list):
            runs = existing
    runs.append(run)
    RESULTS_PATH.write_text(
        json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    run_label = sys.argv[1] if len(sys.argv) > 1 else "run"
    collection = sys.argv[2] if len(sys.argv) > 2 else "default"
    chunking = config.COLLECTIONS[collection]

    if get_vectorstore(collection)._collection.count() == 0:
        sys.exit(f"Collection '{collection}' is empty. Index it first.")

    questions = load_questions()

    rows = {}
    for use_rerank in (False, True):
        variant = "with_rerank" if use_rerank else "without_rerank"
        rows[variant] = evaluate_retrieval(questions, collection, use_rerank)

    refusal_rate = evaluate_refusals(questions, collection)

    print(f"{run_label} ({collection})")
    print(f"{'config':<16}{'hit@3':>8}{'distinct':>10}")
    for variant, row in rows.items():
        print(
            f"{variant:<16}{row['hit_at_3']:>8.2f}"
            f"{row['hit_at_3_distinct_pages']:>10.2f}"
        )
    print(f"\nrefusal rate (unanswerable questions): {refusal_rate:.2f}")

    save_run(
        {
            "label": run_label,
            "collection": collection,
            "retrieval": rows,
            "refusal_rate": refusal_rate,
            "refusal_uses_rerank": True,
            "answerable_questions": sum(q["answerable"] for q in questions),
            "unanswerable_questions": sum(not q["answerable"] for q in questions),
            "params": {
                **chunking,
                "retriever_k": config.RETRIEVER_K,
                "rerank_top_n": config.RERANK_TOP_N,
                "cohere_model": config.COHERE_MODEL,
                "openai_model": config.OPENAI_MODEL,
            },
        }
    )
