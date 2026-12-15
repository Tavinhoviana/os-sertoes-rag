import json
import time
import sys
from pathlib import Path

from app import config
from app.rag import NOT_FOUND, ask, get_retriever, page_of

from app.ingestion import get_vectorstore

QUESTIONS_PATH = Path(__file__).parent / "questions.json"
RESULTS_PATH = Path(__file__).parent / "results.json"
RERANK_DELAY_SECONDS = 6  # trial Cohere key has a low per-minute limit


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def retrieved_pages(question: str, collection: str, use_rerank: bool) -> list[str]:
    """Pages of the top-3 chunks, as strings."""
    docs = get_retriever(collection, use_rerank).invoke(question)
    return [str(page_of(d)) for d in docs[:3]]


def hit_at_3(pages: list[str], expected: list[int]) -> bool:
    return bool(set(pages) & {str(p) for p in expected})


def evaluate_retrieval(questions: list[dict], collection: str, use_rerank: bool) -> float:
    """Return hit@3 over the answerable questions."""
    answerable = [q for q in questions if q["answerable"]]
    hits = 0
    for q in answerable:
        pages = retrieved_pages(q["question"], collection, use_rerank)
        hits += hit_at_3(pages, q["expected_pages"])
        if use_rerank:
            time.sleep(RERANK_DELAY_SECONDS)
    return hits / len(answerable) if answerable else 0.0


def evaluate_refusals(questions: list[dict], collection: str) -> float:
    """Return the share of unanswerable questions answered with NOT_FOUND."""
    unanswerable = [q for q in questions if not q["answerable"]]
    refused = 0
    for q in unanswerable:
        result = ask(q["question"], collection_name=collection)
        refused += result["answer"].strip() == NOT_FOUND
        time.sleep(RERANK_DELAY_SECONDS)
    return refused / len(unanswerable) if unanswerable else 0.0

if __name__ == "__main__":
    questions = load_questions()
    collection = "default"

    rows = {}
    for use_rerank in (False, True):
        label = "with_rerank" if use_rerank else "without_rerank"
        rows[label] = {"hit_at_3": evaluate_retrieval(questions, collection, use_rerank)}

    refusal_rate = evaluate_refusals(questions, collection)

    print(f"{'config':<16}{'hit@3':>8}")
    for label, row in rows.items():
        print(f"{label:<16}{row['hit_at_3']:>8.2f}")
    print(f"\nrefusal rate (unanswerable questions): {refusal_rate:.2f}")

    results = {
        "collection": collection,
        "retrieval": rows,
        "refusal_rate": refusal_rate,
        "refusal_uses_rerank": True,
        "answerable_questions": sum(q["answerable"] for q in questions),
        "unanswerable_questions": sum(not q["answerable"] for q in questions),
        "params": {
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "retriever_k": config.RETRIEVER_K,
            "rerank_top_n": config.RERANK_TOP_N,
            "cohere_model": config.COHERE_MODEL,
            "openai_model": config.OPENAI_MODEL,
        },
    }
    RESULTS_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

def save_run(run: dict) -> None:
    """Append one run to results.json (a list of runs)."""
    runs = []
    if RESULTS_PATH.exists():
        existing = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        if isinstance(existing, list):  # old single-run format is discarded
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
        rows[variant] = {"hit_at_3": evaluate_retrieval(questions, collection, use_rerank)}

    refusal_rate = evaluate_refusals(questions, collection)

    print(f"{run_label} ({collection})")
    print(f"{'config':<16}{'hit@3':>8}")
    for variant, row in rows.items():
        print(f"{variant:<16}{row['hit_at_3']:>8.2f}")
    print(f"\nrefusal rate (unanswerable questions): {refusal_rate:.2f}")

    save_run({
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
    })