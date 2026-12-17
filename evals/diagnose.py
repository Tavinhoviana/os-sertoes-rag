import time

from app import config
from app.rag import page_of
from evals.run_evals import (
    RERANK_DELAY_SECONDS,
    distinct_pages,
    hit_at_3,
    load_questions,
    search,
)


def diagnose(collection: str = config.DEFAULT_COLLECTION) -> None:
    for q in load_questions():
        if not q["answerable"]:
            continue

        expected = q["expected_pages"]
        plain = search(q["question"], collection, use_rerank=False)  # 10 candidates
        reranked = search(q["question"], collection, use_rerank=True)

        candidates = [str(page_of(d)) for d in plain]
        top3_plain = [str(page_of(d)) for d in plain[:3]]
        top3_rerank = [str(page_of(d)) for d in reranked[:3]]

        print(f"#{q['id']} [{q['language']}] expected: {expected}")
        print(
            f"   top-10 candidates: {candidates}  -> "
            f"{'contains it' if hit_at_3(candidates, expected) else 'MISSING'}"
        )
        print(
            f"   without rerank (top-3): {top3_plain}  "
            f"{'OK' if hit_at_3(top3_plain, expected) else 'FAIL'}"
        )
        print(
            f"   with rerank    (top-3): {top3_rerank}  "
            f"{'OK' if hit_at_3(top3_rerank, expected) else 'FAIL'}"
        )
        print(f"   distinct pages (rerank): {distinct_pages(reranked)}")
        print()
        time.sleep(RERANK_DELAY_SECONDS)


if __name__ == "__main__":
    import sys

    diagnose(sys.argv[1] if len(sys.argv) > 1 else config.DEFAULT_COLLECTION)
