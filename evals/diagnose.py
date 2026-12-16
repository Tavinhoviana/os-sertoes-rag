import time

from app.rag import get_retriever, page_of
from evals.run_evals import RERANK_DELAY_SECONDS, hit_at_3, load_questions, retrieved_pages


def diagnose(collection: str = "default") -> None:
    retriever = get_retriever(collection, use_rerank=False)

    for q in load_questions():
        if not q["answerable"]:
            continue

        expected = q["expected_pages"]
        candidates = [str(page_of(d)) for d in retriever.invoke(q["question"])]  # top-10
        top3_plain = candidates[:3]
        top3_rerank = retrieved_pages(q["question"], collection, use_rerank=True)

        in_top10 = hit_at_3(candidates, expected)
        plain_ok = hit_at_3(top3_plain, expected)
        rerank_ok = hit_at_3(top3_rerank, expected)

        print(f"#{q['id']} [{q['language']}] expected: {expected}")
        print(f"   top-10 candidates: {candidates}  -> {'contains it' if in_top10 else 'MISSING'}")
        print(f"   without rerank (top-3): {top3_plain}  {'OK' if plain_ok else 'FAIL'}")
        print(f"   with rerank    (top-3): {top3_rerank}  {'OK' if rerank_ok else 'FAIL'}")
        print()
        time.sleep(RERANK_DELAY_SECONDS)


if __name__ == "__main__":
    import sys

    diagnose(sys.argv[1] if len(sys.argv) > 1 else "default")
