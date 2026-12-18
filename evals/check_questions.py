import json
from pathlib import Path

from app import config
from app.ingestion import load_pdf
from app.rag import page_of

pages = {str(page_of(d)): d.page_content for d in load_pdf(config.PDF_PATH)}
for q in json.loads(Path("evals/questions.json").read_text(encoding="utf-8")):
    print(f"\n#{q['id']} {q['question']}")
    for p in q["expected_pages"]:
        print(f"  p. {p}: {pages.get(str(p), 'PAGE NOT FOUND')[:150]!r}")
