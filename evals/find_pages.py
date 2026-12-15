import sys

from app import config
from app.ingestion import load_pdf
from app.rag import page_of

term = " ".join(sys.argv[1:]).lower()
for doc in load_pdf(config.PDF_PATH):
    text = doc.page_content
    i = text.lower().find(term)
    if i != -1:
        start = max(0, i - 80)
        snippet = " ".join(text[start : i + 120].split())
        print(f"p. {page_of(doc)}: ...{snippet}...")
