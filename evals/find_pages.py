import sys

from app import config
from app.ingestion import load_pdf
from app.rag import page_of

term = " ".join(sys.argv[1:]).lower()
for doc in load_pdf(config.PDF_PATH):
    if term in doc.page_content.lower():
        print(page_of(doc))
