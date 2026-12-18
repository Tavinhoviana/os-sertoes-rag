from langchain_core.documents import Document

from app.ingestion import strip_headers
from app.rag import detect_language, format_context
from evals.run_evals import distinct_pages


def test_strip_headers_removes_header_but_keeps_page_number():
    page = Document(
        page_content="os sertões | euclides da cunha\n11\ntexto da página",
        metadata={"page": 10},
    )
    cleaned = strip_headers([page])[0]
    assert "euclides da cunha" not in cleaned.page_content
    assert cleaned.page_content.startswith("11")
    assert cleaned.metadata == {"page": 10}


def test_strip_headers_handles_both_alternating_headers():
    odd = Document(page_content="os sertões | euclides da cunha\n1\na", metadata={})
    even = Document(
        page_content="biblioteca básica brasileira – cultive um livro\n2\nb",
        metadata={},
    )
    cleaned = strip_headers([odd, even])
    assert [c.page_content for c in cleaned] == ["1\na", "2\nb"]


def test_distinct_pages_skips_repeats_and_keeps_ranking_order():
    docs = [
        Document(page_content="x", metadata={"page_label": p})
        for p in ["46", "43", "46", "47"]
    ]
    assert distinct_pages(docs, n=3) == ["46", "43", "47"]


def test_format_context_tags_each_chunk_with_its_page():
    docs = [
        Document(page_content="primeiro", metadata={"page_label": "40"}),
        Document(page_content="segundo", metadata={"page_label": "41"}),
    ]
    assert format_context(docs) == "[p. 40] primeiro\n\n[p. 41] segundo"


def test_detect_language_known_and_fallback():
    assert detect_language("How does the author describe the caatinga?") == "English"
    assert (
        detect_language("Como Euclides da Cunha descreve a caatinga?") == "Portuguese"
    )
    assert detect_language("") == "the same language as the Question"
