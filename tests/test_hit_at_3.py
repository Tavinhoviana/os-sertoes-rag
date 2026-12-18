from langchain_core.documents import Document

from app.rag import page_of
from evals.run_evals import hit_at_3


def test_page_of_prefers_printed_label():
    doc = Document(page_content="x", metadata={"page": 40, "page_label": "41"})
    assert page_of(doc) == "41"


def test_page_of_converts_zero_based_index():
    doc = Document(page_content="x", metadata={"page": 40})
    assert page_of(doc) == 41


def test_page_of_without_metadata_returns_placeholder():
    assert page_of(Document(page_content="x", metadata={})) == "?"


def test_hit_at_3_matches_when_any_expected_page_is_retrieved():
    assert hit_at_3(["1", "2", "3"], ["2", "9"]) is True


def test_hit_at_3_misses_when_no_expected_page_is_retrieved():
    assert hit_at_3(["1", "2", "3"], ["5"]) is False


def test_hit_at_3_compares_int_expected_with_str_pages():
    assert hit_at_3(["40", "64", "19"], [40]) is True


def test_hit_at_3_accepts_roman_numeral_pages():
    assert hit_at_3(["xxv", "7"], ["xxv"]) is True
