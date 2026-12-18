from langchain_core.documents import Document

from app.rag import page_of
from evals.run_evals import hit_at_3


def test_page_of_prefers_printed_label():
    doc = Document(page_content="x", metadata={"page": 40, "page_label": "41"})
    assert page_of(doc) == "41"


def test_page_of_converts_zero_based_index():
    doc = Document(page_content="x", metadata={"page": 40})
    assert page_of(doc) == 41


def test_hit_at_3():
    candidates = ["1", "2", "3", "4"]
    expected = ["2", "3"]
    assert hit_at_3(candidates, expected) is True

    expected = ["5"]
    assert hit_at_3(candidates, expected) is False
