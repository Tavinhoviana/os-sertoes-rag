from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_cohere import CohereRerank
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_protocol import Any
from langdetect import DetectorFactory, LangDetectException, detect

from app import config
from app.ingestion import get_vectorstore

DetectorFactory.seed = 0  # makes detection deterministic

LANGUAGE_NAMES = {"en": "English", "pt": "Portuguese", "es": "Spanish", "de": "German"}

NOT_FOUND = "I could not find this information in the document."

SYSTEM_PROMPT = """You are an assistant that answers questions about a document.

Rules:
1. Use ONLY the context below. Do not use outside knowledge.
2. If the context does not contain the answer, reply exactly (untranslated): {not_found}
3. Write your answer in {language}, even if the Context is in a different language.
4. Cite the pages you used in the format [p. N].

Context:
{context}

Question:
{question}"""


def detect_language(text: str) -> str:
    """Return the language name of the question, defaulting to the question's own language."""
    try:
        return LANGUAGE_NAMES.get(detect(text), "the same language as the Question")
    except LangDetectException:
        return "the same language as the Question"


def get_retriever(
    collection_name: str = config.DEFAULT_COLLECTION,
    use_rerank: bool = True,
    top_n: int = config.RERANK_TOP_N,
):
    """Return a retriever: plain similarity search, or search + Cohere rerank."""
    vectorstore = get_vectorstore(collection_name)
    base = vectorstore.as_retriever(search_kwargs={"k": config.RETRIEVER_K})
    if use_rerank:
        reranker = CohereRerank(model=config.COHERE_MODEL, top_n=top_n)
        return ContextualCompressionRetriever(
            base_compressor=reranker, base_retriever=base
        )
    return base


def page_of(doc: Document) -> int | str:
    """Return the page number as printed in the book (PyPDF's index is 0-based)."""
    label = doc.metadata.get("page_label")
    if label:
        return label
    page = doc.metadata.get("page")
    return page + 1 if isinstance(page, int) else "?"


def format_context(docs: list[Document]) -> str:
    """Join chunks into one string, tagging each with its page."""
    # cada trecho deve vir marcado, ex.: "[p. 33] texto do trecho..."
    return "\n\n".join(f"[p. {page_of(d)}] {d.page_content}" for d in docs)


def ask(
    question: str,
    collection_name: str = config.DEFAULT_COLLECTION,
    use_rerank: bool = True,
) -> dict:
    """Return {"answer": str, "sources": [{"page": int, "snippet": str}, ...]}."""
    # 1. config.require_keys()
    # 2. docs = get_retriever(...).invoke(question)
    # 3. prompt | llm | StrOutputParser(), alimentado com context=format_context(docs)
    # 4. monte a lista de sources com a página e os primeiros ~200 caracteres do chunk
    config.require_keys()
    docs = get_retriever(collection_name, use_rerank).invoke(question)

    prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT).partial(
        not_found=NOT_FOUND
    )
    llm = ChatOpenAI(
        model=config.OPENAI_MODEL,
        max_tokens=config.MAX_TOKENS,
        temperature=0,
    )
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke(
        {
            "context": format_context(docs),
            "question": question,
            "language": detect_language(question),
        }
    )

    if answer.strip() == NOT_FOUND:
        return {"answer": answer, "sources": []}

    sources = [{"page": page_of(d), "snippet": d.page_content[:200]} for d in docs]
    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    import sys

    result = ask(" ".join(sys.argv[1:]) or "Quem foi Antônio Conselheiro?")
    print(result["answer"])
    for s in result["sources"]:
        print(f"  p. {s['page']}: {s['snippet']}")
