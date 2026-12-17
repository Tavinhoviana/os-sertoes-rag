from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config


def load_pdf(pdf_path: Path) -> list[Document]:
    """Load a PDF, one Document per page."""
    return PyPDFLoader(str(pdf_path)).load()


def split_documents(
    pages: list[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[Document]:
    """Split pages into chunks, keeping page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(pages)


def get_vectorstore(collection_name: str = "default") -> Chroma:
    """Open (or create) the persistent Chroma collection."""
    return Chroma(
        collection_name=collection_name,
        embedding_function=OpenAIEmbeddings(model=config.EMBEDDING_MODEL),
        persist_directory=str(config.CHROMA_DIR),
    )


def ingest(
    pdf_path: Path = config.PDF_PATH,
    collection_name: str = "default",
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    clean_headers: bool = False,
) -> int:
    """Index the PDF if the collection is empty. Return the number of chunks."""
    config.require_keys()

    vectorstore = get_vectorstore(collection_name)

    existing = vectorstore._collection.count()
    if existing > 0:
        return existing  # already indexed, skip (no new embeddings)

    pages = load_pdf(pdf_path)
    if clean_headers:
        pages = strip_headers(pages)
    chunks = split_documents(pages, chunk_size, chunk_overlap)
    vectorstore.add_documents(chunks)
    return len(chunks)


HEADERS = {
    "os sertões | euclides da cunha",
    "biblioteca básica brasileira – cultive um livro",
}


def strip_headers(pages: list[Document]) -> list[Document]:
    """Remove the repeated running headers, keeping each page's metadata."""
    cleaned = []
    for page in pages:
        lines = [
            line
            for line in page.page_content.splitlines()
            if line.strip().lower() not in HEADERS
        ]
        cleaned.append(Document(page_content="\n".join(lines), metadata=page.metadata))
    return cleaned


if __name__ == "__main__":
    print(f"Chunks indexed: {ingest()}")
