# os-sertoes-rag

![CI](https://github.com/Tavinhoviana/os-sertoes-rag/actions/workflows/ci.yml/badge.svg)

A question-answering service over a long PDF (here, *Os Sertões* by Euclides da Cunha, in Portuguese). You ask a question in Portuguese or English, and it answers in the language of the question, **citing the pages it used**. If the document does not contain the answer, it says so instead of making one up.

The part I care most about is not the pipeline itself but the **evaluation**: a hand-checked question set, a retrieval metric, and a record of every experiment I ran, including the ones that did not help.

## How it works

```mermaid
flowchart LR
    A[PDF] --> B[Strip running headers]
    B --> C[Split into chunks]
    C --> D[OpenAI embeddings]
    D --> E[(Chroma)]
    Q[Question] --> F[Top-10 similarity search]
    E --> F
    F --> G[Cohere rerank, top-3]
    G --> H[gpt-4o-mini, temperature 0]
    H --> R[Answer with page citations]
```

- **Ingestion** (`app/ingestion.py`): loads the PDF page by page, optionally removes the repeated page headers, splits into chunks and indexes them in Chroma. Indexing is skipped when a collection already has data, so re-running it costs nothing.
- **Retrieval and answer** (`app/rag.py`): similarity search (k=10), optional Cohere `rerank-v3.5` (top 3), then a prompt that forces the model to use only the retrieved context.
- **API** (`app/main.py`): FastAPI service with `POST /ask` and `GET /health`.
- **Evaluation** (`evals/`): question set, metrics, per-question diagnosis and a run history in `evals/results.json`.

## Example

`POST /ask` with `{"question": "Como é descrita a caatanduva?"}` returns an answer in Portuguese with the cited pages, for example:

> A caatanduva é descrita como um "mato doente" da etimologia indígena, caracterizada como uma mata enfezada e dura [...] [p. 47, p. 623].

The response also carries a `sources` list with the page and a snippet of each retrieved chunk. A question outside the book (for example, "Qual é a capital da França?") returns `I could not find this information in the document.` with an empty `sources` list.

## Results

I evaluated retrieval with **Hit@3**: for each answerable question, does at least one of the top-3 retrieved pages match the page(s) where the answer is? The question set has 16 questions:

- 13 answerable (10 in Portuguese, 3 in English), each pointing to one specific passage whose page I checked by reading it.
- 3 unanswerable (answer not in the book), used to test refusals.

| Collection | Chunking | Chunks | Hit@3, no rerank | Hit@3, with rerank |
|---|---|---|---|---|
| `default` | 4000 / 20 | 658 | 0.54 (7/13) | 0.77 (10/13) |
| `chunk1000` | 1000 / 150 | 1638 | 0.46 (6/13) | 0.77 (10/13) |
| `chunk4000_clean` | 4000 / 20, headers stripped | 658 | 0.62 (8/13) | **0.85 (11/13)** |

Refusal rate (unanswerable questions answered with the fixed "not found" sentence): 3/3 in every configuration.

### What I tested

- **Reranking helps.** It is the most consistent gain: 7 → 10 of 13 on the baseline, 6 → 10 on small chunks, 8 → 11 on the cleaned collection. It never made a question worse in the per-question diagnosis.
- **Removing the running headers helps a little.** Every page starts with a repeated line ("os sertões | euclides da cunha" or "biblioteca básica brasileira – cultive um livro"), which ends up inside almost every chunk's embedding. Without rerank, stripping it gained 3 questions (#1, #3, #11) and lost 2 (#2, #10), a net of +1. With rerank the net is also +1 (#12). **That is one question on a 13-question set, so treat it as a signal, not a proof.**
- **Smaller chunks did not help.** 1000-character chunks scored the same with rerank and slightly lower without it.
- **Counting distinct pages instead of chunks changed nothing.** I suspected small chunks were filling the top 3 with the same page, so I also computed Hit@3 over distinct pages. The numbers are identical in every run.
- **A larger candidate pool did not help.** Retrieving 20 candidates instead of 10 gave the same scores. This was a manual check and is not recorded in `results.json`.

### A failure I could not fix

Two questions ask about the same passage, in Portuguese and in English: the circumstances in which the author says he wrote the book (the "nota preliminar", page 3). **No configuration retrieved page 3.** The question uses words like "circunstâncias" and "escrito", while the page says "raros intervalos de folga de uma carreira fatigante", and the edition's preface (which talks *about* the note) competes with it. That is a vocabulary gap that neither smaller chunks nor reranking closes, because the page never reaches the candidate list. It also means the practical ceiling on this question set is 11/13 (0.85), and the best configuration reaches it.

### Caveats on the evaluation

- 13 answerable questions is a small sample: one question is about 7.7 points. The English questions repeat three of the Portuguese passages, so there are 10 distinct passages, and the failure above counts twice.
- I corrected the answer key once, transparently: the question about the Vaza-Barris river was too generic (many pages describe the river), so I made it specific to the passage on page 231. I did not widen the expected pages to make a score go up.
- Without rerank, distinct pages come from the 10 similarity candidates; with rerank, from the 6 the reranker returns. The definitions differ slightly between the two variants.
- The refusal test uses three easy out-of-book questions. It shows the guard works, not that it is infallible.

## Design decisions

- **The answer language is decided in code**, not by the model. Left to itself, the model answered English questions in Portuguese because the context was Portuguese, so the question's language is detected with `langdetect` and passed into the prompt.
- **The "not found" sentence is a fixed English string** (`NOT_FOUND`), so the code can detect a refusal reliably and return no sources.
- **Printed page numbers.** PyPDF counts pages from 0 and the edition has roman-numeral front matter, so citations use the page label when it exists and `index + 1` otherwise.
- **One source of truth for each collection's chunking** (`COLLECTIONS` in `app/config.py`), used by both indexing and evaluation, so the numbers in `results.json` always match how the collection was built.

## Run it

You need Python 3.13, an OpenAI API key and a Cohere API key (a trial key works, with a low rate limit). The PDF is **not** included: put your own copy at `data/os-sertoes.pdf`. The 1902 text is in the public domain, but the introduction and notes of a modern edition may not be.

```bash
git clone https://github.com/Tavinhoviana/os-sertoes-rag.git
cd os-sertoes-rag
python -m venv .venv
# activate the environment, then:
python -m pip install -r requirements.txt
cp .env.example .env   # fill in OPENAI_API_KEY and COHERE_API_KEY
```

Index the best collection (this calls the embeddings API once):

```bash
python -c "from app import config; from app.ingestion import ingest; print(ingest(collection_name='chunk4000_clean', **config.COLLECTIONS['chunk4000_clean']))"
```

Start the API and open <http://127.0.0.1:8000/docs>:

```bash
python -m uvicorn app.main:app
```

### Docker

```bash
docker compose build
docker compose run --rm api python -c "from app import config; from app.ingestion import ingest; c = config.COLLECTIONS['chunk4000_clean']; print(ingest(collection_name='chunk4000_clean', **c))"
docker compose up
```

The API is then at <http://127.0.0.1:8080/docs>. The Chroma index lives in a Docker volume, so it survives `docker compose down` (do not use `down -v`, which deletes it).

> **Windows note:** keep the project outside folders synced by OneDrive. In my setup, Docker failed with `archive/tar: unknown file mode` while the project was inside a synced Desktop folder, and Chroma had trouble loading its index there too.

### Evaluation and tests

```bash
python -m evals.run_evals <label> <collection>   # appends a run to evals/results.json
python -m evals.diagnose <collection>            # per-question view of what was retrieved
python -m pytest -q                              # unit tests, no API keys needed
```

Evaluation calls the OpenAI and Cohere APIs, and sleeps between rerank calls to respect the trial key's rate limit. A full run takes a few minutes.

## Limitations

- The API has no authentication or rate limiting and spends your API credits on every question. Run it locally; do not expose it to the internet.
- `sources` lists every retrieved chunk, not only the ones the model actually cited.
- Retrieval is dense-only. The failure above suggests a keyword or hybrid search could recover passages whose wording differs from the question; I have not tested that.
- The evaluation set is small and covers one book.
