# Research PDF RAG Assistant

Ask questions over your own PDFs using Retrieval-Augmented Generation with FastAPI, Streamlit, Chroma, Hugging Face embeddings, and an open-source LLM served through Hugging Face Router.

This is a compact full-stack RAG project: PDFs are ingested into a local vector database, the backend retrieves relevant chunks, the LLM answers from retrieved context, and the Streamlit UI displays the answer with source snippets.

## Architecture

```text
PDFs
  -> PyPDFLoader
  -> RecursiveCharacterTextSplitter
  -> all-MiniLM-L6-v2 embeddings
  -> local Chroma vector database
  -> top-k retrieval
  -> grounded prompt construction
  -> Qwen/Qwen2.5-7B-Instruct via Hugging Face Router
  -> FastAPI /api/v1/chat
  -> Streamlit chat UI
```

Key files:

- `scripts/ingest_data.py` loads PDFs from `data/raw/`, chunks text, embeds chunks, and persists Chroma data to `data/chroma_db/`.
- `src/rag/vector_store.py` loads the persisted Chroma database and exposes the retriever.
- `src/rag/chain.py` builds the RAG prompt, invokes the LLM, and returns source citations from retrieved chunks.
- `src/rag/llm.py` configures the Hugging Face Router-compatible chat client.
- `src/api/main.py` and `src/api/routes.py` expose the FastAPI application and `/api/v1/chat`.
- `app.py` provides the Streamlit chat frontend.

## Setup

Use Python 3.10+.

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set:

```bash
HUGGINGFACEHUB_API_TOKEN=hf_your_token_here
```

Optional `.env` settings:

```bash
HF_MODEL_ID=Qwen/Qwen2.5-7B-Instruct
HUGGINGFACE_ROUTER_URL=https://router.huggingface.co/v1
DOCBOT_API_URL=http://127.0.0.1:8000/api/v1/chat
DOCBOT_DATA_PATH=./data/raw
DOCBOT_CHROMA_PATH=./data/chroma_db
DOCBOT_EMBEDDING_MODEL=all-MiniLM-L6-v2
```

## Ingest PDFs

Copy PDFs into `data/raw/`, then build the vector database:

```bash
./.venv/bin/python scripts/ingest_data.py
```

The generated Chroma database is stored locally under `data/chroma_db/` and is intentionally ignored by Git.

## Run Locally

Start the FastAPI backend:

```bash
./.venv/bin/python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

Start the Streamlit frontend in another terminal:

```bash
./.venv/bin/streamlit run app.py
```

Open `http://localhost:8501`.

API docs are available at `http://127.0.0.1:8000/docs`.

## API Example

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"Summarize the key topics in these documents."}'
```

Response shape:

```json
{
  "answer": "The documents cover ...",
  "sources": [
    {
      "source": "example.pdf",
      "page": 3,
      "snippet": "Retrieved text used as grounding context..."
    }
  ]
}
```

## Docker

Create `.env` first, then run:

```bash
docker compose up --build
```

Compose runs:

- API on `http://localhost:8000`
- Streamlit on `http://localhost:8501`

The frontend uses `DOCBOT_API_URL=http://api:8000/api/v1/chat` inside Compose so it can reach the backend container by service name.

## Tests

Run the focused unit tests:

```bash
./.venv/bin/pytest -q
```

The current tests cover source formatting/deduplication and the API response contract with the RAG call mocked.

## Security Notes

- Do not commit `.env`, API tokens, private PDFs, or generated Chroma files.
- `.dockerignore` excludes local secrets, virtual environments, private PDFs, and vector database files from Docker build context.
- If any real API key was committed before cleanup, rotate it before publishing the repository.

## Current Limitations

- No document upload UI yet; PDFs must be copied into `data/raw/` and ingested from the CLI.
- Source citations are based on retrieved chunks, not model-generated footnotes.
- There is no RAG quality evaluation set yet.
- Dependencies are not pinned to exact versions.
- Chroma persistence is local-only and intended for a developer/demo workflow.

## Demo Ideas

- Add a screenshot of the Streamlit chat answering a question with source snippets open.
- Add a screenshot of `/docs` showing the FastAPI schema.
- Include one small public-domain sample PDF or link to a document users can download for reproduction.
