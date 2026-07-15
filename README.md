# RAG App — PDF Q&A with Claude

Upload PDFs, ask questions, get answers grounded in your documents (with page citations).

## How it works

```
PDF upload → extract text (pdfplumber) → chunk (overlapping windows)
    → embed (local sentence-transformers model) → store in ChromaDB (local, persisted)

Question → embed → retrieve top-k similar chunks from ChromaDB
    → assemble prompt with retrieved context → Claude generates grounded answer
```

Embeddings run **locally** (no extra API key needed) — only the final answer
generation calls the Anthropic API.

## Setup

1. **Install dependencies**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure your API key**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set `ANTHROPIC_API_KEY=sk-ant-...` (get one at https://console.anthropic.com)

3. **Run the server**
   ```bash
   uvicorn main:app --reload
   ```
   Server starts at http://localhost:8000. Interactive docs at http://localhost:8000/docs.

## Usage

**Upload a PDF:**
```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@/path/to/your/document.pdf"
```

**Ask a question:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key findings in this document?"}'
```

Response:
```json
{
  "answer": "The key findings are... [Source: document.pdf, page 3]",
  "sources": [
    {"source": "document.pdf", "page": 3, "relevance_distance": 0.21}
  ]
}
```

**Check status / list indexed documents:**
```bash
curl http://localhost:8000/
```

## Project structure

```
rag_app/
├── main.py              # FastAPI app: /upload and /query endpoints
├── rag/
│   ├── chunking.py       # PDF text extraction + chunking
│   ├── embeddings.py     # Local embedding model wrapper
│   ├── vectorstore.py    # ChromaDB wrapper (add/query)
│   └── llm.py            # Claude prompt assembly + generation
├── data/uploads/         # Uploaded PDFs land here
├── chroma_db/            # Persisted vector index (auto-created)
├── requirements.txt
└── .env.example
```

## Things to tune as you scale this up

- **Chunk size/overlap** (`.env`): smaller chunks = more precise retrieval but
  less context per chunk. 800–1200 chars with 150–250 overlap is a reasonable start.
- **top_k**: how many chunks get sent to Claude per question. More = better recall,
  higher cost/latency, and risk of diluting the prompt with irrelevant context.
- **Embedding model**: `all-MiniLM-L6-v2` is fast and free but not the strongest.
  For better retrieval quality, swap in a larger local model or a hosted embeddings
  API (e.g. Voyage AI, which Anthropic recommends for RAG).
- **Chunking strategy**: this splits by fixed character windows per page. For
  documents with clear structure (headings, sections), semantic/structure-aware
  chunking usually retrieves better.
- **Reranking**: for larger corpora, retrieve more candidates (e.g. top 20) then
  rerank with a cross-encoder before sending the final top 5 to Claude.
- **Evaluation**: build a small set of test questions with known correct answers/
  sources, and track retrieval accuracy (did the right chunk get retrieved?) and
  answer quality as you tune the above.
