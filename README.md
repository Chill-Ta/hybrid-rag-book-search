# Hybrid RAG Book Search

A **Zero-Database Hybrid Retrieval-Augmented Generation (RAG)** web application that lets users upload any English book (`.txt` or `.pdf`) and compare **Sparse Lexical Matching**, **Dense Semantic Search**, and **Reciprocal Rank Fusion (RRF)** side-by-side — with grounded LLM answer generation and inline source citations.

Built for **serverless deployment on Vercel** (Next.js 16 + FastAPI Python Runtime) with browser-side `IndexedDB` persistence and sub-millisecond client-side retrieval.

---

## Key Features

- **Upload Any English Book (`.txt` / `.pdf`)** — Parses plain text and multi-page PDFs (via `pypdf`, preserving page numbers) into overlapping passages (`180` words per chunk, `35`-word overlap).
- **Demo Mode** — Includes a built-in excerpt of *Alice's Adventures in Wonderland* with suggested queries so visitors can test immediately without uploading a file.
- **3-Column Retrieval Comparison** — Inspect top-5 passages and scores simultaneously across:
  1. **Sparse Retrieval**: Pure-Python Porter Stemmer + Cosine-Normalized Sublinear TF-IDF.
  2. **Dense Retrieval**: 384-dimensional semantic embeddings (`gemini-embedding-001`) + Cosine Similarity.
  3. **Hybrid Fusion (RRF)**: Reciprocal Rank Fusion (`k = 60`) combining lexical precision with semantic recall.
- **Grounded RAG Answer Generation** — Synthesizes concise answers strictly from the top-5 RRF passages with inline `[1]`, `[2]` citations using `gemini-3.5-flash-lite` by default.
- **Bring Your Own LLM Key (Provider-Agnostic)** — Supports Google AI Studio (`AIza...`) out of the box for both embeddings and RAG answers, or any OpenAI-compatible `/chat/completions` provider (OpenAI, Groq, OpenRouter, DeepSeek, Hugging Face, Ollama) with automatic prefix detection and `sessionStorage`-only key handling.
- **Zero-Database Serverless Persistence** — Indexed books, stemmed tokens, and 384d embeddings are stored in the browser's `IndexedDB`, surviving page reloads with zero database cost and automatic dense-embedding backfill when an API key is added later.

---

## System Architecture

```mermaid
flowchart LR
    U[User Browser<br/>Next.js 16 + Tailwind CSS] -->|"POST /api/ingest (.txt/.pdf)"| API[FastAPI Serverless<br/>api/index.py]
    API -->|"Chunking + Porter Stemmer"| API
    API -->|"Batch Embed (384d)"| GEM[Google AI Studio<br/>gemini-embedding-001]
    API -->|"Chunks + Tokens + 384d Vectors"| IDB[(Browser IndexedDB<br/>lib/storage.ts)]

    U -->|"POST /api/embed (query)"| API
    API -->|"Stemmed Tokens + Query Vector"| RET[Client Retrieval Engine<br/>lib/retrieval.ts]
    IDB --> RET
    RET -->|"Sparse TF-IDF + Dense Cosine + RRF"| U

    U -->|"POST /api/answer (Top-5 RRF)"| API
    API -->|"OpenAI-Compatible Chat API"| LLM[LLM Provider<br/>gemini-3.5-flash-lite / Custom]
    LLM -->|"Cited RAG Answer"| U
```

---

## Retrieval Pipeline & Scoring

1. **Text Ingestion & Chunking (`api/index.py`)**
   - Extracts text from `.txt` or `.pdf` (up to `4 MB`, capped at `180` chunks per book to stay well within Vercel serverless payload and timeout budgets).
   - Splits into `180`-word sliding windows with `35`-word overlap (`step = 145` words).
   - Tokenizes and stems each chunk with a zero-dependency pure-Python Porter Stemmer (`api/porter_stemmer.py`).

2. **Sparse Retrieval — Sublinear TF-IDF (`lib/retrieval.ts`)**
   - Sublinear term frequency weight:

     $$
     \text{tf}(t, d) = 1 + \log_{10}(\text{count}(t, d))
     $$

   - Smoothed inverse document frequency:

     $$
     \text{idf}(t) = \log_{10}\left(\frac{N + 1}{\text{df}_t + 1}\right) + 1
     $$

   - Term weight and L2-normalized cosine similarity score:

     $$
     w_{t, d} = \text{tf}(t, d) \times \text{idf}(t)
     $$

     $$
     \text{Score}_{\text{sparse}}(q, d) = \frac{\sum_{t \in q \cap d} w_{t, q} \cdot w_{t, d}}{\|\mathbf{w}_q\|_2 \cdot \|\mathbf{w}_d\|_2}
     $$

3. **Dense Retrieval — 384d Semantic Embeddings (`api/index.py`, `lib/retrieval.ts`)**
   - Chunks are embedded in batches of `50` via `gemini-embedding-001` with `outputDimensionality: 384` (Matryoshka truncation for compact browser storage).
   - Ranked by cosine similarity against the query embedding (falls back gracefully to Sparse-only mode if no API key is configured):

     $$
     \text{Score}_{\text{dense}}(q, d) = \frac{\mathbf{e}_q \cdot \mathbf{e}_d}{\|\mathbf{e}_q\|_2 \cdot \|\mathbf{e}_d\|_2}
     $$

4. **Hybrid Fusion — Reciprocal Rank Fusion (`lib/retrieval.ts`)**
   - Combines sparse and dense rankings (1-based ranks) without requiring score calibration:

     $$
     \text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{sparse}}(d)} + \frac{1}{k + \text{rank}_{\text{dense}}(d)}, \quad k = 60
     $$

---

## API Endpoints

All `/api/*` routes are rewritten to `api/index.py` via `vercel.json`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Returns server status, active embedding/LLM model names, and whether server-side keys are configured. |
| `POST` | `/api/ingest` | Accepts multipart `.txt` or `.pdf` upload (`X-Gemini-Key` optional header); returns chunks, stemmed tokens, and 384d embeddings. |
| `POST` | `/api/ingest-text` | Ingests raw text JSON (`{ title, text }`); used by the one-click Demo Book loader. |
| `POST` | `/api/embed` | Returns Porter-stemmed query tokens and 384d query embedding. |
| `POST` | `/api/embed-chunks` | Backfills 384d embeddings for previously Sparse-indexed books once an API key becomes available. |
| `POST` | `/api/answer` | Generates a grounded RAG answer with inline `[1]`, `[2]` citations from the top-5 RRF chunks via any OpenAI-compatible LLM endpoint. |

---

## Project Structure

```text
hybrid-rag-search/
├── api/
│   ├── index.py             # Stateless FastAPI backend (Vercel Python Runtime)
│   └── porter_stemmer.py    # Pure-Python Porter Stemmer (zero dependencies)
├── app/
│   ├── globals.css          # Tailwind CSS v4 entry
│   ├── layout.tsx           # Root layout & metadata
│   └── page.tsx             # Interactive Upload, Library, Hybrid Search & RAG UI
├── lib/
│   ├── retrieval.ts         # Client-side Sparse TF-IDF, Dense Cosine, and RRF engine
│   ├── sample-books.ts      # Built-in demo book excerpt & suggested queries
│   ├── storage.ts           # Browser IndexedDB persistence wrapper
│   └── types.ts             # Shared TypeScript interfaces
├── requirements.txt         # Minimal Python deps (fastapi, httpx, pydantic, pypdf, python-multipart)
├── vercel.json              # Route /api/* -> /api/index
└── package.json             # Next.js 16 + React 19 + Tailwind CSS 4
```

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | Next.js 16 (App Router, Turbopack), React 19, TypeScript 5, Tailwind CSS 4 |
| **Backend** | FastAPI, Pydantic v2, HTTPX (async), PyPDF, Pure-Python Porter Stemmer |
| **AI / Embeddings** | Google AI Studio (`gemini-embedding-001` 384d, `gemini-3.5-flash-lite`) + OpenAI-compatible LLM support |
| **Storage** | Browser `IndexedDB` (books & embeddings), `sessionStorage` (optional BYOK API key) |
| **Deployment** | Cloud / Serverless Hosting (Next.js Frontend + Python ASGI API) |

---

## Environment Variables

Configure in `.env.local` (local dev) or **Vercel → Project Settings → Environment Variables**:

| Variable | Required | Default | Description |
|---|---|---|---|
| `GEMINI_API_KEY` | Optional* | — | Google AI Studio API key (`AIza...`). Enables Dense 384d embeddings and Gemini RAG answers for all visitors. |
| `GEMINI_EMBED_MODEL` | Optional | `gemini-embedding-001` | Gemini embedding model name. |
| `LLM_MODEL` | Optional | `gemini-3.5-flash-lite` | Default LLM model name for `/api/answer`. |
| `LLM_BASE_URL` | Optional | `https://generativelanguage.googleapis.com/v1beta/openai` | Default OpenAI-compatible chat completions base URL. |
| `LLM_API_KEY` | Optional | — | Fallback server-side LLM API key if not using `GEMINI_API_KEY`. |

*\*Without `GEMINI_API_KEY`, the app still runs in **Sparse TF-IDF mode**, and users can optionally supply their own API key in the UI's **API Key Settings** panel.*

---

## Local Development

```bash
# 1. Install frontend dependencies
npm install

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Create .env.local (optional, for Dense embeddings & RAG answers)
echo "GEMINI_API_KEY=AIza..." > .env.local

# 4. Run both Next.js and FastAPI together via Vercel CLI
npx vercel dev
```

*(Alternatively, run `npm run dev` for the frontend alone, and `uvicorn api.index:app --reload --port 8000` for the FastAPI backend.)*

---

## Deployment

This project can be deployed to any cloud or serverless platform that supports Next.js and Python (FastAPI/ASGI):

1. Push the repository to your Git provider (e.g., GitHub).
2. Configure the hosting platform to build the Next.js frontend (`npm run build`) and serve `api/index.py` under `/api/*`.
3. Set `GEMINI_API_KEY` (and optional `LLM_MODEL` / `LLM_BASE_URL`) in your platform's **Environment Variables**.
4. Deploy and verify `/api/health` returns `"status": "ok"`.

---

## Engineering Trade-offs & Limitations

- **Why Client-Side Retrieval + `IndexedDB`?** Vercel Serverless Functions are stateless with an ephemeral filesystem and a ~4.5 MB request body limit. Moving chunk storage to `IndexedDB` and vector/TF-IDF scoring to TypeScript eliminates database costs, prevents cold-start state loss, and keeps search latency under a few milliseconds.
- **Chunk & File Limits**: Uploads are capped at `4 MB` and `180` chunks per book to avoid serverless timeouts when batch-embedding long novels. Scanned image-only PDFs (without embedded text) are rejected with a clear error message.
- **No `numpy` on Vercel**: Keeping vector similarity in TypeScript removes `numpy` from `requirements.txt`, significantly shrinking the Python serverless bundle and cold-start time.
