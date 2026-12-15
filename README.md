# Hybrid RAG Book Search

Upload any English book (`.txt` or `.pdf`) and search it using **Hybrid RAG** — comparing **Keyword Search (Sparse TF-IDF)**, **Meaning-Based Search (Dense Embeddings)**, and **Hybrid Ranking (RRF)** side-by-side, plus AI-generated answers with source citations.

Runs with **no database required**: books and vectors are saved directly in the browser (`IndexedDB`), while a lightweight FastAPI backend handles file parsing, embeddings, and LLM answers.

---

## Features

- **Upload Any English Book (`.txt` / `.pdf`)** — Extracts text (with PDF page numbers) and splits it into small overlapping passages (`180` words per chunk, `35`-word overlap).
- **Instant Demo Mode** — Includes a sample excerpt of *Alice's Adventures in Wonderland* with clickable example questions so anyone can try it right away.
- **Side-by-Side 3-Column Comparison** — View the top 5 matching passages and scores for:
  1. **Sparse Search (Keywords):** Porter Stemmer + Sublinear TF-IDF.
  2. **Dense Search (Meaning):** 384d embeddings (`gemini-embedding-001`) + Cosine Similarity.
  3. **Hybrid Fusion (RRF):** Combines both rankings using Reciprocal Rank Fusion (`k = 60`).
- **Cited AI Answers (RAG)** — Generates a concise answer using only the top 5 Hybrid passages, with inline citations like `[1]`, `[2]`.
- **Use Your Own API Key (Optional)** — Works with Google AI Studio (`gemini-3.5-flash-lite`) by default, or switch to any OpenAI-compatible LLM (OpenAI, Groq, OpenRouter, DeepSeek, Hugging Face, Ollama) via **API Key Settings**. Keys stay in browser `sessionStorage` only.
- **No Database Needed** — Books and embeddings stay saved in browser `IndexedDB` across page reloads. If you add an API key later, existing books automatically get dense embeddings on your next search.

---

## How It Works

```mermaid
flowchart LR
    U[Browser UI<br/>Next.js + Tailwind CSS] -->|"Upload .txt / .pdf"| API[FastAPI Backend<br/>api/index.py]
    API -->|"Split Chunks + Stem Words"| API
    API -->|"Create 384d Embeddings"| GEM[Google AI Studio<br/>gemini-embedding-001]
    API -->|"Save Chunks & Vectors"| IDB[(Browser IndexedDB<br/>lib/storage.ts)]

    U -->|"Search Query"| API
    API -->|"Query Tokens + Vector"| RET[Browser Search Engine<br/>lib/retrieval.ts]
    IDB --> RET
    RET -->|"Sparse + Dense + RRF Results"| U

    U -->|"Top-5 Passages"| API
    API -->|"Chat Completions API"| LLM[LLM<br/>gemini-3.5-flash-lite / Custom]
    LLM -->|"Answer with [1] [2] Citations"| U
```

---

## Search & Scoring Formulas

1. **Chunking & Text Processing (`api/index.py`)**
   - Supports `.txt` and `.pdf` files up to `4 MB` (up to `180` chunks per book).
   - Splits text into `180`-word windows with `35`-word overlap (`step = 145` words).
   - Stems words with a pure-Python Porter Stemmer (`api/porter_stemmer.py`).

2. **Sparse Search — Sublinear TF-IDF (`lib/retrieval.ts`)**
   - Term frequency weight:

     ```math
     \text{tf}(t, d) = 1 + \log_{10}(\text{count}(t, d))
     ```

   - Smoothed inverse document frequency:

     ```math
     \text{idf}(t) = \log_{10}\left(\frac{N + 1}{\text{df}_t + 1}\right) + 1
     ```

   - Term weight and cosine similarity score:

     ```math
     w_{t, d} = \text{tf}(t, d) \times \text{idf}(t)
     ```

     ```math
     \text{Score}_{\text{sparse}}(q, d) = \frac{\sum_{t \in q \cap d} w_{t, q} \cdot w_{t, d}}{\|\mathbf{w}_q\|_2 \cdot \|\mathbf{w}_d\|_2}
     ```

3. **Dense Search — 384d Embeddings (`api/index.py`, `lib/retrieval.ts`)**
   - Embeds chunks in batches of `50` using `gemini-embedding-001` (`outputDimensionality: 384`).
   - Scores passages by cosine similarity (falls back to Sparse-only mode if no API key is set):

     ```math
     \text{Score}_{\text{dense}}(q, d) = \frac{\mathbf{e}_q \cdot \mathbf{e}_d}{\|\mathbf{e}_q\|_2 \cdot \|\mathbf{e}_d\|_2}
     ```

4. **Hybrid Fusion — Reciprocal Rank Fusion (`lib/retrieval.ts`)**
   - Merges Sparse and Dense rankings (1-based ranks) without needing to rescale scores:

     ```math
     \text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{sparse}}(d)} + \frac{1}{k + \text{rank}_{\text{dense}}(d)}, \quad k = 60
     ```

---

## API Endpoints

| Method | Endpoint | What It Does |
|---|---|---|
| `GET` | `/api/health` | Checks API status, active models, and whether server API keys are set. |
| `POST` | `/api/ingest` | Uploads a `.txt` or `.pdf` file and returns chunks, stemmed tokens, and 384d embeddings. |
| `POST` | `/api/ingest-text` | Indexes plain text JSON (`{ title, text }`), used for the Demo Book. |
| `POST` | `/api/embed` | Returns stemmed query tokens and a 384d query vector. |
| `POST` | `/api/embed-chunks` | Adds 384d embeddings to books that were previously indexed in Sparse-only mode. |
| `POST` | `/api/answer` | Generates a cited RAG answer from the top 5 RRF passages using any OpenAI-compatible LLM. |

---

## Project Structure

```text
hybrid-rag-search/
├── api/
│   ├── index.py             # FastAPI backend (parsing, embeddings, RAG answers)
│   └── porter_stemmer.py    # Pure-Python Porter Stemmer (no extra packages)
├── app/
│   ├── globals.css          # Tailwind CSS styles
│   ├── layout.tsx           # App layout and page metadata
│   └── page.tsx             # Main UI (upload, library, search, RAG answer)
├── lib/
│   ├── retrieval.ts         # Browser-side Sparse TF-IDF, Dense Cosine, and RRF
│   ├── sample-books.ts      # Built-in demo book and sample questions
│   ├── storage.ts           # Browser IndexedDB storage helper
│   └── types.ts             # Shared TypeScript types
├── requirements.txt         # Python dependencies
├── vercel.json              # Optional route rewrite (/api/* -> /api/index)
└── package.json             # Next.js, React, and Tailwind dependencies
```

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | Next.js 16, React 19, TypeScript 5, Tailwind CSS 4 |
| **Backend** | FastAPI, Pydantic v2, HTTPX, PyPDF, Pure-Python Porter Stemmer |
| **AI & Embeddings** | Google AI Studio (`gemini-embedding-001` 384d, `gemini-3.5-flash-lite`) + any OpenAI-compatible LLM |
| **Storage** | Browser `IndexedDB` (books & vectors), `sessionStorage` (optional user API key) |
| **Deployment** | Cloud / Serverless Hosting (Next.js Frontend + Python ASGI API) |

---

## Environment Variables

Set these in `.env.local` (for local development) or in your hosting provider's **Environment Variables**:

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | Optional* | — | Google AI Studio key (`AIza...`) for Dense 384d embeddings and Gemini RAG answers. |
| `GEMINI_EMBED_MODEL` | Optional | `gemini-embedding-001` | Embedding model name. |
| `LLM_MODEL` | Optional | `gemini-3.5-flash-lite` | Default LLM model for `/api/answer`. |
| `LLM_BASE_URL` | Optional | `https://generativelanguage.googleapis.com/v1beta/openai` | Default OpenAI-compatible chat API URL. |
| `LLM_API_KEY` | Optional | — | Alternative server-side LLM key if not using `GEMINI_API_KEY`. |

*\*Without `GEMINI_API_KEY`, keyword search (**Sparse TF-IDF**) still works, and users can enter their own key in **API Key Settings**.*

---

## Local Development

```bash
# 1. Install frontend packages
npm install

# 2. Install Python packages
pip install -r requirements.txt

# 3. (Optional) Add your Gemini API key for Dense search & AI answers
echo "GEMINI_API_KEY=AIza..." > .env.local

# 4. Run frontend and backend
npm run dev
uvicorn api.index:app --reload --port 8000
```

---

## Deployment

Deploy to any cloud or serverless platform that supports Next.js and Python (FastAPI/ASGI):

1. Push this repository to your Git provider (e.g., GitHub).
2. Build the Next.js frontend (`npm run build`) and route `/api/*` to `api/index.py`.
3. Add `GEMINI_API_KEY` (and optional `LLM_MODEL` / `LLM_BASE_URL`) in your platform's **Environment Variables**.
4. Deploy and check that `/api/health` returns `"status": "ok"`.

---

## Design Choices & Limits

- **Why Browser Storage (`IndexedDB`) + Client-Side Search?** Serverless backends do not keep files in memory or on disk between requests. Storing chunks in `IndexedDB` and running TF-IDF / cosine similarity in TypeScript avoids database costs and makes search finish in a few milliseconds.
- **File & Chunk Limits:** Files are limited to `4 MB` and `180` chunks per book so embedding stays fast and avoids request timeouts. Image-only scanned PDFs (with no selectable text) are not supported.
- **Lightweight Python Backend:** Running vector math in TypeScript removes the need for `numpy` in `requirements.txt`, keeping the Python backend small and fast to start.
