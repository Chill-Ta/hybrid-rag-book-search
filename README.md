# Hybrid RAG Book Search

Upload any English book (`.txt` or `.pdf`) and run **chunk-level Hybrid RAG** comparing **Sparse Retrieval (Porter Stemmer + Sublinear TF-IDF)**, **Dense Semantic Retrieval (`all-MiniLM-L6-v2` 384d Cosine Similarity)**, and **Reciprocal Rank Fusion (RRF, $k=60$)** — plus optional grounded LLM answer generation with inline citations.

Designed for **Zero-Database Serverless Deployment** on Vercel:
- **Stateless FastAPI backend** (`api/index.py`) handles `.txt`/`.pdf` parsing (`pypdf`), overlapping word chunking, Porter stemming (`api/porter_stemmer.py`), batched HuggingFace embeddings, and grounded RAG answer generation.
- **Browser IndexedDB persistence** (`lib/storage.ts`) stores indexed books and chunk embeddings locally in the user's browser across reloads.
- **Client-side Hybrid Retrieval Engine** (`lib/retrieval.ts`) executes Sublinear TF-IDF, 384d Cosine Similarity, and RRF in milliseconds with zero database cost.
- **Built-in Demo Book** (*Alice's Adventures in Wonderland* excerpt) for one-click testing.

## Project Structure

```text
hybrid-rag-search/
├── api/
│   ├── index.py             # FastAPI backend (Vercel Python Runtime)
│   └── porter_stemmer.py    # Pure-Python Porter Stemmer (zero dependencies)
├── app/
│   ├── globals.css
│   ├── layout.tsx
│   └── page.tsx             # Next.js + Tailwind CSS UI
├── lib/
│   ├── retrieval.ts         # Sparse TF-IDF, Dense Cosine, and RRF engine
│   ├── sample-books.ts      # Built-in demo book for instant testing
│   ├── storage.ts           # IndexedDB persistence layer
│   └── types.ts             # Shared TypeScript interfaces
├── requirements.txt         # Python dependencies for Vercel
└── vercel.json              # Route /api/* to FastAPI
```

## Environment Variables

Set in `.env.local` (for local dev) or Vercel Project Settings:

- `GEMINI_API_KEY` *(optional for Sparse-only; required for Dense 384d embeddings & Gemini RAG answers)* — Google AI Studio API key (`AIza...`).
- `GEMINI_EMBED_MODEL` *(optional)* — Defaults to `gemini-embedding-001` (384d).
- `LLM_MODEL` *(optional)* — Defaults to `gemini-3.5-flash-lite`.

## Local Development

```bash
# Install frontend dependencies
npm install

# Install Python dependencies
pip install -r requirements.txt

# Run Next.js dev server
npm run dev
```

## Deploy to Vercel

1. Push this repository to GitHub.
2. Import the repository on [Vercel](https://vercel.com/new).
3. Add `GEMINI_API_KEY` in **Settings → Environment Variables**.
4. Deploy — `/api/*` automatically routes to `api/index.py` via `vercel.json`.
