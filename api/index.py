import asyncio
import io
import os
import re
import uuid
from typing import Any

import httpx
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel
from pypdf import PdfReader

try:
    from .porter_stemmer import PorterStemmer
except ImportError:
    from porter_stemmer import PorterStemmer

app = FastAPI(title="Hybrid RAG Book Search API")

ALPHANUM = re.compile(r"[^a-zA-Z0-9]")
WHITESPACE = re.compile(r"\s+")
STEMMER = PorterStemmer()

HF_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
HF_EMBED_URL = (
    f"https://router.huggingface.co/hf-inference/models/{HF_EMBED_MODEL}/pipeline/feature-extraction"
)
DEFAULT_LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://router.huggingface.co/v1")
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
HF_FALLBACK_MODELS = [
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
]

MAX_FILE_BYTES = 4 * 1024 * 1024  # 4 MB (Vercel serverless payload safe limit)
CHUNK_WORDS = 180
CHUNK_OVERLAP = 35
MAX_CHUNKS = 180
EMBED_BATCH_SIZE = 32


class EmbedRequest(BaseModel):
    query: str


class IngestTextRequest(BaseModel):
    title: str
    text: str


class ContextChunk(BaseModel):
    book_title: str
    chunk_index: int
    page: int | None = None
    text: str


class AnswerRequest(BaseModel):
    query: str
    contexts: list[ContextChunk]
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None


def tokenize_and_stem(text: str) -> list[str]:
    cleaned = (ALPHANUM.sub("", w) for w in text.lower().split())
    return [STEMMER.stem(w) for w in cleaned if len(w) > 1]


def chunk_pages(pages: list[tuple[int | None, str]]) -> list[dict[str, Any]]:
    """Split extracted text into overlapping word chunks while tracking page numbers."""
    chunks: list[dict[str, Any]] = []
    step = max(1, CHUNK_WORDS - CHUNK_OVERLAP)

    for page_num, raw_text in pages:
        clean = WHITESPACE.sub(" ", raw_text).strip()
        if not clean:
            continue
        words = clean.split(" ")
        start = 0
        while start < len(words):
            segment = " ".join(words[start : start + CHUNK_WORDS]).strip()
            if len(segment.split(" ")) >= 20 or not chunks:
                chunks.append(
                    {
                        "chunk_index": len(chunks) + 1,
                        "page": page_num,
                        "text": segment,
                        "tokens": tokenize_and_stem(segment),
                    }
                )
                if len(chunks) >= MAX_CHUNKS:
                    return chunks
            if start + CHUNK_WORDS >= len(words):
                break
            start += step

    return chunks


def extract_pages(filename: str, content: bytes) -> list[tuple[int | None, str]]:
    lower = filename.lower()
    if lower.endswith(".txt"):
        text = content.decode("utf-8", errors="ignore")
        return [(None, text)]
    if lower.endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(content))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to read PDF: {exc}") from exc
        pages: list[tuple[int | None, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            extracted = page.extract_text() or ""
            if extracted.strip():
                pages.append((idx, extracted))
        if not pages:
            raise HTTPException(
                status_code=400,
                detail="No selectable text found in PDF. Scanned image PDFs are not supported.",
            )
        return pages
    raise HTTPException(status_code=400, detail="Only .txt and .pdf files are supported.")


async def fetch_embeddings(
    texts: list[str], hf_token_override: str | None = None
) -> tuple[list[list[float]] | None, str | None]:
    """Fetch 384d embeddings from HuggingFace in batches. Returns (embeddings, warning)."""
    hf_token = (hf_token_override or "").strip() or os.getenv("HF_TOKEN")
    if not hf_token:
        return None, "HF_TOKEN not set — running in Sparse TF-IDF mode."

    headers = {"Authorization": f"Bearer {hf_token}"}
    all_vectors: list[list[float]] = []

    async with httpx.AsyncClient(timeout=30.0) as client:
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[i : i + EMBED_BATCH_SIZE]
            resp = await client.post(HF_EMBED_URL, headers=headers, json={"inputs": batch})
            if resp.status_code != 200:
                return None, f"Embedding API unavailable ({resp.status_code}) — using Sparse mode."
            data = resp.json()
            if not isinstance(data, list) or not data:
                return None, "Unexpected embedding API response — using Sparse mode."
            if isinstance(data[0], (int, float)):
                all_vectors.append([round(float(x), 5) for x in data])
            else:
                for vec in data:
                    all_vectors.append([round(float(x), 5) for x in vec])
            if i + EMBED_BATCH_SIZE < len(texts):
                await asyncio.sleep(0.05)

    return all_vectors, None


async def build_book_payload(
    title: str,
    pages: list[tuple[int | None, str]],
    hf_token_override: str | None = None,
) -> dict[str, Any]:
    chunks = chunk_pages(pages)
    if not chunks:
        raise HTTPException(status_code=400, detail="Could not extract enough text from this book.")

    total_words = sum(len(text.split()) for _, text in pages)
    vectors, warning = await fetch_embeddings([c["text"] for c in chunks], hf_token_override)

    for idx, chunk in enumerate(chunks):
        chunk["embedding"] = vectors[idx] if vectors else None

    return {
        "id": str(uuid.uuid4()),
        "title": title,
        "total_words": total_words,
        "chunk_count": len(chunks),
        "truncated": len(chunks) >= MAX_CHUNKS,
        "dense_ready": vectors is not None,
        "warning": warning,
        "chunks": chunks,
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "dense_configured": bool(os.getenv("HF_TOKEN")),
        "llm_configured": bool(os.getenv("LLM_API_KEY") or os.getenv("HF_TOKEN")),
        "embedding_model": HF_EMBED_MODEL,
        "llm_model": DEFAULT_LLM_MODEL,
    }


@app.post("/api/ingest")
async def ingest_file(
    file: UploadFile = File(...),
    x_hf_token: str | None = Header(default=None),
):
    filename = file.filename or "untitled.txt"
    content = await file.read()
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 4 MB).")

    pages = extract_pages(filename, content)
    title = re.sub(r"\.(txt|pdf)$", "", filename, flags=re.IGNORECASE).strip() or "Untitled Book"
    return await build_book_payload(title, pages, x_hf_token)


@app.post("/api/ingest-text")
async def ingest_text(
    req: IngestTextRequest,
    x_hf_token: str | None = Header(default=None),
):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Book text cannot be empty.")
    return await build_book_payload(
        req.title.strip() or "Sample Book", [(None, req.text)], x_hf_token
    )


@app.post("/api/embed")
async def embed_query(
    req: EmbedRequest,
    x_hf_token: str | None = Header(default=None),
):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    tokens = tokenize_and_stem(query)
    vectors, warning = await fetch_embeddings([query], x_hf_token)
    return {
        "query": query,
        "tokens": tokens,
        "embedding": vectors[0] if vectors else None,
        "dense_ready": vectors is not None,
        "warning": warning,
    }


def infer_llm_defaults(api_key: str) -> tuple[str, str]:
    """Auto-detect default OpenAI-compatible base_url & model from common API key prefixes."""
    if api_key.startswith("AIza"):
        return "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash"
    if api_key.startswith("sk-or-"):
        return "https://openrouter.ai/api/v1", "openai/gpt-4o-mini"
    if api_key.startswith("gsk_"):
        return "https://api.groq.com/openai/v1", "llama-3.1-8b-instant"
    if api_key.startswith("sk-"):
        return "https://api.openai.com/v1", "gpt-4o-mini"
    return DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL


@app.post("/api/answer")
async def generate_answer(req: AnswerRequest):
    if not req.contexts:
        raise HTTPException(status_code=400, detail="No retrieved chunks provided.")

    api_key = (req.api_key or "").strip() or os.getenv("LLM_API_KEY") or os.getenv("HF_TOKEN")
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="Missing LLM API key. Enter your API key in LLM API Settings or configure LLM_API_KEY / HF_TOKEN on the server.",
        )

    inferred_url, inferred_model = infer_llm_defaults(api_key)
    base_url = ((req.base_url or "").strip() or inferred_url).rstrip("/")
    if not (base_url.startswith("https://") or base_url.startswith("http://")):
        raise HTTPException(status_code=400, detail="Base URL must start with http:// or https://")

    endpoint = (
        base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    )
    model = (req.model or "").strip() or inferred_model

    context_block = "\n\n".join(
        f"[{i}] ({c.book_title}, Chunk #{c.chunk_index}"
        + (f", p.{c.page}" if c.page else "")
        + f")\n{c.text}"
        for i, c in enumerate(req.contexts, start=1)
    )
    system_prompt = (
        "You are a concise literary RAG assistant. Answer the user's question using ONLY "
        "the provided book passages. Cite sources inline like [1], [2]. "
        "If the passages do not contain the answer, say so clearly."
    )
    user_prompt = f"Question: {req.query}\n\nPassages:\n{context_block}"

    models_to_try = [model]
    if not (req.model or "").strip() and "router.huggingface.co" in endpoint:
        for fallback in HF_FALLBACK_MODELS:
            if fallback not in models_to_try:
                models_to_try.append(fallback)

    async with httpx.AsyncClient(timeout=30.0) as client:
        last_status = 502
        last_preview = ""
        for candidate_model in models_to_try:
            resp = await client.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": candidate_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "max_tokens": 400,
                    "temperature": 0.2,
                },
            )
            if resp.status_code == 200:
                payload = resp.json()
                choices = payload.get("choices") or []
                content = (
                    choices[0].get("message", {}).get("content", "").strip() if choices else ""
                )
                if not content:
                    raise HTTPException(status_code=502, detail="Empty response from LLM API.")
                return {"answer": content, "model": candidate_model}

            last_status = resp.status_code
            last_preview = resp.text[:240].strip()
            if "model_not_supported" not in last_preview:
                break

        raise HTTPException(
            status_code=502,
            detail=f"LLM API error ({last_status}) at {endpoint}: {last_preview}",
        )
