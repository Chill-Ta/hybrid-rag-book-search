import json
import math
import os
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

try:
    from .porter_stemmer import PorterStemmer
except ImportError:
    from porter_stemmer import PorterStemmer

app = FastAPI(title="Hybrid Search Engine API")

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# โหลด Artifacts ครั้งเดียวตอน Cold Start
with (ARTIFACTS_DIR / "search_index.pkl").open("rb") as f:
    INDEX_DATA = pickle.load(f)

TITLES: list[str] = INDEX_DATA["titles"]
SNIPPETS: list[str] = INDEX_DATA["snippets"]
TFIDF: dict[str, dict[int, float]] = INDEX_DATA["tfidf"]
DOC_LENGTHS: list[float] = INDEX_DATA["doc_lengths"]

DOC_EMBEDDINGS: np.ndarray = np.load(ARTIFACTS_DIR / "doc_embeddings.npy")
DOC_NORMS: np.ndarray = np.linalg.norm(DOC_EMBEDDINGS, axis=1)

RAW_PRESETS: dict[str, list[float]] = json.loads(
    (ARTIFACTS_DIR / "preset_queries.json").read_text(encoding="utf-8")
)
PRESET_QUERIES: dict[str, np.ndarray] = {
    k.strip().lower(): np.asarray(v, dtype=np.float32) for k, v in RAW_PRESETS.items()
}
PRESET_LABELS: list[str] = list(RAW_PRESETS.keys())

ALPHANUM = re.compile(r"[^a-zA-Z0-9]")
STEMMER = PorterStemmer()
HF_MODEL_URL = "https://router.huggingface.co/hf-inference/models/sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction"
RRF_K = 60


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


def tokenize_and_stem(text: str) -> list[str]:
    cleaned = (ALPHANUM.sub("", w) for w in text.lower().split())
    return [STEMMER.stem(w) for w in cleaned if w]


def sparse_search(query: str) -> list[tuple[int, float]]:
    tokens = tokenize_and_stem(query)
    num_docs = len(TITLES)
    if not tokens:
        return [(i, 0.0) for i in range(num_docs)]

    q_weights = {w: 1.0 + math.log10(c) for w, c in Counter(tokens).items()}
    q_norm = math.sqrt(sum(w * w for w in q_weights.values()))
    if q_norm == 0.0:
        return [(i, 0.0) for i in range(num_docs)]

    scores = [0.0] * num_docs
    for word, qw in q_weights.items():
        for doc_id, dw in TFIDF.get(word, {}).items():
            scores[doc_id] += qw * dw

    for i in range(num_docs):
        if scores[i] > 0.0 and DOC_LENGTHS[i] > 0.0:
            scores[i] /= q_norm * DOC_LENGTHS[i]

    return sorted(enumerate(scores), key=lambda x: x[1], reverse=True)


async def get_query_embedding(query: str) -> np.ndarray:
    clean_q = query.strip().lower()
    if clean_q in PRESET_QUERIES:
        return PRESET_QUERIES[clean_q]

    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise HTTPException(
            status_code=400,
            detail="HF_TOKEN is not configured for custom queries. Try one of the preset queries.",
        )

    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            HF_MODEL_URL,
            headers={"Authorization": f"Bearer {hf_token}"},
            json={"inputs": query},
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Embedding API error: {resp.text}")
        return np.asarray(resp.json(), dtype=np.float32).squeeze()


def dense_search(q_emb: np.ndarray) -> list[tuple[int, float]]:
    q_norm = float(np.linalg.norm(q_emb))
    if q_norm == 0.0:
        return [(i, 0.0) for i in range(len(TITLES))]

    dots = DOC_EMBEDDINGS @ q_emb
    sims = np.divide(dots, DOC_NORMS * q_norm, out=np.zeros_like(dots), where=(DOC_NORMS > 0))
    ranked_idx = np.argsort(sims)[::-1]
    return [(int(idx), float(sims[idx])) for idx in ranked_idx]


def rrf_fusion(*rankings: list[tuple[int, float]], k: int = RRF_K) -> list[tuple[int, float]]:
    rrf_scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            rrf_scores[doc_id] += 1.0 / (k + rank)
    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


def format_hits(ranked: list[tuple[int, float]], k: int) -> list[dict]:
    return [
        {
            "doc_id": doc_id,
            "title": TITLES[doc_id],
            "score": round(score, 4),
            "snippet": SNIPPETS[doc_id],
        }
        for doc_id, score in ranked[:k]
    ]


@app.get("/api/presets")
def list_presets():
    return {"presets": PRESET_LABELS}


@app.post("/api/search")
async def search(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    sparse_ranked = sparse_search(req.query)
    q_emb = await get_query_embedding(req.query)
    dense_ranked = dense_search(q_emb)
    hybrid_ranked = rrf_fusion(sparse_ranked, dense_ranked)

    return {
        "query": req.query,
        "sparse": format_hits(sparse_ranked, req.top_k),
        "dense": format_hits(dense_ranked, req.top_k),
        "hybrid": format_hits(hybrid_ranked, req.top_k),
    }
