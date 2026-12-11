import json
import math
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from api.porter_stemmer import PorterStemmer

ALPHANUM = re.compile(r"[^a-zA-Z0-9]")
TITLE_PATTERN = re.compile(r"(.*) \d+\.txt")
STEMMER = PorterStemmer()


def tokenize_and_stem(text: str) -> list[str]:
    cleaned = (ALPHANUM.sub("", w) for w in text.lower().split())
    return [STEMMER.stem(w) for w in cleaned if w]


def main() -> None:
    raw_dir = BASE_DIR / "data" / "ProjectGutenberg" / "raw"
    emb_dir = BASE_DIR / "data" / "embeddings"
    out_dir = BASE_DIR / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[tuple[str, list[str], str]] = []
    for filepath in sorted(raw_dir.glob("*.txt")):
        match = TITLE_PATTERN.search(filepath.name)
        title = match.group(1) if match else filepath.stem
        raw_text = filepath.read_text(encoding="utf-8")

        clean_preview = " ".join(raw_text.split())[:320] + "..."
        tokens = tokenize_and_stem(raw_text)
        records.append((title, tokens, clean_preview))

    # เรียงตามชื่อเรื่องให้ตรงกับลำดับ doc_embeddings.npy
    records.sort(key=lambda x: x[0])
    titles = [r[0] for r in records]
    snippets = [r[2] for r in records]
    num_docs = len(records)

    # สร้าง Inverted Index และ Sublinear TF-IDF
    inv_index: dict[str, dict[int, int]] = defaultdict(dict)
    for doc_id, (_, tokens, _) in enumerate(records):
        for tok, freq in Counter(tokens).items():
            inv_index[tok][doc_id] = freq

    tfidf: dict[str, dict[int, float]] = {}
    sq_norms = [0.0] * num_docs
    for word, postings in inv_index.items():
        idf = math.log10(num_docs / len(postings))
        word_weights: dict[int, float] = {}
        for doc_id, tf in postings.items():
            weight = (1.0 + math.log10(tf)) * idf
            word_weights[doc_id] = weight
            sq_norms[doc_id] += weight * weight
        tfidf[word] = word_weights

    doc_lengths = [math.sqrt(n) if n > 0.0 else 0.0 for n in sq_norms]

    index_payload = {
        "titles": titles,
        "snippets": snippets,
        "tfidf": tfidf,
        "doc_lengths": doc_lengths,
    }
    with (out_dir / "search_index.pkl").open("wb") as f:
        pickle.dump(index_payload, f)

    # คัดลอก Embeddings และ Preset Queries ไปไว้ใน artifacts/
    doc_emb = np.load(emb_dir / "doc_embeddings.npy")
    np.save(out_dir / "doc_embeddings.npy", doc_emb)

    query_texts = [
        line.strip()
        for line in (emb_dir / "query_texts.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    query_embs = np.load(emb_dir / "query_embeddings.npy")
    presets = {q: query_embs[i].tolist() for i, q in enumerate(query_texts)}
    (out_dir / "preset_queries.json").write_text(json.dumps(presets), encoding="utf-8")

    print(f"Built artifacts for {num_docs} documents successfully.")


if __name__ == "__main__":
    main()
