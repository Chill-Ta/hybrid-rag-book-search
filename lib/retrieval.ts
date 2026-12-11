import type { BookChunk, IndexedBook, SearchHit, SearchResults } from "./types";

interface FlatChunk {
  key: string;
  book_id: string;
  book_title: string;
  chunk: BookChunk;
}

const RRF_K = 60;

function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}

function sparseRank(items: FlatChunk[], queryTokens: string[]): Array<[number, number]> {
  const numDocs = items.length;
  if (numDocs === 0 || queryTokens.length === 0) {
    return items.map((_, i) => [i, 0]);
  }

  // Build document frequency and per-doc term frequency
  const df = new Map<string, number>();
  const docTfs: Array<Map<string, number>> = new Array(numDocs);

  for (let i = 0; i < numDocs; i++) {
    const tf = new Map<string, number>();
    for (const tok of items[i].chunk.tokens) {
      tf.set(tok, (tf.get(tok) ?? 0) + 1);
    }
    docTfs[i] = tf;
    for (const tok of tf.keys()) {
      df.set(tok, (df.get(tok) ?? 0) + 1);
    }
  }

  // Sublinear TF weights for query
  const qTf = new Map<string, number>();
  for (const tok of queryTokens) {
    qTf.set(tok, (qTf.get(tok) ?? 0) + 1);
  }
  const qWeights = new Map<string, number>();
  let qSqNorm = 0;
  for (const [tok, count] of qTf.entries()) {
    const docFreq = df.get(tok);
    if (!docFreq) continue;
    const idf = Math.log10((numDocs + 1) / (docFreq + 1)) + 1;
    const w = (1 + Math.log10(count)) * idf;
    qWeights.set(tok, w);
    qSqNorm += w * w;
  }
  const qNorm = Math.sqrt(qSqNorm);
  if (qNorm === 0) {
    return items.map((_, i) => [i, 0]);
  }

  // Cosine-normalized Sublinear TF-IDF score per chunk
  const scored: Array<[number, number]> = new Array(numDocs);
  for (let i = 0; i < numDocs; i++) {
    const tf = docTfs[i];
    let dot = 0;
    let docSqNorm = 0;

    for (const [tok, count] of tf.entries()) {
      const idf = Math.log10((numDocs + 1) / ((df.get(tok) ?? 1) + 1)) + 1;
      const dw = (1 + Math.log10(count)) * idf;
      docSqNorm += dw * dw;
      const qw = qWeights.get(tok);
      if (qw !== undefined) {
        dot += qw * dw;
      }
    }

    const docNorm = Math.sqrt(docSqNorm);
    const score = dot > 0 && docNorm > 0 ? dot / (qNorm * docNorm) : 0;
    scored[i] = [i, score];
  }

  return scored.sort((a, b) => b[1] - a[1]);
}

function denseRank(items: FlatChunk[], queryEmbedding: number[]): Array<[number, number]> {
  const scored: Array<[number, number]> = items.map((item, idx) => {
    const emb = item.chunk.embedding;
    return [idx, emb ? cosineSimilarity(queryEmbedding, emb) : 0];
  });
  return scored.sort((a, b) => b[1] - a[1]);
}

function rrfFuse(
  sparse: Array<[number, number]>,
  dense: Array<[number, number]> | null
): Array<[number, number]> {
  const scores = new Map<number, number>();

  sparse.forEach(([idx, score], rank) => {
    if (score > 0 || !dense) {
      scores.set(idx, (scores.get(idx) ?? 0) + 1 / (RRF_K + rank + 1));
    }
  });

  if (dense) {
    dense.forEach(([idx], rank) => {
      scores.set(idx, (scores.get(idx) ?? 0) + 1 / (RRF_K + rank + 1));
    });
  }

  return Array.from(scores.entries()).sort((a, b) => b[1] - a[1]);
}

function toHits(items: FlatChunk[], ranked: Array<[number, number]>, topK: number): SearchHit[] {
  return ranked.slice(0, topK).map(([idx, score]) => {
    const item = items[idx];
    return {
      key: item.key,
      book_id: item.book_id,
      book_title: item.book_title,
      chunk_index: item.chunk.chunk_index,
      page: item.chunk.page,
      score,
      text: item.chunk.text,
    };
  });
}

export function runHybridSearch(
  books: IndexedBook[],
  query: string,
  queryTokens: string[],
  queryEmbedding: number[] | null,
  topK = 5
): SearchResults {
  const t0 = performance.now();

  const items: FlatChunk[] = [];
  for (const book of books) {
    for (const chunk of book.chunks) {
      items.push({
        key: `${book.id}:${chunk.chunk_index}`,
        book_id: book.id,
        book_title: book.title,
        chunk,
      });
    }
  }

  const sparse = sparseRank(items, queryTokens);
  const canRunDense =
    queryEmbedding !== null && items.some((item) => item.chunk.embedding !== null);
  const dense = canRunDense ? denseRank(items, queryEmbedding) : null;
  const hybrid = rrfFuse(sparse, dense);

  return {
    query,
    sparse: toHits(items, sparse, topK),
    dense: dense ? toHits(items, dense, topK) : [],
    hybrid: toHits(items, hybrid, topK),
    dense_used: canRunDense,
    latency_ms: Math.round((performance.now() - t0) * 10) / 10,
  };
}
