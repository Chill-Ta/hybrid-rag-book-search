export interface BookChunk {
  chunk_index: number;
  page: number | null;
  text: string;
  tokens: string[];
  embedding: number[] | null;
}

export interface IndexedBook {
  id: string;
  title: string;
  total_words: number;
  chunk_count: number;
  truncated: boolean;
  dense_ready: boolean;
  created_at: number;
  chunks: BookChunk[];
}

export interface SearchHit {
  key: string;
  book_id: string;
  book_title: string;
  chunk_index: number;
  page: number | null;
  score: number;
  text: string;
}

export interface SearchResults {
  query: string;
  sparse: SearchHit[];
  dense: SearchHit[];
  hybrid: SearchHit[];
  dense_used: boolean;
  latency_ms: number;
}
