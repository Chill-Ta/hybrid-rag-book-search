"use client";

import { useCallback, useEffect, useState } from "react";

interface SearchHit {
  doc_id: number;
  title: string;
  score: number;
  snippet: string;
}

interface SearchResponse {
  query: string;
  sparse: SearchHit[];
  dense: SearchHit[];
  hybrid: SearchHit[];
}

interface ResultColumnProps {
  title: string;
  subtitle: string;
  badgeColor: string;
  hits: SearchHit[];
}

const DEFAULT_QUERY = "machine learning is cool";

async function fetchSearch(targetQuery: string): Promise<SearchResponse> {
  const res = await fetch("/api/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query: targetQuery, top_k: 5 }),
  });
  const json = await res.json();
  if (!res.ok) throw new Error(json.detail || "Search failed");
  return json as SearchResponse;
}

function ResultColumn({ title, subtitle, badgeColor, hits }: ResultColumnProps) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-4 border-b border-slate-100 pb-3">
        <span className={`inline-block rounded-full px-2.5 py-0.5 text-xs font-semibold ${badgeColor}`}>
          {title}
        </span>
        <p className="mt-1 text-xs text-slate-500">{subtitle}</p>
      </div>
      <div className="space-y-3">
        {hits.map((hit, idx) => (
          <div key={hit.doc_id} className="rounded-lg bg-slate-50 p-3">
            <div className="flex items-start justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-800">
                #{idx + 1} {hit.title}
              </h3>
              <span className="shrink-0 rounded bg-slate-200 px-1.5 py-0.5 font-mono text-xs text-slate-700">
                {hit.score.toFixed(4)}
              </span>
            </div>
            <p className="mt-1.5 line-clamp-2 text-xs text-slate-600">{hit.snippet}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function HomePage() {
  const [query, setQuery] = useState(DEFAULT_QUERY);
  const [presets, setPresets] = useState<string[]>([]);
  const [data, setData] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSearch = useCallback(async (targetQuery: string) => {
    setLoading(true);
    setError(null);
    try {
      setData(await fetchSearch(targetQuery));
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Unexpected error");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;

    fetch("/api/presets")
      .then((res) => res.json())
      .then((d) => {
        if (active) setPresets(d.presets || []);
      })
      .catch(() => {});

    fetchSearch(DEFAULT_QUERY)
      .then((json) => {
        if (active) setData(json);
      })
      .catch((err: unknown) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Unexpected error");
        }
      });

    return () => {
      active = false;
    };
  }, []);

  return (
    <main className="min-h-screen bg-slate-50 px-4 py-10 text-slate-900">
      <div className="mx-auto max-w-6xl">
        <header className="mb-8 text-center">
          <h1 className="text-3xl font-bold tracking-tight text-slate-900">
            Hybrid Information Retrieval Engine
          </h1>
          <p className="mt-2 text-sm text-slate-600">
            Comparing Sparse Lexical Matching (Sublinear TF-IDF), Dense Semantic Search (BERT 384d), and Reciprocal Rank Fusion
          </p>
        </header>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSearch(query);
          }}
          className="mx-auto mb-4 flex max-w-2xl gap-2"
        >
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search across 60 Project Gutenberg books..."
            className="w-full rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm shadow-sm focus:border-indigo-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading}
            className="rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            {loading ? "Searching..." : "Search"}
          </button>
        </form>

        {presets.length > 0 && (
          <div className="mx-auto mb-8 flex max-w-2xl flex-wrap items-center justify-center gap-2">
            <span className="text-xs text-slate-500">Benchmark queries:</span>
            {presets.map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => {
                  setQuery(p);
                  handleSearch(p);
                }}
                className="rounded-full border border-slate-200 bg-white px-3 py-1 text-xs text-slate-700 hover:bg-slate-100"
              >
                {p}
              </button>
            ))}
          </div>
        )}

        {error && (
          <div className="mx-auto mb-6 max-w-2xl rounded-lg border border-red-200 bg-red-50 p-3 text-center text-sm text-red-700">
            {error}
          </div>
        )}

        {data && (
          <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
            <ResultColumn
              title="Sparse Retrieval"
              subtitle="Inverted Index + Sublinear TF-IDF"
              badgeColor="bg-amber-100 text-amber-800"
              hits={data.sparse}
            />
            <ResultColumn
              title="Dense Retrieval"
              subtitle="BERT 384d Cosine Similarity"
              badgeColor="bg-sky-100 text-sky-800"
              hits={data.dense}
            />
            <ResultColumn
              title="Hybrid Fusion (RRF)"
              subtitle="Reciprocal Rank Fusion (k=60)"
              badgeColor="bg-emerald-100 text-emerald-800"
              hits={data.hybrid}
            />
          </div>
        )}
      </div>
    </main>
  );
}
