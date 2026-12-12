"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { runHybridSearch } from "@/lib/retrieval";
import { SAMPLE_BOOK } from "@/lib/sample-books";
import { deleteBook, loadBooks, saveBook } from "@/lib/storage";
import type { IndexedBook, SearchHit, SearchResults } from "@/lib/types";

const SESSION_BASE_URL_KEY = "hybrid-rag-llm-base-url";
const SESSION_MODEL_KEY = "hybrid-rag-llm-model";
const SESSION_API_KEY = "hybrid-rag-llm-key";

interface ServerConfig {
  dense_configured: boolean;
  llm_configured: boolean;
  embedding_model: string;
  llm_model: string;
}

interface ResultColumnProps {
  title: string;
  subtitle: string;
  badgeColor: string;
  hits: SearchHit[];
  emptyMessage?: string;
}

function ResultColumn({
  title,
  subtitle,
  badgeColor,
  hits,
  emptyMessage,
}: ResultColumnProps) {
  return (
    <div className="flex flex-col rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-4 border-b border-slate-100 pb-3">
        <span className={`inline-block rounded-full px-2.5 py-0.5 text-xs font-semibold ${badgeColor}`}>
          {title}
        </span>
        <p className="mt-1 text-xs text-slate-500">{subtitle}</p>
      </div>
      {hits.length === 0 ? (
        <p className="py-6 text-center text-xs text-slate-400">
          {emptyMessage ?? "No matching passages."}
        </p>
      ) : (
        <div className="space-y-3">
          {hits.map((hit, idx) => (
            <div key={hit.key} className="rounded-lg bg-slate-50 p-3">
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <h3 className="truncate text-xs font-semibold text-slate-800">
                    #{idx + 1} {hit.book_title}
                  </h3>
                  <p className="text-[11px] text-slate-500">
                    Chunk #{hit.chunk_index}
                    {hit.page !== null ? ` · Page ${hit.page}` : ""}
                  </p>
                </div>
                <span className="shrink-0 rounded bg-slate-200 px-1.5 py-0.5 font-mono text-[11px] text-slate-700">
                  {hit.score.toFixed(4)}
                </span>
              </div>
              <p className="mt-2 line-clamp-4 text-xs leading-relaxed text-slate-600">
                {hit.text}
              </p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function HomePage() {
  const [books, setBooks] = useState<IndexedBook[]>([]);
  const [selectedBookId, setSelectedBookId] = useState<string>("all");
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<SearchResults | null>(null);
  const [answer, setAnswer] = useState<{ text: string; model: string } | null>(null);

  // Server health & active models
  const [serverConfig, setServerConfig] = useState<ServerConfig>({
    dense_configured: false,
    llm_configured: false,
    embedding_model: "gemini-embedding-001",
    llm_model: "gemini-3.5-flash-lite",
  });

  // Optional user-supplied API key / custom OpenAI-compatible config (sessionStorage only)
  const [showApiSettings, setShowApiSettings] = useState(false);
  const [llmBaseUrl, setLlmBaseUrl] = useState("");
  const [llmModel, setLlmModel] = useState("");
  const [llmApiKey, setLlmApiKey] = useState("");
  const [showKeyText, setShowKeyText] = useState(false);

  const [uploading, setUploading] = useState(false);
  const [searching, setSearching] = useState(false);
  const [answering, setAnswering] = useState(false);
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    let active = true;

    fetch("/api/health")
      .then((res) => res.json())
      .then((cfg) => {
        if (active && cfg && cfg.embedding_model) {
          setServerConfig({
            dense_configured: Boolean(cfg.dense_configured),
            llm_configured: Boolean(cfg.llm_configured),
            embedding_model: cfg.embedding_model,
            llm_model: cfg.llm_model,
          });
        }
      })
      .catch(() => {});

    loadBooks()
      .then((loaded) => {
        if (!active) return;
        setBooks(loaded);
        try {
          const savedBaseUrl = sessionStorage.getItem(SESSION_BASE_URL_KEY);
          const savedModel = sessionStorage.getItem(SESSION_MODEL_KEY);
          const savedKey = sessionStorage.getItem(SESSION_API_KEY);
          if (savedBaseUrl) setLlmBaseUrl(savedBaseUrl);
          if (savedModel) setLlmModel(savedModel);
          if (savedKey) setLlmApiKey(savedKey);
        } catch {
          // Ignore storage access errors
        }
      })
      .catch(() => {});

    return () => {
      active = false;
    };
  }, []);

  const effectiveGeminiKey = llmApiKey.trim().startsWith("AIza") ? llmApiKey.trim() : "";

  const buildGeminiHeaders = useCallback((): Record<string, string> => {
    return effectiveGeminiKey ? { "X-Gemini-Key": effectiveGeminiKey } : {};
  }, [effectiveGeminiKey]);

  const persistSession = (key: string, value: string) => {
    try {
      if (value) sessionStorage.setItem(key, value);
      else sessionStorage.removeItem(key);
    } catch {}
  };

  const updateBaseUrl = (value: string) => {
    setLlmBaseUrl(value);
    persistSession(SESSION_BASE_URL_KEY, value);
  };

  const updateModel = (value: string) => {
    setLlmModel(value);
    persistSession(SESSION_MODEL_KEY, value);
  };

  const updateLlmKey = (value: string) => {
    setLlmApiKey(value);
    persistSession(SESSION_API_KEY, value);
  };

  const activeBooks =
    selectedBookId === "all"
      ? books
      : books.filter((b) => b.id === selectedBookId);

  const totalChunks = activeBooks.reduce((sum, b) => sum + b.chunk_count, 0);

  const handleUploadFile = async (file: File) => {
    setUploading(true);
    setError(null);
    setStatusNote(null);
    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch("/api/ingest", {
        method: "POST",
        headers: buildGeminiHeaders(),
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to index book.");

      const newBook: IndexedBook = {
        ...data,
        created_at: Date.now(),
      };
      await saveBook(newBook);
      setBooks((prev) => [newBook, ...prev]);
      setSelectedBookId(newBook.id);
      setResults(null);
      setAnswer(null);

      if (data.warning) {
        setStatusNote(data.warning);
      } else if (data.truncated) {
        setStatusNote(
          `Indexed first ${data.chunk_count} chunks (demo limit) of "${newBook.title}".`
        );
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleLoadSample = async () => {
    setUploading(true);
    setError(null);
    setStatusNote(null);
    try {
      const res = await fetch("/api/ingest-text", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...buildGeminiHeaders(),
        },
        body: JSON.stringify({
          title: SAMPLE_BOOK.title,
          text: SAMPLE_BOOK.text,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load sample book.");

      const newBook: IndexedBook = {
        ...data,
        created_at: Date.now(),
      };
      await saveBook(newBook);
      setBooks((prev) => [newBook, ...prev]);
      setSelectedBookId(newBook.id);
      setQuery(SAMPLE_BOOK.suggestedQueries[0]);
      setResults(null);
      setAnswer(null);
      if (data.warning) setStatusNote(data.warning);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load sample book.");
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteBook = async (id: string) => {
    await deleteBook(id);
    setBooks((prev) => prev.filter((b) => b.id !== id));
    if (selectedBookId === id) setSelectedBookId("all");
    setResults(null);
    setAnswer(null);
  };

  const handleSearch = useCallback(
    async (targetQuery: string) => {
      const trimmed = targetQuery.trim();
      if (!trimmed || activeBooks.length === 0) return;

      setSearching(true);
      setError(null);
      setAnswer(null);
      try {
        const res = await fetch("/api/embed", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            ...buildGeminiHeaders(),
          },
          body: JSON.stringify({ query: trimmed }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Search failed.");

        if (data.warning) setStatusNote(data.warning);
        else setStatusNote(null);

        // If embeddings are now available, automatically backfill any books indexed in Sparse-only mode
        let searchableBooks = activeBooks;
        if (data.embedding) {
          const updatedMap = new Map<string, IndexedBook>();
          for (const book of activeBooks) {
            const missingEmbeddings = book.chunks.some((c) => c.embedding === null);
            if (!missingEmbeddings) continue;

            const embRes = await fetch("/api/embed-chunks", {
              method: "POST",
              headers: {
                "Content-Type": "application/json",
                ...buildGeminiHeaders(),
              },
              body: JSON.stringify({ texts: book.chunks.map((c) => c.text) }),
            });
            const embData = await embRes.json();
            if (embRes.ok && Array.isArray(embData.embeddings)) {
              const updatedBook: IndexedBook = {
                ...book,
                dense_ready: true,
                chunks: book.chunks.map((c, idx) => ({
                  ...c,
                  embedding: embData.embeddings[idx] ?? null,
                })),
              };
              await saveBook(updatedBook);
              updatedMap.set(updatedBook.id, updatedBook);
            }
          }
          if (updatedMap.size > 0) {
            setBooks((prev) => prev.map((b) => updatedMap.get(b.id) ?? b));
            searchableBooks = activeBooks.map((b) => updatedMap.get(b.id) ?? b);
          }
        }

        const searchResults = runHybridSearch(
          searchableBooks,
          trimmed,
          data.tokens ?? [],
          data.embedding ?? null,
          5
        );
        setResults(searchResults);
      } catch (err: unknown) {
        setError(err instanceof Error ? err.message : "Unexpected search error.");
      } finally {
        setSearching(false);
      }
    },
    [activeBooks, buildGeminiHeaders]
  );

  const handleGenerateAnswer = async () => {
    if (!results || results.hybrid.length === 0) return;
    setAnswering(true);
    setError(null);
    try {
      const res = await fetch("/api/answer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: results.query,
          base_url: llmBaseUrl.trim() || null,
          model: llmModel.trim() || null,
          api_key: llmApiKey.trim() || null,
          contexts: results.hybrid.map((h) => ({
            book_title: h.book_title,
            chunk_index: h.chunk_index,
            page: h.page,
            text: h.text,
          })),
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to generate RAG answer.");
      setAnswer({ text: data.answer, model: data.model });
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to generate answer.");
    } finally {
      setAnswering(false);
    }
  };

  const hasSampleBook = books.some((b) => b.title === SAMPLE_BOOK.title);
  const hasCustomKey = Boolean(llmApiKey.trim());
  const denseActive = serverConfig.dense_configured || Boolean(effectiveGeminiKey);
  const llmActive = serverConfig.llm_configured || hasCustomKey;
  const displayedLlmModel = llmModel.trim() || serverConfig.llm_model;

  return (
    <main className="min-h-screen bg-slate-50 px-4 py-10 text-slate-900">
      <div className="mx-auto max-w-6xl">
        <header className="mb-8 text-center">
          <h1 className="text-3xl font-bold tracking-tight text-slate-900">
            Hybrid RAG Book Search
          </h1>
          <p className="mx-auto mt-2 max-w-2xl text-sm text-slate-600">
            Upload any English book (.txt or .pdf) to run chunk-level Hybrid Retrieval comparing{" "}
            <span className="font-medium text-amber-700">Sparse TF-IDF</span>,{" "}
            <span className="font-medium text-sky-700">Dense Gemini (384d)</span>, and{" "}
            <span className="font-medium text-emerald-700">Reciprocal Rank Fusion</span>{" "}
            with zero-database browser persistence.
          </p>
          <p className="mx-auto mt-1.5 max-w-2xl text-xs text-slate-500">
            You can also use your own API key in{" "}
            <span className="font-medium text-slate-700">API Key Settings</span> to switch to any
            other OpenAI-compatible LLM model.
          </p>

          {/* Active Model Stack Pills */}
          <div className="mt-4 flex flex-wrap items-center justify-center gap-2 text-[11px]">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-3 py-1 text-slate-700 shadow-xs">
              <span
                className={`h-2 w-2 rounded-full ${denseActive ? "bg-sky-500" : "bg-slate-300"}`}
              />
              <span className="font-medium">Embedding:</span>
              <span className="font-mono text-slate-600">{serverConfig.embedding_model} (384d)</span>
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-3 py-1 text-slate-700 shadow-xs">
              <span
                className={`h-2 w-2 rounded-full ${llmActive ? "bg-emerald-500" : "bg-slate-300"}`}
              />
              <span className="font-medium">RAG LLM:</span>
              <span className="font-mono text-slate-600">{displayedLlmModel}</span>
            </span>
          </div>
        </header>

        {/* Upload & Library Section */}
        <section className="mb-6 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-sm font-semibold text-slate-800">Book Library</h2>
              <p className="text-xs text-slate-500">
                Upload English .txt or .pdf books (max 4 MB). Stored locally in your browser via IndexedDB.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <input
                ref={fileInputRef}
                type="file"
                accept=".txt,.pdf"
                disabled={uploading}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handleUploadFile(file);
                }}
                className="hidden"
              />
              <button
                type="button"
                disabled={uploading}
                onClick={() => fileInputRef.current?.click()}
                className="rounded-lg bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                {uploading ? "Indexing book..." : "+ Upload Book (.txt / .pdf)"}
              </button>
              <button
                type="button"
                disabled={uploading}
                onClick={handleLoadSample}
                className="rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
              >
                Load Demo Book
              </button>
              <button
                type="button"
                onClick={() => setShowApiSettings((prev) => !prev)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <span
                  className={`h-2 w-2 rounded-full ${
                    hasCustomKey ? "bg-emerald-500" : "bg-slate-300"
                  }`}
                />
                API Key Settings
              </button>
            </div>
          </div>

          {/* Collapsible Optional API Key Panel */}
          {showApiSettings && (
            <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 p-4">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-xs font-semibold text-slate-800">
                    Optional API Key Settings (Google AI Studio or Any OpenAI-Compatible LLM)
                  </h3>
                  <p className="text-[11px] text-slate-500">
                    You can use your own API key to switch to any other LLM model (with an optional custom Base URL &amp; Model Name). Stored only in browser sessionStorage.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setShowKeyText((prev) => !prev)}
                  className="text-[11px] font-medium text-indigo-600 hover:underline"
                >
                  {showKeyText ? "Hide key" : "Show key"}
                </button>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div>
                  <label className="mb-1 block text-[11px] font-medium text-slate-600">
                    API Key (Google AI Studio / Any LLM)
                  </label>
                  <div className="flex gap-2">
                    <input
                      type={showKeyText ? "text" : "password"}
                      value={llmApiKey}
                      onChange={(e) => updateLlmKey(e.target.value)}
                      placeholder="Enter your API key"
                      autoComplete="off"
                      className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-800 focus:border-indigo-500 focus:outline-none"
                    />
                    {llmApiKey && (
                      <button
                        type="button"
                        onClick={() => updateLlmKey("")}
                        className="rounded-lg border border-slate-300 bg-white px-2.5 text-xs text-slate-600 hover:bg-slate-100"
                      >
                        Clear
                      </button>
                    )}
                  </div>
                </div>

                <div>
                  <label className="mb-1 block text-[11px] font-medium text-slate-600">
                    API Base URL (Optional)
                  </label>
                  <input
                    type="url"
                    value={llmBaseUrl}
                    onChange={(e) => updateBaseUrl(e.target.value)}
                    placeholder="Auto-detected from key (or custom URL)"
                    className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-800 focus:border-indigo-500 focus:outline-none"
                  />
                </div>

                <div>
                  <label className="mb-1 block text-[11px] font-medium text-slate-600">
                    Model Name (Optional)
                  </label>
                  <input
                    type="text"
                    value={llmModel}
                    onChange={(e) => updateModel(e.target.value)}
                    placeholder="Enter model name"
                    className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-800 focus:border-indigo-500 focus:outline-none"
                  />
                </div>
              </div>
            </div>
          )}

          {books.length > 0 && (
            <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-4">
              <button
                type="button"
                onClick={() => setSelectedBookId("all")}
                className={`rounded-full px-3 py-1 text-xs font-medium transition ${
                  selectedBookId === "all"
                    ? "bg-slate-900 text-white"
                    : "border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
                }`}
              >
                All Books ({books.length})
              </button>
              {books.map((book) => (
                <div
                  key={book.id}
                  className={`flex items-center gap-1.5 rounded-full py-1 pl-3 pr-2 text-xs transition ${
                    selectedBookId === book.id
                      ? "bg-indigo-600 text-white"
                      : "border border-slate-200 bg-white text-slate-700"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => setSelectedBookId(book.id)}
                    className="max-w-[200px] truncate font-medium"
                    title={`${book.title} (${book.chunk_count} chunks, ${book.total_words.toLocaleString()} words)`}
                  >
                    {book.title}
                  </button>
                  <span
                    className={`text-[10px] ${
                      selectedBookId === book.id ? "text-indigo-100" : "text-slate-400"
                    }`}
                  >
                    {book.chunk_count}c
                  </span>
                  <button
                    type="button"
                    onClick={() => handleDeleteBook(book.id)}
                    aria-label={`Remove ${book.title}`}
                    className={`ml-0.5 rounded-full px-1 text-xs hover:opacity-80 ${
                      selectedBookId === book.id ? "text-indigo-100" : "text-slate-400 hover:text-red-600"
                    }`}
                  >
                    ×
                  </button>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Search Bar */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSearch(query);
          }}
          className="mx-auto mb-3 flex max-w-3xl gap-2"
        >
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            disabled={books.length === 0}
            placeholder={
              books.length === 0
                ? "Upload a book or click 'Load Demo Book' to start searching..."
                : `Ask a question or search across ${totalChunks} chunks...`
            }
            className="w-full rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm shadow-sm focus:border-indigo-500 focus:outline-none disabled:bg-slate-100"
          />
          <button
            type="submit"
            disabled={searching || books.length === 0 || !query.trim()}
            className="rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            {searching ? "Searching..." : "Search"}
          </button>
        </form>

        {/* Suggested Queries for Demo Book */}
        {hasSampleBook && (
          <div className="mx-auto mb-6 flex max-w-3xl flex-wrap items-center justify-center gap-2">
            <span className="text-xs text-slate-500">Try asking:</span>
            {SAMPLE_BOOK.suggestedQueries.map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => {
                  setQuery(q);
                  handleSearch(q);
                }}
                className="rounded-full border border-slate-200 bg-white px-3 py-1 text-xs text-slate-700 hover:bg-slate-100"
              >
                {q}
              </button>
            ))}
          </div>
        )}

        {/* Status / Error Banners */}
        {statusNote && (
          <div className="mx-auto mb-4 max-w-3xl rounded-lg border border-amber-200 bg-amber-50 px-4 py-2.5 text-center text-xs text-amber-800">
            {statusNote}
          </div>
        )}
        {error && (
          <div className="mx-auto mb-4 max-w-3xl rounded-lg border border-red-200 bg-red-50 px-4 py-2.5 text-center text-sm text-red-700">
            {error}
          </div>
        )}

        {/* Results Section */}
        {results && (
          <div className="space-y-6">
            {/* Toolbar + RAG Answer Trigger */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-5 py-3 shadow-sm">
              <div className="text-xs text-slate-600">
                Retrieved top passages across{" "}
                <span className="font-semibold text-slate-800">{totalChunks} chunks</span> in{" "}
                <span className="font-mono font-semibold text-slate-800">
                  {results.latency_ms} ms
                </span>
                {!results.dense_used && " (Sparse-only fallback)"}
              </div>
              <button
                type="button"
                disabled={answering || results.hybrid.length === 0}
                onClick={handleGenerateAnswer}
                className="rounded-lg bg-emerald-600 px-4 py-1.5 text-xs font-medium text-white hover:bg-emerald-700 disabled:opacity-50"
              >
                {answering ? "Generating RAG Answer..." : "Generate RAG Answer from Top-5 RRF"}
              </button>
            </div>

            {answer && (
              <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-5 shadow-sm">
                <div className="mb-2 flex items-center justify-between">
                  <span className="rounded-full bg-emerald-100 px-2.5 py-0.5 text-xs font-semibold text-emerald-800">
                    Grounded RAG Answer
                  </span>
                  <span className="font-mono text-[11px] text-emerald-700">{answer.model}</span>
                </div>
                <p className="whitespace-pre-line text-sm leading-relaxed text-slate-800">
                  {answer.text}
                </p>
              </div>
            )}

            <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
              <ResultColumn
                title="Sparse Retrieval"
                subtitle="Porter Stemmer + Sublinear TF-IDF"
                badgeColor="bg-amber-100 text-amber-800"
                hits={results.sparse}
              />
              <ResultColumn
                title="Dense Retrieval"
                subtitle={`${serverConfig.embedding_model} (384d Cosine)`}
                badgeColor="bg-sky-100 text-sky-800"
                hits={results.dense}
                emptyMessage={
                  denseActive
                    ? "Dense embeddings were unavailable for this query. Check the warning banner above or verify your Gemini API key."
                    : "Add a Google AI Studio key in API Key Settings (or set GEMINI_API_KEY on Vercel) to enable Dense 384d embeddings."
                }
              />
              <ResultColumn
                title="Hybrid Fusion (RRF)"
                subtitle="Reciprocal Rank Fusion (k=60)"
                badgeColor="bg-emerald-100 text-emerald-800"
                hits={results.hybrid}
              />
            </div>
          </div>
        )}
      </div>
    </main>
  );
}
