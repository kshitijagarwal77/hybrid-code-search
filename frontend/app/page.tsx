"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Check,
  Code2,
  Copy,
  Cpu,
  Database,
  FolderGit2,
  GitCompare,
  Search,
  Sparkles,
  Upload,
  Zap,
} from "lucide-react";

function getApiBase(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL?.trim();
  if (configured) return configured.replace(/\/+$/, "");
  if (
    typeof window !== "undefined" &&
    !["localhost", "127.0.0.1"].includes(window.location.hostname)
  ) {
    return "https://hybrid-code-search-1.onrender.com";
  }
  return "http://127.0.0.1:8000";
}

async function apiFetch(path: string, init?: RequestInit): Promise<Response> {
  const url = `${getApiBase()}${path}`;
  try {
    return await fetch(url, init);
  } catch (err) {
    if (url.includes("onrender.com")) {
      await new Promise((r) => setTimeout(r, 2500));
      return fetch(url, init);
    }
    throw err;
  }
}

type RetrievalMode = "hybrid_rerank" | "hybrid_rrf" | "dense" | "bm25";

interface SearchResultItem {
  rank: number;
  chunk_id: string;
  file_path: string;
  language: string;
  symbol_name: string;
  symbol_type: string;
  start_line: number;
  end_line: number;
  signature: string;
  docstring: string;
  content: string;
  final_score: number;
  bm25_rank: number | null;
  bm25_score: number | null;
  dense_rank: number | null;
  dense_score: number | null;
  rrf_score: number | null;
  rerank_prob: number | null;
  rerank_logit: number | null;
  matched_by: string[] | null;
}

interface SearchResponse {
  query: string;
  mode: RetrievalMode;
  top_k: number;
  language_filter: string | null;
  total_chunks_indexed: number;
  cache_hit: boolean;
  timings_ms: {
    bm25_ms: number;
    dense_ms: number;
    rrf_ms: number;
    rerank_ms: number;
    total_ms: number;
  };
  results: SearchResultItem[];
}

interface StatsResponse {
  source_label: string;
  total_files: number;
  total_chunks: number;
  vector_dim: number;
  embedding_model: string;
  reranker_model: string;
  rrf_k: number;
  index_time_ms: number;
  languages: Record<string, number>;
  response_cache: {
    size: number;
    hits: number;
    misses: number;
    hit_rate: number;
  };
}

interface ModeMetrics {
  mode: RetrievalMode;
  num_queries: number;
  mrr_at_10: number;
  recall_at_5: number;
  recall_at_10: number;
  ndcg_at_10: number;
  map_at_10: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  by_category: Record<
    string,
    { count: number; mrr_at_10: number; recall_at_10: number; ndcg_at_10: number }
  >;
}

interface BenchmarkReport {
  total_queries: number;
  total_chunks: number;
  modes: ModeMetrics[];
  queries: Array<{
    query_id: string;
    query: string;
    category: string;
    expected: string[];
    modes: Record<
      string,
      {
        first_hit_rank: number | null;
        rr: number;
        ndcg10: number;
        latency_ms: number;
        top1_key: string | null;
      }
    >;
  }>;
}

const MODE_META: Record<
  RetrievalMode,
  { label: string; badge: string; desc: string }
> = {
  hybrid_rerank: {
    label: "Hybrid RRF + Cross-Encoder",
    badge: "Recommended",
    desc: "BM25 + BGE Dense -> RRF(k=60) -> MiniLM Cross-Encoder reranking",
  },
  hybrid_rrf: {
    label: "Hybrid RRF Only",
    badge: "Fast Fusion",
    desc: "Sparse BM25 + Dense FAISS merged with Reciprocal Rank Fusion",
  },
  dense: {
    label: "Dense Bi-Encoder (FAISS)",
    badge: "Semantic",
    desc: "L2-normalized BAAI/bge-small-en-v1.5 vectors in IndexFlatIP",
  },
  bm25: {
    label: "Sparse BM25 (Code-Aware)",
    badge: "Lexical",
    desc: "camelCase / snake_case identifier splitting + symbol boosting",
  },
};

const PRESET_QUERIES = [
  {
    label: "Thundering herd guard (Semantic)",
    q: "prevent thundering herd when multiple requests miss cache simultaneously",
  },
  {
    label: "Webhook HMAC (Lexical)",
    q: "verify_webhook_signature sha256 max_skew_seconds",
  },
  {
    label: "Token bucket vs sliding window (Disambig)",
    q: "smooth bursty traffic using continuous token replenishment rather than fixed request window",
  },
  {
    label: "Constant-time timing attacks (Semantic)",
    q: "prevent timing attacks when checking cryptographic signature equality",
  },
  {
    label: "SQL cursor pagination (Semantic)",
    q: "paginate large SQL tables without slow OFFSET queries",
  },
];

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<"search" | "compare" | "benchmarks">(
    "search"
  );
  const [query, setQuery] = useState(PRESET_QUERIES[0].q);
  const [mode, setMode] = useState<RetrievalMode>("hybrid_rerank");
  const [language, setLanguage] = useState<string>("all");
  const [topK, setTopK] = useState<number>(5);

  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [searchResp, setSearchResp] = useState<SearchResponse | null>(null);
  const [compareResp, setCompareResp] = useState<Record<string, SearchResponse> | null>(
    null
  );
  const [benchmarks, setBenchmarks] = useState<BenchmarkReport | null>(null);

  const [loading, setLoading] = useState(false);
  const [benchLoading, setBenchLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [indexing, setIndexing] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  async function refreshStats() {
    try {
      const res = await apiFetch("/stats");
      if (res.ok) {
        setStats(await res.json());
      }
    } catch {
      // Handled by main search/load error state
    }
  }

  async function runSearch(overrideQuery?: string, overrideMode?: RetrievalMode) {
    const q = (overrideQuery ?? query).trim();
    const m = overrideMode ?? mode;
    if (!q) return;

    setLoading(true);
    setError(null);
    try {
      const res = await apiFetch("/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: q,
          mode: m,
          top_k: topK,
          language: language === "all" ? null : language,
          use_cache: true,
        }),
      });
      if (!res.ok) {
        throw new Error(`Search failed (${res.status})`);
      }
      const data: SearchResponse = await res.json();
      setSearchResp(data);
      await refreshStats();
    } catch (err) {
      setError(
        err instanceof Error
          ? `${err.message} — If the backend is hosted on Render free tier, it may take ~45s to wake from sleep; click Search again shortly.`
          : "Could not connect to FastAPI backend"
      );
    } finally {
      setLoading(false);
    }
  }

  async function runCompare(overrideQuery?: string) {
    const q = (overrideQuery ?? query).trim();
    if (!q) return;

    setLoading(true);
    setError(null);
    try {
      const res = await apiFetch("/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: q,
          top_k: 4,
          language: language === "all" ? null : language,
        }),
      });
      if (!res.ok) {
        throw new Error(`Compare failed (${res.status})`);
      }
      const data = await res.json();
      setCompareResp(data.comparisons);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Compare request failed");
    } finally {
      setLoading(false);
    }
  }

  async function loadBenchmarks(forceRun = false) {
    setBenchLoading(true);
    setError(null);
    try {
      const res = await apiFetch(
        forceRun ? "/benchmarks/run" : "/benchmarks",
        { method: forceRun ? "POST" : "GET" }
      );
      if (!res.ok) {
        throw new Error(`Benchmark request failed (${res.status})`);
      }
      setBenchmarks(await res.json());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load benchmarks");
    } finally {
      setBenchLoading(false);
    }
  }

  async function handleZipUpload(file: File | undefined | null) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".zip")) {
      setError("Please select a .zip archive of your codebase.");
      return;
    }

    setIndexing(true);
    setError(null);
    setUploadNotice(null);
    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await apiFetch("/index/upload", {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Upload failed (${res.status})`);
      }
      const nextStats: StatsResponse = await res.json();
      setStats(nextStats);
      setQuery("");
      setSearchResp(null);
      setCompareResp(null);
      setUploadNotice(
        `Indexed "${nextStats.source_label}" (${nextStats.total_files} files, ${nextStats.total_chunks} chunks in ${nextStats.index_time_ms}ms). Type a query below to search your codebase!`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Zip upload failed");
    } finally {
      setIndexing(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  }

  async function handleResetSample() {
    setIndexing(true);
    setError(null);
    setUploadNotice(null);
    try {
      const res = await apiFetch("/index", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target: "sample_repo" }),
      });
      if (!res.ok) {
        throw new Error(`Reset failed (${res.status})`);
      }
      setStats(await res.json());
      setQuery(PRESET_QUERIES[0].q);
      await runSearch(PRESET_QUERIES[0].q, mode);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to reset sample repository");
    } finally {
      setIndexing(false);
    }
  }

  function handleCopy(id: string, text: string) {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1500);
  }

  useEffect(() => {
    refreshStats();
    runSearch(PRESET_QUERIES[0].q, "hybrid_rerank");
    loadBenchmarks(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="min-h-screen bg-[#090d16] text-slate-100">
      {/* Header */}
      <header className="border-b border-slate-800/80 bg-[#0d1322]/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-col gap-4 px-6 py-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-500/20 text-indigo-400 ring-1 ring-indigo-500/40">
              <Code2 className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-lg font-semibold tracking-tight text-white">
                  CodeAtlas
                </h1>
                <span className="rounded-full bg-indigo-500/15 px-2.5 py-0.5 text-xs font-medium text-indigo-300 ring-1 ring-indigo-500/30">
                  Hybrid IR + Cross-Encoder
                </span>
              </div>
              <p className="text-xs text-slate-400">
                AST-Chunked BM25 + BGE-Small FAISS + Reciprocal Rank Fusion + MiniLM Reranker
              </p>
            </div>
          </div>

          {/* Live Index Telemetry */}
          {stats && (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 px-3 py-1.5 text-slate-300">
                <FolderGit2 className="h-3.5 w-3.5 text-emerald-400" />
                <strong className="text-white">{stats.source_label}</strong>
              </span>
              <span className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 px-3 py-1.5 text-slate-300">
                <Database className="h-3.5 w-3.5 text-sky-400" />
                {stats.total_files} files / {stats.total_chunks} chunks
              </span>
              <span className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 px-3 py-1.5 text-slate-300">
                <Cpu className="h-3.5 w-3.5 text-purple-400" />
                {stats.vector_dim}d FAISS
              </span>
              <span className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 px-3 py-1.5 text-slate-300">
                <Zap className="h-3.5 w-3.5 text-amber-400" />
                LRU Hit Rate: {(stats.response_cache.hit_rate * 100).toFixed(0)}%
              </span>
            </div>
          )}
        </div>

        {/* Navigation Tabs & Local Directory Indexer */}
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 border-t border-slate-800/60 px-6 py-2.5">
          <nav className="flex items-center gap-1">
            <button
              onClick={() => setActiveTab("search")}
              className={`flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-sm font-medium transition ${
                activeTab === "search"
                  ? "bg-indigo-600 text-white shadow-sm"
                  : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
              }`}
            >
              <Search className="h-4 w-4" />
              Search & Attribution
            </button>
            <button
              onClick={() => {
                setActiveTab("compare");
                runCompare();
              }}
              className={`flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-sm font-medium transition ${
                activeTab === "compare"
                  ? "bg-indigo-600 text-white shadow-sm"
                  : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
              }`}
            >
              <GitCompare className="h-4 w-4" />
              4-Mode Comparison
            </button>
            <button
              onClick={() => setActiveTab("benchmarks")}
              className={`flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-sm font-medium transition ${
                activeTab === "benchmarks"
                  ? "bg-indigo-600 text-white shadow-sm"
                  : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
              }`}
            >
              <BarChart3 className="h-4 w-4" />
              IR Benchmarks ({benchmarks?.total_queries ?? 38} Queries)
            </button>
          </nav>

          {/* Repo .zip Uploader */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              handleZipUpload(e.dataTransfer.files?.[0]);
            }}
            className={`flex items-center gap-2 rounded-xl border px-2.5 py-1 transition ${
              dragActive
                ? "border-indigo-400 bg-indigo-500/15"
                : "border-slate-800 bg-slate-900/60"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".zip"
              className="hidden"
              onChange={(e) => handleZipUpload(e.target.files?.[0])}
            />
            <button
              type="button"
              disabled={indexing}
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600/90 px-3 py-1 text-xs font-medium text-white transition hover:bg-indigo-500 disabled:opacity-40"
            >
              <Upload className="h-3.5 w-3.5" />
              {indexing ? "Indexing zip..." : "Upload Repo .zip"}
            </button>
            <span className="hidden text-[11px] text-slate-400 sm:inline">
              or drag & drop .zip
            </span>
            {stats?.source_label !== "sample_repo" && (
              <button
                type="button"
                disabled={indexing}
                onClick={handleResetSample}
                className="rounded-lg border border-indigo-500/40 bg-indigo-500/10 px-2.5 py-1 text-xs text-indigo-300 hover:bg-indigo-500/20"
              >
                Reset Sample
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-6 py-6">
        {error && (
          <div className="mb-4 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
            {error}
          </div>
        )}
        {uploadNotice && (
          <div className="mb-4 rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-200">
            {uploadNotice}
          </div>
        )}

        {/* Query Bar (shared for Search & Compare tabs) */}
        {activeTab !== "benchmarks" && (
          <section className="mb-6 rounded-2xl border border-slate-800 bg-[#0f172a]/80 p-5 shadow-lg">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (activeTab === "compare") {
                  runCompare();
                } else {
                  runSearch();
                }
              }}
              className="flex flex-col gap-3 md:flex-row"
            >
              <div className="relative flex-1">
                <Search className="absolute left-3.5 top-3.5 h-4 w-4 text-slate-400" />
                <input
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Search by natural language intent or exact symbol name..."
                  className="w-full rounded-xl border border-slate-700 bg-slate-950/90 py-3 pl-10 pr-4 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                />
              </div>

              {activeTab === "search" && (
                <select
                  value={mode}
                  onChange={(e) => {
                    const next = e.target.value as RetrievalMode;
                    setMode(next);
                    runSearch(query, next);
                  }}
                  className="rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:outline-none"
                >
                  {(Object.keys(MODE_META) as RetrievalMode[]).map((m) => (
                    <option key={m} value={m}>
                      {MODE_META[m].label}
                    </option>
                  ))}
                </select>
              )}

              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:outline-none"
              >
                <option value="all">All Languages</option>
                <option value="python">Python</option>
                <option value="typescript">TypeScript</option>
                <option value="markdown">Markdown</option>
              </select>

              {activeTab === "search" && (
                <select
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                  className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:outline-none"
                >
                  <option value={3}>Top 3</option>
                  <option value={5}>Top 5</option>
                  <option value={10}>Top 10</option>
                </select>
              )}

              <button
                type="submit"
                disabled={loading}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:opacity-50"
              >
                <Sparkles className="h-4 w-4" />
                {loading
                  ? "Running..."
                  : activeTab === "compare"
                  ? "Compare 4 Modes"
                  : "Search"}
              </button>
            </form>

            {/* Preset Stress-Test Queries (shown for sample_repo) */}
            {(!stats || stats.source_label === "sample_repo") ? (
              <div className="mt-3 flex flex-wrap items-center gap-2">
                <span className="text-xs font-medium text-slate-400">Try queries:</span>
                {PRESET_QUERIES.map((preset) => (
                  <button
                    key={preset.label}
                    onClick={() => {
                      setQuery(preset.q);
                      if (activeTab === "compare") {
                        runCompare(preset.q);
                      } else {
                        runSearch(preset.q, mode);
                      }
                    }}
                    className="rounded-lg border border-slate-700/80 bg-slate-900/90 px-2.5 py-1 text-xs text-slate-300 transition hover:border-indigo-500/60 hover:text-white"
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            ) : (
              <p className="mt-3 text-xs text-slate-400">
                Searching uploaded archive <strong className="text-slate-200">{stats.source_label}</strong> — query by function name, error/header string, or natural-language intent.
              </p>
            )}
          </section>
        )}

        {/* TAB 1: SEARCH & ATTRIBUTION */}
        {activeTab === "search" && searchResp && (
          <div className="space-y-4">
            {/* Stage Latency Telemetry */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-2.5 text-xs">
              <div className="flex items-center gap-2 text-slate-300">
                <Activity className="h-4 w-4 text-indigo-400" />
                <span>
                  Mode: <strong className="text-white">{MODE_META[searchResp.mode].label}</strong>
                </span>
                <span className="text-slate-600">|</span>
                <span>{MODE_META[searchResp.mode].desc}</span>
              </div>
              <div className="flex flex-wrap items-center gap-2 font-mono">
                <span className="rounded bg-slate-800 px-2 py-0.5 text-sky-300">
                  BM25: {searchResp.timings_ms.bm25_ms}ms
                </span>
                <span className="rounded bg-slate-800 px-2 py-0.5 text-purple-300">
                  FAISS: {searchResp.timings_ms.dense_ms}ms
                </span>
                <span className="rounded bg-slate-800 px-2 py-0.5 text-teal-300">
                  RRF: {searchResp.timings_ms.rrf_ms}ms
                </span>
                <span className="rounded bg-slate-800 px-2 py-0.5 text-amber-300">
                  Rerank: {searchResp.timings_ms.rerank_ms}ms
                </span>
                <span className="rounded bg-indigo-500/20 px-2 py-0.5 font-semibold text-indigo-200 ring-1 ring-indigo-500/40">
                  Total: {searchResp.timings_ms.total_ms}ms
                  {searchResp.cache_hit ? " (CACHE HIT)" : ""}
                </span>
              </div>
            </div>

            {/* Result Cards */}
            {searchResp.results.length === 0 ? (
              <div className="rounded-2xl border border-slate-800 bg-slate-900/40 p-10 text-center text-sm text-slate-400">
                No matching chunks found for this query and filter.
              </div>
            ) : (
              searchResp.results.map((item) => (
                <article
                  key={item.chunk_id}
                  className="overflow-hidden rounded-2xl border border-slate-800 bg-[#0d1424] shadow-md transition hover:border-slate-700"
                >
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 bg-slate-900/60 px-4 py-3">
                    <div className="flex flex-wrap items-center gap-2.5">
                      <span className="flex h-6 w-6 items-center justify-center rounded-md bg-indigo-600 text-xs font-bold text-white">
                        #{item.rank}
                      </span>
                      <span className="font-mono text-sm font-semibold text-white">
                        {item.symbol_name}
                      </span>
                      <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-slate-300">
                        {item.file_path}:{item.start_line}-{item.end_line}
                      </span>
                      <span className="rounded-full bg-slate-800 px-2 py-0.5 text-xs uppercase text-slate-400">
                        {item.language}
                      </span>
                    </div>

                    {/* Attribution Pills */}
                    <div className="flex flex-wrap items-center gap-1.5 font-mono text-xs">
                      {item.bm25_rank !== null && (
                        <span className="rounded bg-sky-500/15 px-2 py-0.5 text-sky-300 ring-1 ring-sky-500/30">
                          BM25 #{item.bm25_rank} ({item.bm25_score?.toFixed(2)})
                        </span>
                      )}
                      {item.dense_rank !== null && (
                        <span className="rounded bg-purple-500/15 px-2 py-0.5 text-purple-300 ring-1 ring-purple-500/30">
                          Dense #{item.dense_rank} ({item.dense_score?.toFixed(3)})
                        </span>
                      )}
                      {item.rrf_score !== null && (
                        <span className="rounded bg-teal-500/15 px-2 py-0.5 text-teal-300 ring-1 ring-teal-500/30">
                          RRF {item.rrf_score.toFixed(4)}
                        </span>
                      )}
                      {item.rerank_prob !== null && (
                        <span className="rounded bg-amber-500/15 px-2 py-0.5 font-semibold text-amber-300 ring-1 ring-amber-500/30">
                          Cross-Encoder {(item.rerank_prob * 100).toFixed(1)}%
                        </span>
                      )}
                      <button
                        onClick={() => handleCopy(item.chunk_id, item.content)}
                        className="ml-1 rounded border border-slate-700 bg-slate-800 p-1 text-slate-300 hover:text-white"
                        title="Copy snippet"
                      >
                        {copiedId === item.chunk_id ? (
                          <Check className="h-3.5 w-3.5 text-emerald-400" />
                        ) : (
                          <Copy className="h-3.5 w-3.5" />
                        )}
                      </button>
                    </div>
                  </div>

                  {item.docstring && (
                    <div className="border-b border-slate-800/50 bg-slate-950/30 px-4 py-2 text-xs text-slate-300">
                      {item.docstring}
                    </div>
                  )}

                  <pre className="max-h-72 overflow-x-auto bg-[#070b13] p-4 font-mono text-xs leading-relaxed text-slate-200">
                    <code>{item.content}</code>
                  </pre>
                </article>
              ))
            )}
          </div>
        )}

        {/* TAB 2: 4-MODE SIDE-BY-SIDE COMPARISON */}
        {activeTab === "compare" && compareResp && (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
            {(["bm25", "dense", "hybrid_rrf", "hybrid_rerank"] as RetrievalMode[]).map(
              (m) => {
                const resp = compareResp[m];
                if (!resp) return null;
                return (
                  <div
                    key={m}
                    className="flex flex-col rounded-2xl border border-slate-800 bg-[#0d1424]"
                  >
                    <div className="border-b border-slate-800 bg-slate-900/70 p-3.5">
                      <div className="flex items-center justify-between gap-2">
                        <h3 className="text-sm font-semibold text-white">
                          {MODE_META[m].label}
                        </h3>
                        <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-indigo-300">
                          {resp.timings_ms.total_ms}ms
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-slate-400">{MODE_META[m].desc}</p>
                    </div>

                    <div className="flex-1 space-y-2.5 p-3">
                      {resp.results.length === 0 ? (
                        <p className="py-6 text-center text-xs text-slate-500">
                          No hits (lexical mismatch)
                        </p>
                      ) : (
                        resp.results.map((r) => (
                          <div
                            key={`${m}-${r.chunk_id}`}
                            className="rounded-xl border border-slate-800/90 bg-slate-950/80 p-3"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-mono text-xs font-semibold text-indigo-300">
                                #{r.rank} {r.symbol_name}
                              </span>
                              <span className="font-mono text-[11px] text-slate-400">
                                {r.final_score.toFixed(4)}
                              </span>
                            </div>
                            <div className="mt-1 truncate font-mono text-[11px] text-slate-500">
                              {r.file_path}:{r.start_line}
                            </div>
                            {r.docstring && (
                              <p className="mt-1.5 line-clamp-2 text-xs text-slate-300">
                                {r.docstring}
                              </p>
                            )}
                          </div>
                        ))
                      )}
                    </div>
                  </div>
                );
              }
            )}
          </div>
        )}

        {/* TAB 3: BENCHMARKS */}
        {activeTab === "benchmarks" && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800 bg-[#0d1424] p-5">
              <div>
                <h2 className="text-base font-semibold text-white">
                  Offline Retrieval Ablation Benchmark
                </h2>
                <p className="mt-1 text-xs text-slate-400">
                  Evaluated with caching disabled across lexical, semantic paraphrase, and lookalike disambiguation queries.
                </p>
              </div>
              <button
                onClick={() => loadBenchmarks(true)}
                disabled={benchLoading}
                className="rounded-xl bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                {benchLoading ? "Evaluating all 4 modes..." : "Re-Run Live Benchmark"}
              </button>
            </div>

            {benchmarks && (
              <>
                {/* Metrics Comparison Table */}
                <div className="overflow-x-auto rounded-2xl border border-slate-800 bg-[#0d1424]">
                  <table className="w-full text-left text-sm">
                    <thead className="border-b border-slate-800 bg-slate-900/70 text-xs uppercase text-slate-400">
                      <tr>
                        <th className="px-4 py-3">Retrieval Mode</th>
                        <th className="px-4 py-3">MRR@10</th>
                        <th className="px-4 py-3">Recall@5</th>
                        <th className="px-4 py-3">Recall@10</th>
                        <th className="px-4 py-3">NDCG@10</th>
                        <th className="px-4 py-3">MAP@10</th>
                        <th className="px-4 py-3">p50 Latency</th>
                        <th className="px-4 py-3">p95 Latency</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70 font-mono text-xs">
                      {benchmarks.modes.map((row) => {
                        const isBest = row.mode === "hybrid_rerank";
                        return (
                          <tr
                            key={row.mode}
                            className={
                              isBest ? "bg-indigo-500/10 text-white" : "text-slate-300"
                            }
                          >
                            <td className="px-4 py-3 font-sans font-medium">
                              {MODE_META[row.mode]?.label || row.mode}
                            </td>
                            <td className="px-4 py-3 font-semibold text-emerald-300">
                              {row.mrr_at_10.toFixed(4)}
                            </td>
                            <td className="px-4 py-3">{row.recall_at_5.toFixed(4)}</td>
                            <td className="px-4 py-3">{row.recall_at_10.toFixed(4)}</td>
                            <td className="px-4 py-3 font-semibold text-sky-300">
                              {row.ndcg_at_10.toFixed(4)}
                            </td>
                            <td className="px-4 py-3">{row.map_at_10.toFixed(4)}</td>
                            <td className="px-4 py-3">{row.p50_latency_ms} ms</td>
                            <td className="px-4 py-3">{row.p95_latency_ms} ms</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {/* Visual Bar Comparison by Metric */}
                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  {(
                    [
                      { key: "mrr_at_10", title: "MRR@10 (Top-1 Precision)" },
                      { key: "ndcg_at_10", title: "NDCG@10 (Graded Ranking Quality)" },
                    ] as const
                  ).map((metric) => (
                    <div
                      key={metric.key}
                      className="rounded-2xl border border-slate-800 bg-[#0d1424] p-5"
                    >
                      <h3 className="mb-4 text-sm font-semibold text-white">
                        {metric.title}
                      </h3>
                      <div className="space-y-3">
                        {benchmarks.modes.map((m) => {
                          const val = m[metric.key];
                          return (
                            <div key={`${metric.key}-${m.mode}`}>
                              <div className="mb-1 flex justify-between text-xs">
                                <span className="text-slate-300">
                                  {MODE_META[m.mode]?.label || m.mode}
                                </span>
                                <span className="font-mono text-white">
                                  {(val * 100).toFixed(1)}%
                                </span>
                              </div>
                              <div className="h-2.5 overflow-hidden rounded-full bg-slate-800">
                                <div
                                  className={`h-full rounded-full ${
                                    m.mode === "hybrid_rerank"
                                      ? "bg-indigo-500"
                                      : m.mode === "hybrid_rrf"
                                      ? "bg-teal-500"
                                      : m.mode === "dense"
                                      ? "bg-purple-500"
                                      : "bg-sky-500"
                                  }`}
                                  style={{ width: `${Math.min(100, val * 100)}%` }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  ))}
                </div>

                {/* Category Breakdown */}
                <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                  {["lexical", "semantic", "disambiguation"].map((cat) => (
                    <div
                      key={cat}
                      className="rounded-2xl border border-slate-800 bg-[#0d1424] p-4"
                    >
                      <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-indigo-300">
                        Category: {cat}
                      </h3>
                      <div className="space-y-2 text-xs">
                        {benchmarks.modes.map((m) => {
                          const c = m.by_category[cat];
                          if (!c) return null;
                          return (
                            <div
                              key={`${cat}-${m.mode}`}
                              className="flex items-center justify-between rounded-lg bg-slate-900/70 px-3 py-2"
                            >
                              <span className="text-slate-300">{m.mode}</span>
                              <span className="font-mono text-white">
                                MRR {c.mrr_at_10.toFixed(3)} · R@10{" "}
                                {c.recall_at_10.toFixed(2)}
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
