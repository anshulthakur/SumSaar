# SumSaar Architecture & Pipeline Reference

## 1. System Overview
**SumSaar** is an incremental news aggregation, semantic clustering, and multi-source synthesis platform. Instead of listing raw links, it ingests articles from RSS, Reddit, Twitter/Nitter, and Web sources, groups related reports into evolving `StoryCluster`s, and synthesizes a unified, cited narrative (`SynthesizedArticle`) with a chronological fact timeline (`facts_timeline`).

```
  DataSource (DB) ──▶ [ingestion queue, c=4] ──▶ RawArticle (Hot JSONB / .json.gz Cold Archive)
                             │
                             ▼
                      [llm queue, c=1]
                             │
         ┌───────────────────┴───────────────────┐
         ▼                                       ▼
   L2: FastEmbed CPU                      L3: spaCy NER +
   bge-small-en-v1.5 +                    bge-reranker-base
   pgvector HNSW Search                   (Batched Verification)
         │                                       │
         └───────────────────┬───────────────────┘
                             ▼
           LLM Synthesis (OpenAI SDK → Ollama / OpenAI-compatible)
           • New Story: Summarizer ([1], [2] inline citations)
           • Update: Step 1 FactExtractor → Step 2 TimelineReconciler → Step 3 StoryUpdater
           • Compaction / QC: Primary RawArticle re-synthesis
                             │
                             ▼
     PostgreSQL 18 (StoryCluster, SynthesizedArticle, ClusterEntity, ArticleVector)
                             │
                             ▼
       Django + DRF API ──▶ React + Bootstrap 5 SPA (Reader + Ops Console)
```

---

## 2. Data Architecture (Unified PostgreSQL 18 + pgvector)
SumSaar uses PostgreSQL 18 with `JSONB`, `GIN` full-text `SearchVectorField`, and `pgvector` `HnswIndex` for ACID-compliant storage and hybrid retrieval.

### 2.1 Ingestion & Staging Layer (`chitrapat/models/ingestion.py`)
* **`DataSource`**: DB-backed feed registry (`rss`, `reddit`, `twitter`, `web`) with `is_active`, `is_blacklisted`, `rate_limit_rpm`, `last_watermark`, and `config`.
* **`RawArticle`**: Staging store for fetched items (`url` unique, `source_type`, `source_data` JSONB, `fetched_at` indexed, `is_archived`, `archive_uri`).
  * `get_content()` transparently reads from hot `source_data` or cold gzipped JSON (`raw_articles/{id // 1000}/{id}.json.gz`).
  * **Retention Policy**: Configurable via `RAW_ARTICLE_RETENTION_DAYS` (`RuntimeConfig` / env, default `7` days).

### 2.2 Synthesis & Clustering Layer (`chitrapat/models/synthesis.py`)
* **`StoryCluster`**: Event container with:
  * `status`: `developing`, `settled`, `archived`, `merged` (indexed with `last_updated`).
    * `merged` is reserved exclusively for duplicate clusters absorbed into another cluster (excluded from feeds, search, and matching).
    * `settled` / `archived` clusters automatically re-open to `developing` if a new matching report arrives.
  * `horizon`: `breaking` (48–72h window) or `long_running` (180-day window).
* **`ClusterEntity`**: Normalized `spaCy` NER entities (`GPE`, `EVENT`, `LOC`, `ORG`, `PERSON`, `NORP`, `PRODUCT`, `MONEY`) per cluster.
* **`SynthesizedArticle`**: User-facing synthesis with `headline`, `content` (with `[1]`, `[2]` inline citations), `topics`, `lead_image` (`url`, `caption`, `credit`, `is_representational`), `facts_timeline` (chronologically normalized via `sumsaar/timeline.py`), `sources` (ordered URL list), and `search_vector` (`GIN` index).
* **`ArticleVector`**: 384-dim `VectorField` (`BAAI/bge-small-en-v1.5`) with `HnswIndex` (`vector_cosine_ops`).

### 2.3 Operations & User Layer (`chitrapat/models/operations.py`, `users.py`)
* **`PipelineEvent`**: Per-stage telemetry (`fetch`, `extract`, `dedup`, `cluster`, `llm`, `archive`), `outcome` (`ok`, `dropped`, `error`), `error_code`, `duration_ms`, and `detail`.
* **`RuntimeConfig`**: DB-backed runtime knobs cached in-memory with a 30s TTL (`sumsaar/runtime_config.py`).
* **`UserProfile`**: `followed_topics`, `excluded_topics`, `interest_vector` (384-dim), and `ui_preferences` (strict Pydantic `extra='forbid'` schema for `page_size`, `default_sort`, `theme`, `topic_rank_mode`).
* **`UserInteraction`**: Indexed engagement signals (`like`, `bookmark`, `follow`, `click`).

---

## 3. Celery Queues & Pipeline Stages

Workers are isolated onto two queues so slow LLM inference never blocks feed ingestion:
* **`ingestion` queue (`concurrency=4`)**: `fetch_articles_task`, `archive_expired_raw_articles`
* **`llm` queue (`concurrency=1`)**: `process_item_task`, `compact_developing_clusters`, `resynthesize_developing_clusters`
* **Celery Beat**: `DatabaseScheduler` (`django-celery-beat`), installed with schedules disabled by default and toggleable from **Ops Console → Config & Schedules**.

### 3.1 Ingestion (`sumsaar/rss.py`, `sumsaar/crawler.py`, `sumsaar/ingestion/`)
1. **Rate Limiting**: Atomic fixed-window per-minute Redis Lua limiter (`RedisRateLimiter` in `sumsaar/ingestion/rate_limiter.py`) per source and per target domain.
2. **Feed Parsing**: Supports RSS/Atom (`feedparser`), Reddit `.json` listings, Twitter/Nitter RSS, and direct `web` pages. Entries are sorted newest-first so oldest-first feeds do not starve recent news.
3. **L1 URL Pre-Deduplication**: Bulk-checks `RawArticle.objects.filter(url__in=...)` before scraping any article body.
4. **Content Extraction**: Uses RSS body if substantial (`>= 250` chars), else `trafilatura.fetch_url` + `extract`, falling back to a reused thread-local remote Playwright browser (`ws://playwright:3000?ws=1`) with `page.route` blocking images/fonts/stylesheets.
5. **Lead Image Extraction**: `extract_lead_image()` filters tracking pixels/logos and flags representational/file photos (`is_representational`).

### 3.2 Semantic Matching & L3 Verification (`sumsaar/pipeline.py`, `sumsaar/nlp/`)
1. **CPU Embedding**: `BAAI/bge-small-en-v1.5` via FastEmbed ONNX (`embed_text` / `embed_texts`) keeps GPU VRAM reserved for the LLM.
2. **L2 Retrieval**: Tiered `pgvector` HNSW cosine distance search (`CosineDistance < dist_threshold`, excluding `merged` clusters).
3. **L3 Verification Gate (`verify_event_matches_batch`)**:
   * Extracts `spaCy` entities once for the incoming article (excluding `DATE` from Jaccard overlap).
   * Rejects explicit location conflicts (`GPE`/`LOC` mismatch with low Jaccard).
   * Batches `BAAI/bge-reranker-base` cross-encoder scoring across eligible HNSW candidates.
   * Logs `PipelineEvent(stage='cluster', duration_ms=...)` before starting LLM synthesis.

### 3.3 LLM Synthesis & Compaction (`sumsaar/llm.py`, `sumsaar/pipeline.py`)
* **Client Pooling & Endpoint Guards**: `LLM` pools `OpenAI` clients by `(base_url, api_key)`, caches `RuntimeConfig` (30s TTL), guards Ollama-only `extra_body` (`keep_alive`, `num_ctx`, `repeat_penalty=1.12`, `think`), passes `reasoning_effort='none'` when `reasoning_level == 'off'`, and uses `max_retries=0` (delegating retries to Celery).
* **New Story**: `Summarizer` generates `LLMArticle` (`title`, `content` with `[1]` citations, `keywords`, `facts_timeline`).
* **Incremental Update (3-Step Extract → Reconcile → Synthesize)**:
  1. **Step 1 — `FactExtractor`**: Extracts dated events (anchoring relative dates to `Published Date`) and timeless background/context facts (`timestamp=""`), with Python deterministically stamping `fact.source = raw_article.url`.
  2. **Step 2 — `TimelineReconciler` + `sumsaar/timeline.py`**: Reconciles existing facts with new facts, resolving contradictions (`conflict_resolved=True`) while preserving `source` URLs, and separating chronological events from timeless context (`split_dated_and_context_facts`).
  3. **Step 3 — `StoryUpdater`**: Receives `Numbered Sources`, the `[n]`-tagged **Reconciled Chronological Timeline**, and **Background & Context Facts** (`format_tagged_facts`) to synthesize a rich, longer-form narrative without losing `[1]`, `[2]` inline citations.
* **Developing Cluster Compaction (`compact_developing_clusters`)**: Periodically finds overlapping `developing` clusters, re-synthesizes from primary `RawArticle` texts (`resynthesize_cluster_article`) to avoid summary-of-summary drift, merges entities/timelines/best non-representational image, and marks absorbed duplicates `'merged'`. Quiet clusters are auto-settled via `settle_stale_developing_clusters()`.

### 3.4 Cold Archival (`chitrapat/tasks.py`, `sumsaar/ingestion/storage.py`)
* `archive_expired_raw_articles` batches expired `RawArticle`s (200 per `bulk_update`), writes gzipped JSON to sharded paths (`raw_articles/{id // 1000}/{id}.json.gz`), trims hot `source_data` to lightweight metadata (`title`, `date`, `feed_id`, `lead_image`, `image_caption`, `is_representational`), and records `PipelineEvent(stage='archive', duration_ms=...)`.

---

## 4. Search, API & Frontend (`sumsaar/search.py`, `chitrapat/`, `sumsaar/frontend/`)
* **Hybrid Search**: Combines PostgreSQL full-text `SearchQuery(..., search_type='websearch')` and `pgvector` HNSW cosine similarity using **Reciprocal Rank Fusion (RRF)**, returning `related_stories` on article detail pages.
* **Backend API Security & Performance**:
  * DRF `permissions.IsAdminUser` (staff-only) on ops/raw-article endpoints, `permissions.IsAuthenticated` on preferences/interactions, `ScopedRateThrottle` on login (`10/min`), `DevLanCsrfMiddleware`, bulk `RawArticle` loading + `cluster__entities` prefetching, and `DataSource` pagination.
* **Frontend SPA**: React + Bootstrap 5 (`light`/`dark` CSS variables from `src/index.css`) with:
  * **Reader Feed** (`Developing` vs `Fresh Wires`, topic search & `TOP_N_TOPICS`, server batch pagination, inline Follow/Mute topic controls).
  * **Article Detail** (interactive `[n]` inline citations, paginated timeline/sources/media sidebar, `CachedSourceModal`, related stories).
  * **Profile & For You** (`/profile`, `/for-you` topical sections, persistent `ui_preferences`).
  * **Staff Operations Console** (`/ops/*` with 24h **Avg / P95 / Max** stage latency & bottleneck detection, `DataSource` CRUD/bulk fetch/inspector, `Cluster Workbench` with server-side search/sort/filter, interactive SVG `ClusterGraph`, `Split / Merge`, `Set Lead Img`, and `LLM Jobs` monitor).

---

## 5. Observability & MLOps (`docker/docker-compose.yml`)
* **Native Telemetry**: `PipelineEvent` captures per-stage outcomes and `duration_ms`; `PipelineOverviewView` aggregates 24h `avg_ms`, `p50_ms`, `p95_ms`, and `max_ms` via PostgreSQL `percentile_cont`.
* **Optional `observability` Profile** (`docker compose --profile observability up -d`):
  * **Flower (`:5555`)**: Live Celery worker/queue inspection, task args, and revoke/retry controls (`CELERY_TASK_SEND_SENT_EVENT=True`, workers run with `-E`).
  * **Arize Phoenix (`:6006`)**: OpenTelemetry tracing via `sumsaar/telemetry.py` (`OpenAIInstrumentor` + `trace_span` on `process_incoming_article`), active when `OTEL_EXPORTER_OTLP_ENDPOINT` is set.
