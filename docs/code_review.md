# SumSaar — Comprehensive Code Review

**Date:** 2026-12-23  
**Scope:** Full-stack audit across `sumsaar/` (ingestion, NLP, LLM, search), `sumsaar/webserver/` (Django + DRF + Celery), `sumsaar/frontend/` (React + Bootstrap 5 SPA), and `docker/` (Dockerfiles, Compose, dependencies, tests).

---

## 1. Executive Summary

SumSaar has a clean, well-separated architectural foundation: unified PostgreSQL 18 + `pgvector` (`HnswIndex` + GIN `SearchVectorField`), CPU-offloaded FastEmbed ONNX + `spaCy` NER, isolated `ingestion` and `llm` (`concurrency=1`) Celery queues, DB-backed `DataSource`s, and a responsive light/dark React + Bootstrap 5 UI.

However, rapid iteration across Phases 0–5 left **several concrete bugs**, **one major N+1 query bottleneck**, **half-wired UI-to-backend features**, **a 1,850-line frontend monolith**, **unused ML/plotting bloat in Docker**, and **zero test coverage on the core pipeline and frontend**.

---

## 2. Bugs & Broken / Incomplete Wiring (High Priority)

### 2.1 Live Article Citations Point to Wrong / Empty `RawArticle`s
* **Where:** [App.jsx](file:///home/anshul/llm/SumSaar/sumsaar/frontend/src/App.jsx#L103-L116), [articles.py](file:///home/anshul/llm/SumSaar/sumsaar/webserver/chitrapat/serializers/articles.py)
* **Issue:** `SynthesizedArticle.sources` stores a list of URL strings, and `App.jsx` maps them blindly to `{ id: idx + 1, raw_article_id: idx + 1, cached_text: '' }`. Clicking **Cached Entry** on a live article either fails or opens an empty modal because `idx + 1` is an array index, not the `RawArticle.id` in PostgreSQL, and `cached_text` is never fetched from `/api/raw-articles/<id>/`.
* **Fix:** Have `SynthesizedArticleDetailSerializer` resolve matching `RawArticle` rows by `url__in=obj.sources` and return `[{ id, url, title, source_type, published_at }]`, and have `CachedSourceModal` fetch `/api/raw-articles/<id>/` on open.

### 2.2 Newly Added `DataSource` Uses Fake Timestamp ID (`Date.now()`)
* **Where:** [App.jsx](file:///home/anshul/llm/SumSaar/sumsaar/frontend/src/App.jsx#L199-L216), [App.jsx](file:///home/anshul/llm/SumSaar/sumsaar/frontend/src/App.jsx#L406-L409)
* **Issue:** `handleAddSource` inserts a local item with `id: Date.now()` and calls `api.createSource(newFeed)` fire-and-forget. Immediately clicking **Edit**, **Fetch**, **Explore**, or **Delete** on that new source sends the timestamp ID to Django and fails with `404`.
* **Fix:** `await api.createSource(newFeed)` and insert the returned server object (with real PostgreSQL `id`) into state, showing an error alert if creation fails.

### 2.3 Frontend Hybrid Search Never Calls `/api/search/`
* **Where:** [App.jsx](file:///home/anshul/llm/SumSaar/sumsaar/frontend/src/App.jsx), [ReaderFeed.jsx](file:///home/anshul/llm/SumSaar/sumsaar/frontend/src/components/ReaderFeed.jsx)
* **Issue:** Typing into the navbar search box filters only the first 50 in-memory `stories` in `ReaderFeed.jsx`; `api.searchArticles(q)` (`GET /api/search/?q=...`) is defined in `client.js` but never invoked.
* **Fix:** Debounce `searchQuery` in `App.jsx` (when `apiConnected === true`) and call `api.searchArticles(q)`, displaying the server's RRF-ranked results.

### 2.4 `Config & Schedules` Knobs Are UI-Only (Except Retention Days)
* **Where:** [OpsConsole.jsx](file:///home/anshul/llm/SumSaar/sumsaar/frontend/src/components/OpsConsole.jsx), [pipeline.py](file:///home/anshul/llm/SumSaar/sumsaar/pipeline.py), [llm.py](file:///home/anshul/llm/SumSaar/sumsaar/llm.py)
* **Issue:** `OpsConsole.jsx` exposes sliders/inputs for `similarityThreshold`, `searchWindowHours`, `openaiBaseUrl`, `summaryLlm`, `reasoningLevel`, and **Per-Role LLM Endpoint Overrides**, but clicking **Save Configuration** only persists `RAW_ARTICLE_RETENTION_DAYS` and `beatConfigs`. `pipeline.py` and `llm.py` still read static env vars from `sumsaar/settings.py`.
* **Fix:** Persist all runtime knobs in `RuntimeConfig` via `/api/config/`, and add a lightweight cached `get_runtime_setting(key, default)` helper used by `pipeline.py` and `llm.py`.

### 2.5 `ClusterActionView` `resynthesize` Ignores Cluster `pk`
* **Where:** [operations.py](file:///home/anshul/llm/SumSaar/sumsaar/webserver/chitrapat/views/operations.py#L173-L178)
* **Issue:** `POST /api/clusters/<pk>/resynthesize/` calls `resynthesize_developing_clusters.delay()` globally (processing up to 20 arbitrary developing clusters) instead of re-synthesizing cluster `pk`.
* **Fix:** Accept an optional `cluster_id=None` argument in `resynthesize_developing_clusters(cluster_id=None)`.

---

## 3. Performance & Scalability Issues

### 3.1 N+1 Query Explosion in `DataSourceSerializer`
* **Where:** [operations.py](file:///home/anshul/llm/SumSaar/sumsaar/webserver/chitrapat/serializers/operations.py#L28-L105)
* **Issue:** `get_avg_latency_ms`, `get_stage_counts`, `get_error_breakdown`, and `get_health` each issue fresh `PipelineEvent` / `RawArticle` queries per `DataSource` (~9 queries × N feeds). With 50 feeds, `GET /api/sources/` fires ~450 SQL queries on every page load.
* **Fix:** Pre-aggregate 24h `PipelineEvent` and `RawArticle` counts in 2 grouped queries inside `DataSourceListCreateView.list()` (or pass a precomputed telemetry map via serializer `context`).

### 3.2 `hybrid_search()` Bypasses the `search_vector` GIN Index
* **Where:** [search.py](file:///home/anshul/llm/SumSaar/sumsaar/search.py#L22-L27)
* **Issue:** `SearchRank(SearchVector('headline', 'content'), search_query)` recomputes `to_tsvector` for every row on every query instead of using the indexed `search_vector` column (`synth_search_vector_gin`). Also, `SynthesizedArticleListView` (`headline__icontains`) and `DataSourceArticlesView` (`url__icontains | source_data__title__icontains`) do unindexed `ILIKE '%...%'` scans.
* **Fix:** Query `SearchRank('search_vector', search_query)` directly (backfilling any null `search_vector` rows via a migration or management command).

---

## 4. Missed 'Obvious' Features

1. **No Authentication / Login Flow or User Persistence:** `UserProfile` (`followed_topics`, `excluded_topics`, `interest_vector`) and `UserInteraction` (`like`, `bookmark`) exist in `models/users.py`, and `OPS_REQUIRE_AUTH` exists in `views/operations.py`, but there are no `/api/auth/` endpoints and no login UI. Reader likes, bookmarks, followed stories, and topic preferences are purely in-memory in `App.jsx` and lost on refresh.
2. **Topics & `lead_image` Missing from `SynthesizedArticle` Model:** `App.jsx` hardcodes `topics: ['General']` on every live article, and `SynthesizedArticle` has no `topics` or `lead_image` JSONField—so topic filtering, `Representational` image badges, and **Set Lead Img** in Cluster Workbench only work on mock data.
3. **Django Admin (`chitrapat/admin.py`) Is Empty:** Registering `DataSource`, `RawArticle`, `StoryCluster`, `SynthesizedArticle`, `PipelineEvent`, and `RuntimeConfig` in `admin.py` gives immediate fallback inspection/editing.
4. **Cluster Split / Merge Endpoints Missing:** **Split / Merge** in `OpsConsole.jsx` only displays a notification toast; no backend endpoints exist yet.
5. **Sources Table Lacks Search & Pagination:** Unlike **Story Clusters** and **LLM Jobs**, **Sources** renders all rows at once with no search box or pagination.

---

## 5. Refactor Opportunities & Bloat

1. **`OpsConsole.jsx` Monolith (1,850 lines):** Combines 6 distinct tabs, 4 modals, polling effects, and state management in one file (contravening `AGENTS.md`). Split into `ops/` subcomponents (`OverviewTab.jsx`, `SourcesTab.jsx`, `WorkbenchTab.jsx`, `JobsTab.jsx`, `AnalyticsTab.jsx`, `ConfigTab.jsx`, `SourceInspectorModal.jsx`).
2. **Dead / Unused Heavy Dependencies in `docker/requirements.txt`:**
   - `ollama`, `seaborn`, `matplotlib`, `scikit-learn`, `gensim`, `pandas`, `nltk` (plus `COPY nltk_data` in both `Django_Dockerfile` and `Celery_Dockerfile`) are **not used** by the live pipeline—only by the old experimental script [pipeline2.py](file:///home/anshul/llm/SumSaar/sumsaar/pipeline2.py). Removing them will cut image size and build time substantially.
   - `Crawl4Ai` in [crawler.py](file:///home/anshul/llm/SumSaar/sumsaar/crawler.py#L13-L30) is unused legacy code (not imported anywhere).
   - `Django_Dockerfile` installs `playwright`, `trafilatura`, `fastembed`, `spacy` even though only Celery workers run extraction/NLP—splitting `requirements-django.txt` and `requirements-celery.txt` keeps the web container lean.
3. **In-Memory vs Server Pagination Mismatch in `App.jsx`:** `App.jsx` fetches `page_size: 50` articles once on mount and paginates client-side, which breaks once >50 articles exist.

---

## 6. Test Coverage Audit

* **Current State:** 9 fast Django tests (`0.12–0.26s` in Docker) in [tests.py](file:///home/anshul/llm/SumSaar/sumsaar/webserver/chitrapat/tests.py), **0** frontend tests (`vitest` / `@testing-library/react`).
* **Critical Untested Paths:**
  1. `sumsaar/pipeline.py::process_incoming_article` (new story creation, merge into existing cluster, L3 rejection branching, `ClusterEntity` syncing).
  2. `sumsaar/nlp/verifier.py::verify_event_match` (location conflict rejection & Jaccard threshold).
  3. `sumsaar/search.py::hybrid_search` (real PostgreSQL `tsvector` + `pgvector` RRF query execution—currently mocked in `APIEndpointTests`).
  4. `sumsaar/rss.py::ingest_source` (watermark skipping, `RateLimiter` throttling, `get_or_create` deduplication).
  5. `chitrapat/tasks.py::archive_expired_raw_articles` & `resynthesize_developing_clusters`.
  6. Management commands (`seed_datasources`, `reembed_vectors`).
  7. Frontend unit/smoke tests (zero automated tests in `sumsaar/frontend/`).

---

## 7. Prioritized Action Plan

1. **Fix Data Integrity & UX Bugs (Quick Wins):**
   - Fix `DataSourceSerializer` N+1 queries (bulk 24h aggregation).
   - Return real `RawArticle` metadata in `SynthesizedArticleDetailSerializer` + fetch `/api/raw-articles/<id>/` in `CachedSourceModal`.
   - `await api.createSource()` in `App.jsx` so new sources get their real DB `id`.
   - Wire `searchQuery` to `api.searchArticles(q)` and `search.py` to `SearchRank('search_vector', ...)`.
2. **Persist Missing Model Fields & Auth:**
   - Add `topics` & `lead_image` to `SynthesizedArticle`, `UserInteraction` / `UserProfile` API endpoints + login flow, and register models in `admin.py`.
3. **De-bloat & Refactor:**
   - Split `OpsConsole.jsx` into per-tab components.
   - Archive/remove `pipeline2.py` + `Crawl4Ai` and prune unused ML/plotting packages (`seaborn`, `matplotlib`, `gensim`, `scikit-learn`, `pandas`, `nltk`, `ollama`) from `docker/requirements.txt`.
4. **Expand Test Coverage:**
   - Add mocked unit tests for `process_incoming_article`, `verify_event_match`, `ingest_source`, `archive_expired_raw_articles`, and an unmocked PostgreSQL RRF test for `hybrid_search`.
