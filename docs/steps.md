# SumSaar - Production-Ready Roadmap (8GB VRAM / 32GB RAM Desktop)

This file tracks the stepwise implementation plan to stabilize SumSaar and make it production-ready with SOTA open-source components sized for local desktop hardware (8GB VRAM, 32GB RAM). All testing and verification runs inside Docker containers.

## Phase 0: UI Mock Site & Design Anchor
- [x] **Build Responsive React + Bootstrap 5 Mock Site (`sumsaar/frontend/`)**:
    - [x] Scaffold Vite + React + Bootstrap 5 (`react-bootstrap`) with light/dark theme-aware CSS variables in `src/index.css`.
    - [x] Implement Reader UI views with realistic mock data (paginated story feed with lead images & `Representational` badges, topic filters, follow/unfollow, article detail with hero image, source media strip, `facts_timeline`, clickable inline citations opening cached `RawArticle` view with link to original page, hybrid search, like/bookmark).
    - [x] Implement Operations Console views with realistic mock data (pipeline overview with stage error breakdown, per-source health & stage-funnel monitor/logs + controls with `rss`/`reddit`/`twitter` source types, cluster & synthesis workbench with interactive cluster-entity-source graph view & lead-image selection, LLM job monitor, keyword analytics with selectable timeframes, Celery Beat schedule & pipeline knobs configurator).
    - [x] Verify responsive layout on both desktop and mobile browser viewports and finalize design before starting Phase 1.

## Phase 1: Stabilize Core Django, DRF & Unified PostgreSQL/pgvector
- [x] **Retire Legacy Airflow & Remove MongoDB Routing**:
    - [x] Remove `airflow/`, `docker/docker-compose.airflow.yml`, and legacy Airflow `docker/Dockerfile`.
    - [x] Remove `DATABASE_ROUTERS` and `'mongo'` database config from `sumsaar/webserver/webserver/settings.py`.
    - [x] Remove `sumsaar/webserver/chitrapat/routers.py` and `mongo` service from `docker/docker-compose.yml`; set `django-migrate` to run `migrate` only.
- [x] **Sync Dependencies & Clean Migrations**:
    - [x] Add `pgvector`, `djangorestframework`, `django-cors-headers`, `trafilatura`, `fastembed`, and `django-celery-beat` to `docker/requirements.txt`.
    - [x] Delete the 4 legacy migrations (`0001`–`0004`) and create clean PostgreSQL migrations including `pgvector.django.VectorExtension()`, `HnswIndex` on `ArticleVector.embedding`, GIN `SearchVectorField` on `SynthesizedArticle`, `RawArticle` archival fields (`is_archived`, `archive_uri`), `StoryCluster.horizon` (`breaking`/`long_running`), `ClusterEntity` table, and `ArticleVector.embedding_model`.
- [x] **Fix Models, URLs & Expose DRF Baseline**:
    - [x] Fix `ArticleVector.__str__` (`title` → `headline`) and `chitrapat/urls.py` (`<int:feed_id>` mismatch).
    - [x] Replace broken template views in `sumsaar/webserver/chitrapat/views.py` with DRF API views and `/health` endpoint.
    - [x] Verify inside Docker: `docker compose run --rm django python manage.py check` passes with zero errors.

## Phase 2: Resilient Ingestion & Scheduling (Worker 1)
- [x] **SOTA Extraction, DB Sources & Pluggable Rate Limiting**:
    - [x] Remove `newspaper4k` from `docker/requirements.txt` and ensure `django` image has no Playwright binaries (only `celery-ingestion` connects to the `playwright` container).
    - [x] Integrate `trafilatura` as primary article extractor with remote Playwright (`scrape_with_playwright`) as JS fallback with strict timeouts and browser context cleanup.
    - [x] Move data sources (including blacklisted/paused state & `last_watermark`) from CSVs to a DB-backed `DataSource` model (with one-time CSV seed command and CRUD in Sources UI).
    - [x] Implement a generic, pluggable Redis-backed `RateLimiter` across all ingestion engines (`rss`, `reddit`, `twitter`, `web`) configurable per `DataSource`.
    - [x] Replace `rss.py` calendar-day `datefilter` with watermark-based incremental ingestion (timezone-aware and missing-`published` handling) and race-safe `RawArticle.objects.get_or_create`.
    - [x] Add crowdsourced source adapters (`reddit`, `twitter`) alongside `rss`/`web` (`source_type` on `RawArticle`).
    - [x] Extract `lead_image` + `image_caption` + `is_representational` flag during ingestion (deterministic junk-image filtering, zero VRAM) and rank cluster images using semantic image-vs-headline scoring (CPU ONNX CLIP/SigLIP).
- [x] **Automation & Configurable Cold Archival**:
    - [x] Add Celery Beat service to `docker/docker-compose.yml` with periodic tasks (`fetch_articles_task`, `resynthesize_developing_clusters`, `archive_expired_raw_articles`) installed **disabled by default** (toggleable from the UI).
    - [x] Implement configurable `N`-day (`RAW_ARTICLE_RETENTION_DAYS`) `RawArticle` cold archival (offload heavy payloads to pluggable `StorageBackend` with seamless `get_content()` retrieval).

## Phase 3: Hardware-Optimized SOTA Pipeline (Worker 2 — 8GB VRAM / 32GB RAM)
- [x] **CPU-Offloaded Embeddings & Reranking (Save VRAM for LLM)**:
    - [x] Replace per-call `SentenceTransformer('all-MiniLM-L6-v2')` in `sumsaar/pipeline.py` with a worker-level singleton using ONNX/FastEmbed (`BAAI/bge-small-en-v1.5`, 384-dim) on CPU behind a swappable embedder interface (`EMBEDDING_MODEL`/`EMBEDDING_DIM` + `reembed_vectors` command for future multilingual upgrade); drop/re-embed existing `ArticleVector` rows.
    - [x] Add a tiered time-window filter on `ArticleVector` search (48–72h for `breaking`, extended window + `ClusterEntity` matching for `long_running` multi-month stories) with explicit threshold (`CosineDistance < 0.20` / similarity ≥ 0.80) plus CPU cross-encoder (`BAAI/bge-reranker-base`) / spaCy NER verification gate (seeded from `pipeline2.py`) to prevent false story merges.
- [x] **VRAM-Safe LLM Synthesis (`qwen3.5:4b` via OpenAI SDK)**:
    - [x] Route all LLM calls through the `openai` SDK using a default endpoint (`OPENAI_BASE_URL=http://192.168.111.150:11434/v1`, `SUMMARY_LLM=qwen3.5:4b`, reasoning low/off, `num_ctx=8192`) with optional **per-role endpoint overrides** (`FactExtractor`, `Summarizer`, `StoryUpdater`) so different models/servers can be assigned per stage (and an external router like LiteLLM can plug in seamlessly later).
    - [x] Fix `response_format` in `LLM.generate()` to use proper OpenAI structured JSON schema parsing, remove error-swallowing (`Error` article persistence), and add structured `facts_timeline` conflict-resolution logic.
    - [x] Dedicate a separate Celery `llm` queue with `concurrency=1` so the LLM backend processes one synthesis job at a time without OOM/thrashing.

## Phase 4: Production Hardening, Search, Security & Verification
- [x] **Hybrid Search & Citations**:
    - [x] Implement hybrid search (PostgreSQL `tsvector` + `pgvector` cosine distance via Reciprocal Rank Fusion) and inline source citations in `SynthesizedArticle`.
- [x] **Security, Tests & Observability**:
    - [x] Env-var-ize `SECRET_KEY`, DB credentials, `DEBUG`, and `ALLOWED_HOSTS` in `webserver/settings.py`.
    - [x] Add unit and integration tests in `sumsaar/webserver/chitrapat/tests.py` (mocking LLM/feeds) and run inside Docker (`docker compose run --rm django python manage.py test`).
    - [x] Add Celery task retry/backoff policies, `PipelineEvent` log model (tracking `feed_id`, `source_type`, `stage`, `outcome`, `error_code`, `duration_ms`), `/health` endpoint, and Docker Compose healthchecks for `django`/`celery-worker`.

## Phase 5: Frontend Integration (React + Bootstrap 5 + DRF)
- [x] **Wire Mock Site to Live DRF API**:
    - [x] Connect Reader UI (paginated feed, topic filters, follow/unfollow, article detail with inline citations -> cached `RawArticle` view -> original URL & `facts_timeline`, hybrid search, like/bookmark → `UserInteraction`).
    - [x] Connect Operations Console (pipeline overview via polling + stage error breakdown, DB-backed `DataSource` health/stage-funnel/error-log & add/pause/blacklist/fetch controls, cluster & synthesis workbench with cluster-entity-source graph view + manual add/remove item to cluster, LLM job monitor from `PipelineEvent`, admin keyword analytics with timeframe selector, Celery Beat schedule toggles/builder & pipeline knobs configurator), gated to staff users.
    - [x] Add `frontend` service to `docker/docker-compose.yml` and verify end-to-end inside Docker on desktop and mobile browsers.

## Plan Alignment (completed 2026-12-23)
- [x] Reconciled `docs/steps.md` and `docs/plan/*` around: Docker-only testing, Ollama at `192.168.111.150:11434` with `qwen3.5:4b` (low/off reasoning), DRF API + responsive React + Bootstrap 5 SPA (no HTMX, no PWA for now), Airflow retirement, and `docs/review.md` corrections (consolidated `docs/production_plan.md` into `docs/plan/`).

## Code Review Remediation Backlog (from [docs/code_review.md](./code_review.md))

### A. Bugs & Broken Wiring
- [x] **Fix live article citations:** Resolve `RawArticle` metadata (`id`, `url`, `title`, `source_type`, `published_at`) in `SynthesizedArticleDetailSerializer` and fetch `/api/raw-articles/<id>/` in `CachedSourceModal`.
- [x] **Fix `createSource` ID mismatch:** `await api.createSource()` in `App.jsx` so new `DataSource`s use their real PostgreSQL `id`.
- [x] **Wire live hybrid search:** Debounce `searchQuery` in `App.jsx` and call `api.searchArticles(q)` (`/api/search/`).
- [x] **Wire `RuntimeConfig` knobs:** Persist all Config & Schedules knobs (`similarityThreshold`, `searchWindowHours`, `openaiBaseUrl`, `summaryLlm`, `reasoningLevel`, `roleEndpoints`) to `RuntimeConfig` and read them in `pipeline.py` / `llm.py`.
- [x] **Fix single-cluster re-synthesis:** Pass `cluster_id` in `ClusterActionView` (`resynthesize`) to `resynthesize_developing_clusters(cluster_id=...)`.

### B. Performance Optimizations
- [x] **Eliminate `DataSourceSerializer` N+1 queries:** Bulk-aggregate 24h `PipelineEvent` and `RawArticle` telemetry in `DataSourceListCreateView`.
- [x] **Use `search_vector` GIN index:** Query `SearchRank('search_vector', search_query)` directly in `sumsaar/search.py`.

### C. Refactoring & De-bloating
- [x] **Split `OpsConsole.jsx` monolith:** Break 1,850-line `OpsConsole.jsx` into focused tab components under `sumsaar/frontend/src/components/ops/`.
- [x] **Prune unused dependencies & dead code:** Remove unused `pipeline2.py` packages (`seaborn`, `matplotlib`, `scikit-learn`, `gensim`, `pandas`, `nltk`, `ollama`, `nltk_data`) and legacy `Crawl4Ai`.

### D. Obvious Features & UX Enhancements
- [x] **Multi-select `DataSource` bulk actions + search/pagination:** Checkbox selection in **Sources** tab to bulk Fetch / Pause selected sources, plus search & pagination.
- [x] **ArticleDetail sidebar pagination:** Paginate `Facts Timeline`, `Sources`, and `Media` tabs in `ArticleDetail.jsx`.
- [x] **Model & Curation completeness:** Persist `topics` and `lead_image` on `SynthesizedArticle`, wire **Set Lead Img** and cluster **Split / Merge** endpoints.
- [x] **Auth, User Preferences & Django Admin:** Add `/api/auth/` + login UI, persist `UserProfile` / `UserInteraction` (likes, bookmarks, followed/excluded topics), and register models in `chitrapat/admin.py`.

### E. Test Coverage
- [x] **Backend & Frontend test suite:** Added 18 Django tests covering `process_incoming_article`, `verify_event_match`, unmocked `hybrid_search`, `ingest_source`, archival/resynthesis tasks, management commands (`seed_datasources`, `reembed_vectors`), bulk sources, cluster split/merge/lead-image, and auth/preferences/interactions (`Ran 18 tests in 0.617s — OK`); added `vitest` + `@testing-library/react` smoke tests for `NavbarBar`, `ArticleDetail` sidebar pagination, and `OpsSourcesTab` bulk actions (`3 passed` + `vite build` in `971ms`).
