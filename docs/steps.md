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

## Code Review v2 Remediation Plan (from [docs/code_review_v2.md](./code_review_v2.md))

### F. Security, Auth & Data Integrity Fixes
- [x] **Harden Ops & `RawArticle` permissions + CSRF + Secrets:** Defaulted `OPS_REQUIRE_AUTH` to `True` in `settings.py`, added `OpsPermission` to `RawArticleListView`, removed `archive_uri` from `RawArticleDetailSerializer`, scoped `DevLanCsrfMiddleware` to same-host LAN origins, added `ScopedRateThrottle` (`login`: `10/min`) + default throttles, enforced `DJANGO_SECRET_KEY`/`POSTGRES_PASSWORD` when `not DEBUG`, and verified (`Ran 6 tests in 3.059s — OK`).
- [x] **Distinguish `merged` vs `archived` lifecycle & fix `search_type='websearch'`:** Added `'merged'` to `StoryCluster.STATUS_CHOICES` (migration `0007`), updated `compact_developing_clusters`, `ClusterMergeView`, and `ClusterActionView` to mark absorbed duplicates `'merged'` and delete their `ArticleVector`, excluded `'merged'` from `hybrid_search`/`SynthesizedArticleListView`/`_find_matching_article`, allowed `'settled'`/`'archived'` clusters to re-open to `'developing'`, and switched `SearchQuery` to `search_type='websearch'` (`Ran 3 tests in 0.085s — OK`).
- [x] **Fix `resynthesize_developing_clusters` & `CELERY_TASK_ROUTES`:** Extracted `resynthesize_cluster_article` in `pipeline.py` to synthesize from primary `RawArticle`s and refresh `search_vector`, `ArticleVector.embedding`, `ClusterEntity`, and `StoryCluster.last_updated` inside `transaction.atomic()`, and added `compact_developing_clusters` to `CELERY_TASK_ROUTES` (`Ran 3 tests in 0.167s — OK`).
- [x] **Generate inline `[n]` citations in `llm.py` & `pipeline.py`:** Added `format_numbered_sources` and updated `Summarizer`/`StoryUpdater` prompts so `[1]`, `[2]` inline citations match `SynthesizedArticle.sources`.
- [x] **Fix `HybridSearchView` & `SynthesizedArticleListView` context/filter bugs:** Pass `interaction_map` + `request` context in `HybridSearchView`, build `interaction_map` for the actual paginated slice (removing `[:200]`), return `qs.none()` for unauthenticated `?followed_only=1` with no `topics`, enforce `excluded_topics` server-side, and replace `topics__icontains` substring matching with exact JSONB/entity matching (`Ran 21 tests — OK`).
- [x] **Fix input validation 500s & Split/Merge backend edge cases:** Return `400` on invalid dates (`apply_date_and_sort`), non-list topics (`UserPreferencesView`), invalid `interaction_type`, malformed `ids`/`RuntimeConfig`, and `ClusterItemsView` invalid operations; block `source_id == pk` and archive vectors/merge entities in `ClusterMergeView`, and create `ArticleVector`/`ClusterEntity` + guard non-empty `remaining` in `ClusterSplitView` (`Ran 21 tests — OK`).

### G. Pipeline Throughput & Quality Optimizations
- [x] **Cache `RuntimeConfig` & reuse `OpenAI` clients:** Added 30s TTL caching + invalidation in `sumsaar/runtime_config.py`, pooled `OpenAI` clients in `sumsaar/llm.py`, guarded Ollama `extra_body` for non-Ollama endpoints, and logged `finish_reason`/`refusal` when `content` is `None` (`Ran 3 tests — OK`).
- [x] **Pre-deduplicate RSS URLs & reuse Playwright:** Added bulk `RawArticle.objects.filter(url__in=...)` URL pre-dedup in `rss.py`, newest-first sorting for oldest-first feeds, `pub_dt is None` safety, `web` multi-poll `PipelineEvent`, JSON `reddit` feed support, per-domain rate limiting, thread-local Playwright browser reuse with `page.route` asset blocking, and `CRAWLER_URL`/`PLAYWRIGHT_WS_ENDPOINT` alignment (`Ran 3 tests — OK`).
- [x] **Batch NLP & speed up LLM updates:** Dropped `'DATE'` from `ENTITY_LABELS`, added `verify_event_matches_batch` (single incoming NER + batched `reranker.rerank`) & `embed_texts()` batching, added `num_ctx` prompt budgeting + direct `StoryUpdater` fast-path for short updates (`<= 2500` chars), and replaced hardcoded `2026` in `timeline.py` with current UTC year (`Ran 3 tests — OK`).
- [x] **Optimize archival & rate limiter:** Batched `archive_expired_raw_articles` with `bulk_update` (200/batch), preserved `image_caption`/`is_representational` in `trimmed_meta`, sharded `raw_articles/{id // 1000}/{id}` paths, and replaced blocking `time.sleep` in `RedisRateLimiter` with an atomic Redis Lua script.

### H. Backend Performance, DB Indexes & Docker Hygiene
- [x] **Eliminate N+1 queries, paginate ops & add DB indexes:** Prefetched `cluster__entities` & bulk-loaded `RawArticle`s in `SynthesizedArticleListView` + `HybridSearchView`, switched `?q=` on `SynthesizedArticleListView` to GIN `SearchQuery` (`websearch`), paginated `DataSourceListCreateView` with per-page telemetry, added 10s TTL probe caching in `PipelineOverviewView`, populated `dup_drop`/`playwright_fallback` in `build_source_telemetry_map`, and added DB indexes (`0008`) on `RawArticle.fetched_at`, `StoryCluster.(status, last_updated)`, `SynthesizedArticle.(created_at, updated_at)`, and `UserInteraction.(article, interaction_type)` / `(user, article, interaction_type)` (`Ran 21 tests — OK`).
- [x] **Lean Dockerfiles (`v1 §5.2`):** Removed `COPY nltk_data` / `NLTK_DATA` from both Dockerfiles and split `docker/requirements-django.txt` vs `docker/requirements-celery.txt`.

### I. Frontend UX, Bug Fixes & Refactoring
- [x] **Fix `Compact Clusters` modal, `Split / Merge` UI & missing confirmations:** Aligned `OpsWorkbenchTab.jsx` `setConfirmAction` (`message`/`variant`), added the `Split / Merge` modal wired to `api.splitCluster`/`api.mergeCluster` + `onRefreshStories`, and added confirmation modals for `Pause`/`Pause Selected` (`OpsSourcesTab.jsx`) and `Settle` (`OpsWorkbenchTab.jsx`).
- [x] **Fix preferences sync, error handling & race conditions:** Persisted inline/Profile topic toggles, `sortOrder`, and `theme` to `ui_preferences`/`UserProfile` with rollback + error alerts (`App.jsx`), updated `stories` state on `Set Lead Img`, fixed `openSourceInspector` double-fetch with `AbortController` (`OpsConsole.jsx`), added `LoginModal` `Enter` submit + credential reset (`ReaderModals.jsx`), and added `wireMode` pagination reset (`ReaderFeed.jsx`).
- [x] **Theme compliance, mock cleanup, server pagination & `App.jsx` cleanup:** Replaced hardcoded SVG hex colors in `ClusterGraph.jsx` with theme CSS tokens, added `initialLoading` spinner so `MOCK_*` isn't flashed on live startup, extracted `PreferencesModal`/`LoginModal` into `ReaderModals.jsx`, unwrapped paginated `api.getSources()`, and added server-side batch pagination (`Prev 50`/`Next 50`) in `ReaderFeed.jsx` (`11/11` Vitest tests pass).

### J. Expanded Test Coverage
- [x] **Backend, Pipeline & Frontend tests:** Added `ExpandedCoverageTests` in `chitrapat/tests.py` (`test_ops_require_auth_and_raw_article_permissions`, `test_auth_me_login_logout_and_hybrid_search_flags`, `test_rate_limiter_crawler_and_llm_role_overrides`) and Section J UI tests in `AppSmoke.test.jsx` (`OpsSourcesTab`, `OpsWorkbenchTab`, `LoginModal`, `ClusterGraph`, `api/client.js`). Verified full suite (`24` backend tests OK, `14` Vitest tests + Vite build OK).

### K. Downvote Feedback & Content Gathering Analytics
- [x] **Downvote preference learning & Ops feedback analytics:** Added mutually-exclusive post downvoting (`UserInteraction`, asymmetric `UserProfile.interest_vector` updates, and `For You` suppression) plus `GET /api/analytics/feedback/` and **Most Downvoted Topics / Clusters** tables in `OpsAnalyticsTab.jsx`.

### L. Compliance Pages, Legal Guardrails & Umami Web Analytics
- [x] **Phase 1 — Compliance & Attribution UI:** Added `SiteFooter.jsx` and `CompliancePage.jsx` (`/about`, `/publishers`/`/bot`, `/terms`, `/privacy` with Umami opt-out), env-configurable `sumsaar.com` / `support@sumsaar.com` / `narada-bot`, and AI disclaimer + **Read Full Coverage** outbound links in `ArticleDetail.jsx`.
- [x] **Phase 2 — Ingestion & Content Guardrails:** Added `sumsaar/ingestion/compliance.py` (`narada-bot` User-Agent, cached `robots.txt` check, `noai`/`noimageai` directive check), `MIN_SOURCES_FOR_FULL_SYNTHESIS` single-source snippet guardrail (preserving `FactExtractor` `facts_timeline`), and `ENABLE_SCRAPED_IMAGES` toggle.
- [x] **Phase 3 — Umami Analytics Profile & Tracking:** Added `umami` service under `profiles: ["analytics"]` (`127.0.0.1:3010:3000`) in `docker/docker-compose.yml`, `src/utils/analytics.js` (SPA route views, `outbound_publisher_click`, `citation_click`, `article_open`), and Umami link in `OpsAnalyticsTab.jsx`.

### M. Interactive World Map Explorer
- [x] **Backend & Frontend World Map:** Added `chitrapat/geo.py`, `GET /api/map/countries/`, `?countries=&countries_mode=any|all` filtering in `SynthesizedArticleListView`, `WorldMapExplorer.jsx` (`d3-geo` + `topojson-client` + `world-atlas`, `Ctrl+Click` & touch `Multi-select` mode, zoom/pan, quick picker, `Any`/`All` toggle, inline story feed), and moved **Operations Console** into the admin Profile dropdown in `NavbarBar.jsx`.

### N. Pipeline & UX Refinements (Timeline, TL;DR, Geo & Pagination)
- [x] **Chunked Timeline Reconciliation & Dual Timeline Views:** Split long timelines (`>40` dated facts) across chronological chunks in `TimelineReconciler`, anchored relative dates to `Published Date`, rendered Markdown headings in `ArticleDetail.jsx`, and split **Timeline** tab (with context toggle) from paginated dated sidebar.
- [x] **Dedicated `TldrGenerator`, `CountryExtractor` & Per-Role LLM Overrides:** Added Step 4 `TldrGenerator` (plus wire byline/timestamp stripping in `mapArticle`, hidden `TL;DR` card badge), `CountryExtractor` for primary ISO-3166 `countries` tagging, per-role LLM endpoint/model/reasoning overrides in `OpsConfigTab.jsx`, `?page=` URL sync, smooth scroll-to-top on pagination, and thematic topic expansion.

### O. 4-Wave Frontend & Backend Refactor
- [x] **Wave 1 & 2 (Frontend Performance & Consolidation):** Added route-level `React.lazy` + `<Suspense>`, Vite `manualChunks`, `React.memo(StoryCard)` & `React.memo(WorldMapSvg)`, 250ms debounced search, `OpsConsole` tab unmount + `document.hidden` polling pause, centralized `constants/preferences.js`, and shared `<StoryGrid />` across `ReaderFeed` and `WorldMapExplorer`.
- [x] **Wave 3 & 4 (Backend Scalability & Pipeline Modularization):** Replaced `cluster__entities` join+distinct with `Exists(OuterRef('cluster_id'))`, added `select_related`/`prefetch_related` + shared `build_article_list_context`, extracted `_pick_better_lead_image` and `_refresh_derived_article_indexes` in `sumsaar/pipeline.py`, cached `extract_entities` in compaction, and added `SearchVector` update on `ClusterSplitView`.

### P. Corpus-Normalized Feedback Analytics & Bounded EMA Personalization
- [x] **Balanced Downvoting & Topic Attribution:** Updated `FeedbackAnalyticsView` to evaluate all active articles in the timeframe with gentle time decay (`half_life_hours = max(48h, window * 0.5)`) and Bayesian smoothing (`prior_strength = 5.0` anchored to corpus baseline, offset by weighted likes) so isolated downvotes on niche sub-stories don't penalize broad parent topics; updated `_update_interest_vector` to bounded EMA (`alpha = 0.10`/`0.15`) to prevent echo chambers.

### Q. Proactive Noise Input Gate & Retrospective Pruning
- [x] **Proactive Noise Gate (`sumsaar/ingestion/noise_filter.py`):** Added `is_noise_article` wired at the top of `process_incoming_article` (before embedding/LLM calls), gated by `ENABLE_NOISE_GATE` and `NOISE_FILTER_PATTERNS` (`RuntimeConfig`, editable in `OpsConfigTab.jsx`), dropping non-news items with `PipelineEvent(stage='dedup', outcome='dropped', error_code='noise_filtered')`, plus **Noise Gate Drops** audit filter in `OpsJobsTab.jsx` and `POST /api/raw-articles/<pk>/reprocess/` (`Rescue` button) to bypass the gate for false positives.
- [x] **Retrospective Pruning (`rejected` status):** Added `'rejected'` (`Rejected / Noise`) to `StoryCluster.STATUS_CHOICES` (`0010`), excluded `('merged', 'rejected')` from feeds, search, world map, topics, analytics, and HNSW matching, deleted `ArticleVector` on rejection, and added **Prune** / **Prune Noise** confirmation actions in `OpsAnalyticsTab.jsx` and `OpsWorkbenchTab.jsx`.

### R. Daily Brief & Bird's-Eye View ("Zoom Out → Zoom In")
- [x] **DailyBrief Model, LLM Role & Geo/Preference Blending:** Added `DailyBrief` + `UserProfile.home_country` (`0011`), `DailyBriefGenerator` in `sumsaar/llm.py`, `sumsaar/brief.py` (`build_daily_brief_snapshot`, `generate_and_save_daily_brief`, `personalize_brief_payload` blending 55% Global Importance + 25% Regional Geolocation + 20% Preferences), `generate_daily_brief_task` (4h Beat schedule), and `GET /api/brief/` + `POST /api/brief/refresh/`.
- [x] **DailyBriefPage & Collapsible Feed Banner:** Added lazy-loaded `DailyBriefPage.jsx` (`/brief`), collapsible **Today's Brief** card on `Top Stories` & `For You` (`ReaderFeed.jsx`), `home_country` selector in `ProfilePage.jsx`, `DailyBriefGenerator` in `OpsConsole.jsx`, and defaulted `Top Stories` (`wireMode`) to `Developing (2+)`.
