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

## Phase 2: Hardware-Optimized SOTA Pipeline (8GB VRAM / 32GB RAM)
- [ ] **CPU-Offloaded Embeddings & Reranking (Save VRAM for LLM)**:
    - [ ] Replace per-call `SentenceTransformer('all-MiniLM-L6-v2')` in `sumsaar/pipeline.py` with a worker-level singleton using ONNX/FastEmbed (`BAAI/bge-small-en-v1.5`, 384-dim) on CPU behind a swappable embedder interface (`EMBEDDING_MODEL`/`EMBEDDING_DIM` + `reembed_vectors` command for future multilingual upgrade); drop/re-embed existing `ArticleVector` rows.
    - [ ] Add a tiered time-window filter on `ArticleVector` search (48–72h for `breaking`, extended window + `ClusterEntity` matching for `long_running` multi-month stories) with explicit threshold (`CosineDistance < 0.20` / similarity ≥ 0.80) plus CPU cross-encoder (`BAAI/bge-reranker-base`) / spaCy NER verification gate (seeded from `pipeline2.py`) to prevent false story merges.
- [ ] **VRAM-Safe LLM Synthesis (`qwen3.5:4b` via OpenAI SDK)**:
    - [ ] Route all LLM calls through the `openai` SDK using a default endpoint (`OPENAI_BASE_URL=http://192.168.111.150:11434/v1`, `SUMMARY_LLM=qwen3.5:4b`, reasoning low/off, `num_ctx=8192`) with optional **per-role endpoint overrides** (`FactExtractor`, `Summarizer`, `StoryUpdater`) so different models/servers can be assigned per stage (and an external router like LiteLLM can plug in seamlessly later).
    - [ ] Fix `response_format` in `LLM.generate()` to use proper OpenAI structured JSON schema parsing, remove error-swallowing (`Error` article persistence), and add structured `facts_timeline` conflict-resolution logic.
    - [ ] Dedicate a separate Celery `llm` queue with `concurrency=1` so the LLM backend processes one synthesis job at a time without OOM/thrashing.

## Phase 3: Resilient Ingestion & Scheduling
- [ ] **SOTA Extraction & Watermark Ingestion**:
    - [ ] Integrate `trafilatura` as primary article extractor with Playwright (`scrape_with_playwright`) as JS fallback with strict timeouts and browser context cleanup.
    - [ ] Replace `rss.py` calendar-day `datefilter` with watermark-based incremental ingestion (timezone-aware and missing-`published` handling) and race-safe `RawArticle.objects.get_or_create`.
    - [ ] Add crowdsourced source adapters (`reddit` with rate-limiting, `twitter` via managed API/RSS-bridge) alongside `rss`/`web` (`source_type` on `RawArticle`).
    - [ ] Extract `lead_image` + `image_caption` + `is_representational` flag during ingestion (deterministic junk-image filtering, zero VRAM) and rank cluster images using semantic image-vs-headline scoring (CPU ONNX CLIP/SigLIP).
- [ ] **Automation & Retention**:
    - [ ] Add Celery Beat service to `docker/docker-compose.yml` for periodic feed ingestion (every 15 min), periodic re-synthesis of `developing` clusters, and 7-day `RawArticle` cold archival (offload heavy payloads to pluggable `StorageBackend` with seamless `get_content()` retrieval, instead of hard-deleting).

## Phase 4: Production Hardening, Search, Security & Verification
- [ ] **Hybrid Search & Citations**:
    - [ ] Implement hybrid search (PostgreSQL `tsvector` + `pgvector` cosine distance via Reciprocal Rank Fusion) and inline source citations in `SynthesizedArticle`.
- [ ] **Security, Tests & Observability**:
    - [ ] Env-var-ize `SECRET_KEY`, DB credentials, `DEBUG`, and `ALLOWED_HOSTS` in `webserver/settings.py`.
    - [ ] Add unit and integration tests in `sumsaar/webserver/chitrapat/tests.py` (mocking LLM/feeds) and run inside Docker (`docker compose run --rm django python manage.py test`).
    - [ ] Add Celery task retry/backoff policies, `PipelineEvent` log model (tracking `feed_id`, `source_type`, `stage`, `outcome`, `error_code`, `duration_ms`), `/health` endpoint, and Docker Compose healthchecks for `django`/`celery-worker`.

## Phase 5: Frontend Integration (React + Bootstrap 5 + DRF)
- [ ] **Wire Mock Site to Live DRF API**:
    - [ ] Connect Reader UI (personalized feed, topic filters, follow/unfollow, article detail with inline citations -> cached `RawArticle` view -> original URL & `facts_timeline`, hybrid search, like/bookmark → `UserInteraction`).
    - [ ] Connect Operations Console (pipeline overview via polling + stage error breakdown, per-source health/stage-funnel/error-log & pause/blacklist/fetch controls, cluster & synthesis workbench with cluster-entity-source graph view, LLM job monitor from `PipelineEvent`, admin keyword analytics with timeframe selector, Celery Beat schedule & pipeline knobs configurator), gated to staff users.
    - [ ] Add `frontend` service to `docker/docker-compose.yml` and verify end-to-end inside Docker on desktop and mobile browsers.

## Plan Alignment (completed 2026-12-23)
- [x] Reconciled `docs/steps.md` and `docs/plan/*` around: Docker-only testing, Ollama at `192.168.111.150:11434` with `qwen3.5:4b` (low/off reasoning), DRF API + responsive React + Bootstrap 5 SPA (no HTMX, no PWA for now), Airflow retirement, and `docs/review.md` corrections (consolidated `docs/production_plan.md` into `docs/plan/`).
