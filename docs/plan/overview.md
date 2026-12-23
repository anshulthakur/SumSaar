Below is the summarized, step-by-step implementation plan for SumSaar. It is structured to run efficiently within an **8GB VRAM / 32GB RAM** desktop while cleanly separating deterministic I/O & CPU processing from VRAM-bound LLM synthesis. All testing and verification runs inside Docker containers.

### Phase 0: UI Mock Site & Design Anchor

Before implementing the API and pipeline changes, build a responsive **React + Bootstrap 5 SPA** mock site (`sumsaar/frontend/`) using theme-aware CSS variables (light/dark mode) and realistic mock data. This locks down the target desktop and mobile browser UX for both the Reader UI and Operations Console.

### Phase 1: Core Architecture, DRF API & Database Setup

The foundation relies on an event-driven architecture that eschews daily batches in favor of continuous streaming.
* Retire the legacy Airflow stack (`airflow/`, `docker-compose.airflow.yml`, legacy `docker/Dockerfile`) in favor of Celery Beat.
* Configure Django + Django REST Framework (DRF) as the JSON API server and user profile manager.
* Configure a unified PostgreSQL 18 database as the single source of truth (removing legacy MongoDB routing; `django-migrate` runs `migrate` only).
* Install the PostgreSQL `pgvector` extension (`VectorExtension` + `HnswIndex`) to enable 384-dimensional semantic search and user profiling.
* Set up `RawArticle` utilizing PostgreSQL JSONB (`title`, `content`, `date`, `feed_id`, `lead_image`, `image_caption`, `is_representational`) and `source_type` (`rss`, `reddit`, `twitter`, `web`) with a 7-day hot window followed by seamless **cold archival** (`is_archived`, `archive_uri`, pluggable `StorageBackend` + transparent `get_content()`).
* Configure `StoryCluster` with `horizon` (`breaking` vs `long_running` multi-month arcs) and `ClusterEntity` for cross-month entity linking in PostgreSQL (no Neo4j).
* Configure `SynthesizedArticle` with `headline`, `content`, JSONB `facts_timeline`, `sources`, and GIN `SearchVectorField`, plus `ArticleVector` (`embedding_model` tracked for future multilingual embedder upgrades).
* Set up Celery + Redis + Celery Beat with two isolated queues: `ingestion` and `llm` (`concurrency=1`).

### Phase 2: Worker 1 - The Ingestion Pipeline (I/O Bound, `ingestion` queue)

This worker focuses entirely on pulling down data and filtering out exact duplicates before they waste compute resources.

* Use Celery Beat (`django-celery-beat`) to trigger feed ingestion every 15 minutes.
* Use `trafilatura` as the primary HTML article extractor, falling back to headless Playwright (with explicit timeouts and context cleanup) for JavaScript-heavy sites.
* Support crowdsourced sources (`reddit` with ~58 req/min Redis throttling, `twitter` via managed API/RSS-bridge) alongside `rss` and `web`.
* Extract `lead_image`, `image_caption`, and `is_representational` deterministically (filtering tiny/logo/tracking images, zero VRAM).
* Use watermark-based incremental ingestion (per-feed last-processed timestamp) with timezone-safe date parsing so continuous polling never misses cross-timezone or older items.
* Perform Level-1 exact deduplication via race-safe `RawArticle.objects.get_or_create(url=...)` and dispatch `process_item_task` to the `llm` queue.

### Phase 3: Worker 2 - Semantic Clustering & LLM Synthesis (`llm` queue, `concurrency=1`)

This worker groups similar articles using CPU-offloaded NLP/ONNX and reserves all 8GB VRAM for LLM synthesis.

* Generate 384-dimensional embeddings on **CPU** using a worker-level singleton of **FastEmbed (ONNX)** with `BAAI/bge-small-en-v1.5` (zero PyTorch/CUDA VRAM overhead), behind a swappable embedder interface (`EMBEDDING_MODEL`/`EMBEDDING_DIM` + `reembed_vectors` command for future multilingual upgrades).
* Execute a nearest-neighbor `pgvector` search targeting `StoryCluster`s (48–72h window for `breaking`, extended window + `ClusterEntity` overlap for `long_running` multi-month stories) with cosine similarity >= 0.80 (`CosineDistance < 0.20`).
* Verify semantic matches using Level-3 Event Verification: **FastEmbed Cross-Encoder** (`BAAI/bge-reranker-base`) + **spaCy** (`en_core_web_sm`) entity overlap on CPU (seeded from `pipeline2.py`) to prevent false merges on distinct events.
* Rank cluster candidate images via **semantic image-vs-headline scoring (CPU ONNX CLIP/SigLIP)** + caption entity overlap, labeling representational/file photos honestly.
* Orchestrate LLM calls through the `openai` Python SDK using a default endpoint (`OPENAI_BASE_URL=http://192.168.111.150:11434/v1`, `SUMMARY_LLM=qwen3.5:4b`, reasoning **low/off**, `num_ctx=8192`) plus optional **per-role overrides** (`FactExtractor`, `Summarizer`, `StoryUpdater`).
* Enforce strict OpenAI JSON schema structured outputs (no silent `Error` article persistence; fail loudly for Celery retry).
* Extract atomic facts into `facts_timeline`, resolve chronological/numerical conflicts, update `SynthesizedArticle`, and schedule periodic re-synthesis of `developing` clusters.

### Phase 4: Hybrid Search, Security, Tests & Observability

* Implement hybrid discovery combining `pgvector` cosine similarity with PostgreSQL `tsvector` full-text search via Reciprocal Rank Fusion (RRF), plus inline source citations in `SynthesizedArticle`.
* Security pass: env-var-ize `SECRET_KEY`, DB credentials, `DEBUG`, and `ALLOWED_HOSTS`.
* Add unit and integration tests in `sumsaar/webserver/chitrapat/tests.py` (with mocked LLM/RSS feeds) and run all tests inside Docker (`docker compose run --rm django python manage.py test`).
* Add Celery task retry/exponential-backoff policies, `PipelineEvent` (`feed_id`, `source_type`, `stage`, `outcome`, `error_code`, `duration_ms` for per-source/per-stage telemetry), `/health` endpoint, and Docker Compose healthchecks for `django` and `celery-worker`.

### Phase 5: Frontend Integration & Personalization (React + Bootstrap 5 SPA)

* Wire the finalized React SPA (`sumsaar/frontend/`) to the live DRF API endpoints (no HTMX, no PWA in v1; standalone mobile app deferred).
* **Reader UI:** Paginated story feed with lead images (`Representational` badges), topic filters, follow/unfollow (`UserProfile` `followed_topics`/`excluded_topics` + `interest_vector` EMA), article detail with inline citations -> cached `RawArticle` modal -> original URL, `facts_timeline`, media tab, hybrid search, and like/bookmark (`UserInteraction`).
* **Operations Console (staff-only):** Pipeline overview + 24h stage error breakdown (polled 10–30s), per-source health/stage-funnel/error-logs & pause/blacklist/fetch controls, Cluster Workbench (interactive cluster-entity-source graph view, L2/L3 inspector, lead-image selection, re-synthesize/split/merge/settle), LLM job monitor, keyword analytics with timeframe selector (`24h`/`7d`/`30d`/`90d`), and **Config & Schedules** (PostgreSQL-persisted Celery Beat schedules + pipeline/LLM knobs).

### System Stack & Resource Footprint Summary

| Layer | Technology | Footprint | Primary Function |
| --- | --- | --- | --- |
| **LLM Inference** | `qwen3.5:4b` (Ollama via OpenAI SDK, reasoning low/off) | ~3.0–5.5 GB VRAM | JSON fact extraction & story synthesis within 8GB VRAM. |
| **Embeddings & Rerank** | FastEmbed ONNX (`bge-small-en-v1.5`, `bge-reranker-base`) + spaCy + CLIP/SigLIP | ~550 MB RAM (CPU) | CPU-offloaded L2 clustering, L3 event verification, image ranking. |
| **Web Extraction** | `trafilatura` + Playwright (JS fallback) | ~300 MB RAM | Resilient HTML/RSS/Reddit/X ingestion & image extraction. |
| **Database** | PostgreSQL 18 + `pgvector` (`HnswIndex` + GIN) | ~500 MB–1 GB RAM | Unified ACID store for staging, vectors, entities, runtime config. |
| **Task Queue** | Celery + Redis + `django-celery-beat` | ~300 MB RAM | Isolated `ingestion` and `llm` (`concurrency=1`) queues + schedules. |
| **Backend API** | Django + DRF | ~150 MB RAM | JSON REST API, `/health`, user profiling, Celery orchestration. |
| **Frontend** | React + Bootstrap 5 (Vite) | Static / Nginx or Vite | Responsive desktop & mobile SPA for Reader UI + Ops Console. |
