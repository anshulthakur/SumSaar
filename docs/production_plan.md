# SumSaar - Implementation State Review & Production-Readiness Plan

**Target Hardware Profile:** Local Desktop (8GB VRAM, 32GB RAM)  
**Target Stack:** Unified PostgreSQL + `pgvector`, Django, Celery/Redis, Ollama + CPU-offloaded ONNX/FastEmbed

---

## 1. Current Implementation State

Commit `acd8733` ("Rewrite engine") transitioned the core pipeline to a unified PostgreSQL + `pgvector` model, leaving the web layer, migrations, and Docker configuration half-migrated.

### 1.1 Implemented Core Engine
* **Models (`sumsaar/webserver/chitrapat/models.py`)**: Defines `RawArticle`, `StoryCluster`, `SynthesizedArticle`, `ArticleVector` (`VectorField(dimensions=384)`), `UserProfile`, and `UserInteraction`. Old models (`Article`, `SimilarityResult`, `PipelineState`) were removed.
* **Ingestion (`sumsaar/rss.py`, `sumsaar/crawler.py`)**: Reads `sumsaar/runtime/feeds.csv` (filtering `feeds_blacklist.csv`), falls back to `newspaper4k` and Playwright (`scrape_with_playwright`) when RSS lacks full content, deduplicates by URL against `RawArticle`, creates `RawArticle` rows, and dispatches `process_item_task`.
* **Synthesis Pipeline (`sumsaar/pipeline.py`)**: Embeds articles with `all-MiniLM-L6-v2`, searches `ArticleVector` via `CosineDistance('embedding', embedding)` (`match_threshold = 0.25`), and invokes Ollama's OpenAI-compatible API (`OLLAMA_URL`, `SUMMARY_LLM`) using `Summarizer` (new story) or `FactExtractor` + `StoryUpdater` (existing story).

### 1.2 Broken / Blocking Issues
* **Broken Views & Templates**: Running `./venv/bin/python sumsaar/webserver/manage.py check` fails with `ImportError: cannot import name 'Article' from 'chitrapat.models'`.
  * `sumsaar/webserver/chitrapat/views.py` still imports deleted models (`Article`, `PipelineState`, `SimilarityResult`).
  * Templates in `sumsaar/webserver/chitrapat/templates/chitrapat/` (`article_list.html`, `article_detail.html`, `pipeline_dashboard.html`, `raw_article_list.html`, `raw_article_detail.html`) reference deleted fields (`article.title`, `article.content_html`, `article.source_urls`, `article.feed_id`, `article.link`, `state`, `similarity_results`).
* **Obsolete MongoDB Routing & Migrations**:
  * `sumsaar/webserver/webserver/settings.py` and `sumsaar/webserver/chitrapat/routers.py` still route `rawarticle` to MongoDB (`django_mongodb_backend`).
  * `sumsaar/webserver/chitrapat/migrations/` only contains `0001_initial.py` and `0002_pipelinestate_rawarticle_similarityresult_and_more.py` (with Mongo `ObjectIdAutoField`); there is no `VectorExtension` or `pgvector` migration.
* **Dependency & Container Mismatches**:
  * `pgvector` is missing from `docker/requirements.txt` (installed separately in `docker/Celery_Dockerfile` but missing in `docker/Django_Dockerfile`).
  * `docker/docker-compose.yml` still runs `mongo` and lacks a `celery-beat` service.

### 1.3 Pipeline & Production Gaps
* **Per-call Model Loading**: `get_embedding()` in `sumsaar/pipeline.py` instantiates `SentenceTransformer('all-MiniLM-L6-v2')` on every invocation instead of loading once per worker.
* **LLM Structured Output & VRAM Safety**: `LLM.generate()` passes `LLMArticle.model_json_schema()` directly as `response_format` rather than a standard JSON-schema wrapper (`{"type": "json_schema", ...}` or `.parse()`), and `num_ctx: 8196*2` (16K context) risks spilling KV cache out of 8GB VRAM.
* **Unbounded Vector Search & Missing Verification Gate**: `pipeline.py` queries all `ArticleVector` rows without a time window or HNSW index, and lacks NER/cross-encoder verification to prevent false merges on distinct events.
* **Crawler & RSS Fragility**: `rss.py` drops feeds missing `published` or with timezone/date mismatches, uses non-race-safe `RawArticle.objects.create`, and `scrape_with_playwright` lacks explicit page navigation timeouts.
* **Testing & Observability**: `sumsaar/webserver/chitrapat/tests.py` is empty; Celery tasks lack retry/backoff policies and queue isolation.

---

## 2. SOTA Open-Source Architecture (8GB VRAM / 32GB RAM)

To maximize throughput and prevent GPU OOMs on an 8GB VRAM desktop, **reserve the 8GB VRAM exclusively for the LLM** and run embeddings, reranking, and NER in the **32GB system RAM (CPU/ONNX)**.

| Layer | Recommended SOTA Open-Source Integration | Resource Footprint | Rationale |
| :--- | :--- | :--- | :--- |
| **LLM Inference** | **Ollama** with `qwen3:4b-instruct-2507-q4_K_M` or `qwen2.5:7b-instruct-q4_K_M` (`num_ctx=8192`) | ~3.0–6.0 GB VRAM | Fits cleanly inside 8GB VRAM with 8K KV cache; strong structured JSON adherence. |
| **Embeddings** | **FastEmbed (ONNX)** with `BAAI/bge-small-en-v1.5` (384-dim) | ~150 MB RAM (CPU) | Matches `VectorField(dimensions=384)`, zero PyTorch/CUDA overhead, fast CPU batching. |
| **Merge Verification** | **FastEmbed Cross-Encoder** (`BAAI/bge-reranker-base`) + **spaCy** (`en_core_web_sm`) | ~400 MB RAM (CPU) | Two-stage gate: `pgvector` retrieves top-k within 48–72h; reranker + entity overlap prevents false story merges. |
| **Web Extraction** | **Trafilatura** + **Playwright** (JS fallback only) | ~300 MB RAM | Higher extraction precision/recall than `newspaper4k` on modern HTML; Playwright reserved for JS-rendered pages. |
| **Vector & Full-Text DB** | **PostgreSQL 18 + pgvector** (`HnswIndex` + `SearchVectorField` GIN) | ~500 MB–1 GB RAM | Single ACID store for staging, hybrid search (RRF over BM25 + Cosine), and user vectors. |
| **Queue Isolation** | **Celery + Redis + Celery Beat** (`ingestion` queue + `llm` queue with `concurrency=1`) | ~300 MB RAM | Prevents concurrent LLM tasks from saturating 8GB VRAM while allowing parallel IO scraping. |

---

## 3. Stepwise Production-Readiness Plan

*(Tracked via checkboxes in [docs/steps.md](./steps.md))*

### Phase 1: Stabilize Core Django + Unified PostgreSQL/pgvector
1. Remove `DATABASE_ROUTERS` and `'mongo'` DB config from `sumsaar/webserver/webserver/settings.py`; deprecate `sumsaar/webserver/chitrapat/routers.py` and the `mongo` service in `docker/docker-compose.yml`.
2. Add `pgvector`, `trafilatura`, `fastembed`, and `django-celery-beat` to `docker/requirements.txt`.
3. Create clean PostgreSQL migrations including `pgvector.django.VectorExtension()`, `HnswIndex` on `ArticleVector.embedding`, and GIN `SearchVectorField` on `SynthesizedArticle`.
4. Refactor `sumsaar/webserver/chitrapat/views.py` and all 5 templates in `sumsaar/webserver/chitrapat/templates/chitrapat/` to use `RawArticle`, `StoryCluster`, `SynthesizedArticle`, and `ArticleVector`.
5. Verify `./venv/bin/python sumsaar/webserver/manage.py check` passes with zero errors.

### Phase 2: Hardware-Optimized SOTA Pipeline (8GB VRAM / 32GB RAM)
1. Replace per-call `SentenceTransformer` in `sumsaar/pipeline.py` with a worker-level singleton using FastEmbed (`BAAI/bge-small-en-v1.5`, 384-dim) on CPU.
2. Add a 48–72h time-window filter on `ArticleVector` search plus a CPU cross-encoder / spaCy entity verification gate before merging into an existing `SynthesizedArticle`.
3. Standardize Ollama LLM calls on a 4-bit quantized 4B–7B model with `num_ctx=8192`, fix structured JSON schema parsing in `LLM.generate()`, and enforce `facts_timeline` conflict-resolution rules.
4. Route `process_item_task` to a dedicated `llm` Celery queue with `concurrency=1` to avoid concurrent VRAM contention.

### Phase 3: Resilient Ingestion & Scheduling
1. Integrate `trafilatura` as the primary article extractor with timeout-hardened Playwright fallback (`scrape_with_playwright`).
2. Fix `rss.py` timezone/missing-date handling and switch `RawArticle` insertion to race-safe `get_or_create`.
3. Add a `celery-beat` service to `docker/docker-compose.yml` for periodic feed polling (every 15 min), periodic re-synthesis of `developing` clusters, and 7-day `RawArticle` retention cleanup.

### Phase 4: Hybrid Search, Tests & Observability
1. Implement hybrid search combining PostgreSQL `tsvector` and `pgvector` cosine distance (Reciprocal Rank Fusion) and inline source citations in `SynthesizedArticle`.
2. Add unit and integration tests in `sumsaar/webserver/chitrapat/tests.py` (with mocked LLM and RSS feeds) and verify via `./venv/bin/python sumsaar/webserver/manage.py test`.
3. Add Celery task retry/exponential-backoff policies, a Django `/health` endpoint, and Docker Compose healthchecks.
