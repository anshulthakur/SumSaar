# SumSaar - Production-Ready Roadmap (8GB VRAM / 32GB RAM Desktop)

This file tracks the stepwise implementation plan to stabilize SumSaar and make it production-ready with SOTA open-source components sized for local desktop hardware (8GB VRAM, 32GB RAM).

## Phase 1: Stabilize Core Django + Unified PostgreSQL/pgvector
- [ ] **Remove Legacy MongoDB Routing**:
    - [ ] Remove `DATABASE_ROUTERS` and `'mongo'` database config from `sumsaar/webserver/webserver/settings.py`.
    - [ ] Remove/deprecate `sumsaar/webserver/chitrapat/routers.py` and `mongo` service from `docker/docker-compose.yml`.
- [ ] **Sync Dependencies & Migrations**:
    - [ ] Add `pgvector` (and `trafilatura`, `fastembed`, `django-celery-beat`) to `docker/requirements.txt`.
    - [ ] Reset/create clean PostgreSQL migrations including `pgvector.django.VectorExtension()` and `HnswIndex` on `ArticleVector.embedding` + GIN `SearchVectorField` on `SynthesizedArticle`.
- [ ] **Fix Broken Views & Templates**:
    - [ ] Update `sumsaar/webserver/chitrapat/views.py` to use `RawArticle`, `StoryCluster`, `SynthesizedArticle`, `ArticleVector`.
    - [ ] Update `article_list.html`, `article_detail.html`, `pipeline_dashboard.html`, `raw_article_list.html`, `raw_article_detail.html` to match the new model fields (`headline`, `sources`, `facts_timeline`, `source_data`).
    - [ ] Verify `./venv/bin/python sumsaar/webserver/manage.py check` passes with zero errors.

## Phase 2: Hardware-Optimized SOTA Pipeline (8GB VRAM / 32GB RAM)
- [ ] **CPU-Offloaded Embeddings & Reranking (Save VRAM for LLM)**:
    - [ ] Replace per-call `SentenceTransformer('all-MiniLM-L6-v2')` in `sumsaar/pipeline.py` with a worker-level singleton using ONNX/FastEmbed (`BAAI/bge-small-en-v1.5`, 384-dim) on CPU.
    - [ ] Add a lightweight CPU cross-encoder / entity verification gate (`spacy` / `BAAI/bge-reranker-base` or Jaccard entity overlap) + 48–72h time-window filter on `ArticleVector` search to prevent false story merges.
- [ ] **VRAM-Safe LLM Synthesis (Ollama)**:
    - [ ] Standardize on a 4-bit quantized 4B–8B model (`qwen3:4b-instruct-2507-q4_K_M` or `qwen2.5:7b-instruct-q4_K_M`) with `num_ctx=8192` so model + KV cache stay under 8GB VRAM.
    - [ ] Fix `response_format` in `LLM.generate()` to use proper OpenAI/Ollama structured JSON schema parsing and add structured `facts_timeline` conflict-resolution logic.
    - [ ] Dedicate a separate Celery `llm` queue with `concurrency=1` so Ollama processes one synthesis job at a time without OOM/thrashing.

## Phase 3: Resilient Ingestion & Scheduling
- [ ] **SOTA Extraction**:
    - [ ] Integrate `trafilatura` as primary article extractor with Playwright (`scrape_with_playwright`) as JS fallback with strict timeouts and browser context cleanup.
    - [ ] Fix `rss.py` date parsing (handle timezone-aware dates and missing `published` fields) and race-safe `RawArticle.objects.get_or_create`.
- [ ] **Automation & Retention**:
    - [ ] Add Celery Beat service to `docker/docker-compose.yml` for periodic feed ingestion (every 15 min), periodic re-synthesis of `developing` clusters, and 7-day `RawArticle` retention cleanup.

## Phase 4: Production Hardening, Search & Verification
- [ ] **Hybrid Search & UI Polish**:
    - [ ] Implement hybrid search (PostgreSQL `tsvector` + `pgvector` cosine distance via Reciprocal Rank Fusion) and inline source citations in `SynthesizedArticle`.
- [ ] **Tests & Observability**:
    - [ ] Add unit and integration tests in `sumsaar/webserver/chitrapat/tests.py` (mocking LLM/feeds) and run via `./venv/bin/python sumsaar/webserver/manage.py test`.
    - [ ] Add Celery task retry/backoff policies, `/health` endpoint, and Docker Compose healthchecks.
