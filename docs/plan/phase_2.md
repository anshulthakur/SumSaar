Phase 2 (Ingestion Worker — `ingestion` queue) focuses on fetching raw articles cleanly, filtering duplicates, and staging them into PostgreSQL without touching the LLM or vector math.

---

### Step 1: Environment & Dependency Setup

* Include `trafilatura`, `playwright` (client only, connecting to the dedicated `playwright` container via `PLAYWRIGHT_WS_ENDPOINT`), and `feedparser` in the ingestion/celery image.
* **No `newspaper4k`:** `trafilatura` + Playwright fallback replace `newspaper4k` completely.
* **No Playwright binaries in `django`:** The `django` API image stays lean; only `celery-ingestion` connects to the `playwright` service over WebSocket.

---

### Step 2: The Celery Beat Scheduler (Disabled by Default)

* Run `celery-beat` as a dedicated service in `docker/docker-compose.yml` using `django-celery-beat`.
* Seed periodic tasks (`fetch_articles_task`, `resynthesize_developing_clusters`, `archive_expired_raw_articles`) with **`enabled=False` by default** so during development you can trigger ingestion manually without filling the DB automatically.
* Operators toggle schedules on/off and adjust intervals/cron expressions from the **Config & Schedules** UI.
* Cold archival uses a configurable **`N`-day** hot window (`RAW_ARTICLE_RETENTION_DAYS`, default `7`), compressing and offloading heavy `source_data` payloads to a pluggable `StorageBackend` while keeping metadata in PostgreSQL so `RawArticle.get_content()` remains seamless.

---

### Step 3: DB-Backed Data Sources & Pluggable Rate Limiting

* **DB-Backed `DataSource` Model (replacing `feeds.csv` / `feeds_blacklist.csv`):**
  * Store all sources (`rss`, `reddit`, `twitter`, `web`) in PostgreSQL (`DataSource`: `name`, `url`, `source_type`, `is_active`, `is_blacklisted`, `rate_limit_rpm`, `last_watermark`, `config` JSONB).
  * Provide a one-time management command to seed initial rows from `sumsaar/runtime/feeds.csv` and `feeds_blacklist.csv`, and manage sources (add, pause, blacklist, delete) from the **Sources** UI.
* **Generic, Pluggable Rate Limiter:**
  * Implement a Redis-backed `RateLimiter` interface shared across **all** ingestion engines (`rss`, `reddit`, `twitter`, `web`), configured per `DataSource` (`rate_limit_rpm`) with graceful backoff on HTTP 429.
* **Fetching & Extraction (`sumsaar/rss.py`, `sumsaar/crawler.py`):**
  * Use **watermark-based incremental ingestion** (`last_watermark` on `DataSource`) with timezone-safe date parsing and missing-`published` handling.
  * Use **`trafilatura`** as the primary HTML extractor, falling back to the remote **`playwright`** service (`scrape_with_playwright`) with explicit timeouts and context cleanup.
* **Image Extraction & Representational Detection (Zero VRAM):**
  * Extract `lead_image`, `image_caption`, and `media` from `og:image`, `twitter:image`, `<figcaption>`, and RSS `<media:content>`.
  * Filter out tiny/logo/tracking images deterministically and flag `"file photo"` / `"representational"` / `"stock"` captions (`is_representational: true`).
  * Rank candidate images across the `StoryCluster` using **semantic image-vs-headline scoring** (CPU ONNX CLIP/SigLIP) + caption entity overlap.

---

### Step 4: Deduplication & Atomic Staging

* **L1 Exact Deduplication:** Use race-safe `RawArticle.objects.get_or_create(url=..., defaults={...})` inside an atomic transaction.
* **Contract Enforcement:** Populate `source_data` with `title`, `content`, `date`, `feed_id`.
* **Interface Handoff:** Upon commit, dispatch `process_item_task.delay(raw_article.id)` to the `llm` queue.

---

### Step 5: Operations Console (API-Backed in React)

Operational visibility and manual ground-truthing are served via DRF endpoints and rendered in the **React + Bootstrap 5 Operations Console** (gated to staff users):

* **Pipeline Overview:** Per-stage counts, 24h stage error breakdown, Celery queue depths (`ingestion` / `llm`), Celery Beat schedule, and worker health (polled every 10–30s).
* **Ingestion & Source Monitor:** DB-backed `DataSource` table showing health, 24h stage funnel, errors/drops, latency, logs, and controls to **add**, **pause/resume**, **blacklist/unblacklist**, or **trigger an on-demand fetch**.
* **Cluster & Synthesis Workbench:** Interactive Cluster Graph + Inspector with L2 similarity scores, L3 NER tags, lead-image selection, and controls to **add a `RawArticle` to a cluster**, **remove an item from a cluster**, re-synthesize, split/merge, or settle/archive.
* **LLM Job Monitor & Config:** Pending/running/completed/failed tasks from `PipelineEvent`, plus **Config & Schedules** (Beat toggles/cron builder, `RAW_ARTICLE_RETENTION_DAYS`, per-role LLM endpoints).
