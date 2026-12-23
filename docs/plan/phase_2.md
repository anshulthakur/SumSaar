Phase 2 (Ingestion Worker — `ingestion` queue) focuses on fetching raw articles cleanly, filtering duplicates, and staging them into PostgreSQL without touching the LLM or vector math.

---

### Step 1: Environment & Dependency Setup

* Include `trafilatura`, `playwright`, `feedparser`, and `newspaper4k` in `docker/requirements.txt`.
* Ensure Playwright browser binaries are installed in the Celery/Django Docker image.

---

### Step 2: The Celery Beat Scheduler

* Run `celery-beat` as a dedicated service in `docker/docker-compose.yml` using `django-celery-beat`.
* Schedule `fetch_articles_task` every 15 minutes on the `ingestion` queue.
* Schedule a daily cold-archival task to compress and offload `RawArticle` heavy payloads older than 7 days (`RAW_ARTICLE_RETENTION_DAYS`) to a pluggable `StorageBackend` (local compressed volume or MinIO/S3), keeping metadata rows in PostgreSQL so `RawArticle.get_content()` remains seamless.

---

### Step 3: The Fetching & Extraction Engine

* **RSS Feeds (`sumsaar/rss.py`):**
  * Parse `sumsaar/runtime/feeds.csv` while filtering `feeds_blacklist.csv` (and respect pause/blacklist state from the Operations Console).
  * Replace the calendar-day `datefilter` with **watermark-based incremental ingestion** (tracking per-feed last-processed timestamp, handling timezone-aware dates and entries missing `published`).
* **Crowdsourced Sources (`reddit`, `twitter`):**
  * Support `source_type` (`rss`, `reddit`, `twitter`, `web`) on `RawArticle` so social/crowdsourced posts enter the same clustering pipeline while carrying source-credibility metadata for `facts_timeline`.
  * Throttle Reddit ingestion (~58 req/min via Redis) and ingest X/Twitter via managed API/RSS-bridge.
* **Image Extraction & Representational Detection (Zero VRAM):**
  * Extract `lead_image`, `image_caption`, and `media` from `og:image`, `twitter:image`, `<figcaption>`, and RSS `<media:content>`.
  * Filter out tiny/logo/tracking images deterministically and flag `"file photo"` / `"representational"` / `"stock"` captions (`is_representational: true`).
  * Rank candidate images across the `StoryCluster` using **semantic image-vs-headline scoring** (CPU ONNX CLIP/SigLIP) + caption entity overlap, prioritizing event-specific photos and labeling representational images honestly in the UI.
* **Article Extraction (`sumsaar/crawler.py`):**
  * Use **`trafilatura`** as the primary HTML content extractor.
  * Fall back to headless **Playwright** (`scrape_with_playwright`) for JS-rendered pages, with explicit navigation timeouts (e.g., 15–20s) and guaranteed browser context cleanup.

---

### Step 4: Deduplication & Atomic Staging

* **L1 Exact Deduplication:** Use race-safe `RawArticle.objects.get_or_create(url=..., defaults={...})` inside an atomic transaction.
* **Contract Enforcement:** Populate `source_data` with `title`, `content`, `date`, `feed_id`.
* **Interface Handoff:** Upon commit, dispatch `process_item_task.delay(raw_article.id)` to the `llm` queue.

---

### Step 5: Operations Console (API-Backed in React)

Operational visibility and manual ground-truthing are served via DRF endpoints and rendered in the **React + Bootstrap 5 Operations Console** (gated to staff users):

* **Pipeline Overview:** Per-stage counts (`RawArticle`, `StoryCluster`, `SynthesizedArticle`), Celery queue depths (`ingestion` / `llm`), Celery Beat schedule, and worker health (polled every 10–30s).
* **Ingestion & Source Monitor:** Per-feed table showing last successful fetch, 24h item count, consecutive failures, and controls to pause/resume, blacklist/unblacklist, or trigger an on-demand single-feed fetch.
* **Cluster & Synthesis Workbench:** Split-screen review of `SynthesizedArticle` vs. contributing `RawArticle`s, L2 similarity scores, L3 NER entity overlap, and controls to re-synthesize, split/merge clusters, or settle/archive a story.
* **LLM Job Monitor:** Pending/running/completed/failed tasks from `PipelineEvent` with error details.
