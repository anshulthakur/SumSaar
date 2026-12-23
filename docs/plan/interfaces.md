The Golden Rule for your event-driven interfaces is this: **Pass IDs, not data.** Redis is a message broker, not a database. Your Celery workers pass lightweight primary-key IDs through the message queue and use PostgreSQL as the single source of truth to fetch textual payloads.

Here are the definitive interfaces, data formats, and access methods between your components.

---

### Interface 1: The Ingestion Contract (Scheduler ➔ `ingestion` queue)

This interface governs how the system initiates data collection. It is strictly I/O-bound.

* **Method of Access:** Celery Beat scheduler pushes `fetch_articles_task` (or per-feed `ingest_source`) to the `ingestion` Redis queue.
* **Output Contract (PostgreSQL):** The ingestion worker parses RSS XML / HTML (via `trafilatura` with Playwright fallback), performs watermark filtering and L1 exact-match deduplication via `RawArticle.objects.get_or_create(url=...)`, and commits `RawArticle` (`id`: auto-increment integer PK).
* **`RawArticle.source_data` JSONB Schema:**
```json
{
  "title": "Raw scraped headline",
  "content": "Cleaned article text...",
  "date": "2026-12-23T10:00:00Z",
  "feed_id": 1
}
```
* **Trigger:** Upon a successful database commit, the ingestion worker fires `process_item_task.delay(raw_article.id)` routed to the `llm` queue.

---

### Interface 2: The Clustering & Synthesis Contract (`ingestion` ➔ `llm` queue)

This interface processes staged `RawArticle` rows in a single-concurrency (`concurrency=1`) worker so the 8GB VRAM LLM is never contended, while embeddings and L3 verification run on CPU.

* **Method of Access:** Ingestion worker pushes `process_item_task` to the `llm` Redis queue.
* **Task Signature:** `process_item_task(raw_article_id: int)`
* **Input Payload (Redis):**
```json
{
  "raw_article_id": 42
}
```
* **Step A — CPU Embedding & Retrieval:**
  * Generate a 384-dim vector using the worker-level FastEmbed (`BAAI/bge-small-en-v1.5`) singleton on CPU.
  * Query `ArticleVector` within a 48–72h window for `CosineDistance('embedding', embedding) < 0.20` (cosine similarity >= 0.80).
  * Verify candidate matches on CPU via `BAAI/bge-reranker-base` + `spaCy` NER entity overlap.
* **Step B — LLM Synthesis (`qwen3.5:4b` via OpenAI SDK):**
  * Connect to `OPENAI_BASE_URL` (default `http://192.168.111.150:11434/v1`), model `SUMMARY_LLM` (default `qwen3.5:4b`, reasoning low/off, `num_ctx=8192`).
  * *If New Story:* Run `Summarizer` to create a `StoryCluster`, `SynthesizedArticle` (`headline`, `content`, `facts_timeline`, `sources`), and `ArticleVector`.
  * *If Match Confirmed:* Run `FactExtractor` to extract atomic facts, then `StoryUpdater` to resolve conflicts chronologically and update `SynthesizedArticle`.
* **Intermediate Data Format (`FactExtractor`):**
```json
{
  "extracted_facts": [
    {"entity": "Casualties", "value": "15", "timestamp": "2026-12-23T12:00:00Z"},
    {"entity": "Location", "value": "New Delhi", "timestamp": "2026-12-23T12:00:00Z"}
  ]
}
```

---

### Interface 3: The Serving Contract (DRF API ➔ React SPA)

* **Transport:** JSON over HTTP via Django REST Framework (`/api/...`).
* **Consumers:** Responsive React + Bootstrap 5 SPA (desktop & mobile browsers). Future standalone mobile apps will consume this same API.
* **Observability:** Task outcomes and operator actions are recorded in `PipelineEvent` and exposed via DRF endpoints for the Operations Console (polled at 10–30s intervals).
