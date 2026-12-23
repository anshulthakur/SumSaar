Phase 1 establishes the single source of truth (PostgreSQL 18 + `pgvector`), the DRF API server, and the Dockerized Celery orchestration mechanics.

### 1. Docker Services Architecture

All development and testing run inside Docker containers (`docker/docker-compose.yml`). Legacy Airflow (`airflow/`, `docker-compose.airflow.yml`) and `mongo` are retired.

* **`postgres` (`pgvector/pgvector:pg18`)**: Unified database handling relational data, JSONB staging, HNSW vector indexing, and GIN full-text search.
* **`redis` (`redis:7-alpine`)**: Message broker for Celery (`ingestion` and `llm` queues).
* **`django-migrate`**: Runs `python manage.py migrate` only (no auto-`makemigrations` on startup).
* **`django`**: DRF API server (and `/health` endpoint).
* **`celery-ingestion`**: `celery -A webserver worker -l info -Q ingestion --concurrency=4` for I/O-bound RSS/HTML fetching.
* **`celery-llm`**: `celery -A webserver worker -l info -Q llm --concurrency=1` for CPU-offloaded clustering + serialized LLM calls (prevents 8GB VRAM contention).
* **`celery-beat`**: Periodic scheduler (`django-celery-beat`) for 15-min feed polling, developing-cluster re-synthesis, and 7-day `RawArticle` retention cleanup.
* **`frontend`**: React + Bootstrap 5 SPA (Vite dev server in dev / static Nginx in prod).

---

### 2. Database Models (`sumsaar/webserver/chitrapat/models.py`)

Uses auto-increment integer primary keys matching the current codebase.

#### A. The Staging Layer (Transient)
**`RawArticle`**
* `id`: Auto-increment PK.
* `url`: `URLField` (Unique Index to prevent duplicate ingestion).
* `source_type`: `CharField` (`rss`, `reddit`, `twitter`, `web`).
* `source_data`: `JSONField` (`title`, `content`, `date`, `feed_id`, `lead_image`, `image_caption`, `is_representational`).
* `fetched_at`: `DateTimeField` (`auto_now_add=True`).
* `is_archived`: `BooleanField` (`default=False`) + `archive_uri`: `CharField` (offloaded after 7-day hot window to pluggable `StorageBackend`—compressed local volume or MinIO/S3—and read seamlessly via `get_content()`).

#### B. The Synthesis Layer (Persistent)
**`StoryCluster`**
* `id`: Auto-increment PK.
* `title`: `CharField`.
* `status`: `CharField` (`developing`, `settled`, `archived`).
* `horizon`: `CharField` (`breaking`, `long_running` for multi-month investigative arcs).
* `last_updated`: `DateTimeField`.

**`ClusterEntity`**
* `cluster`: `ForeignKey` (`StoryCluster`), `entity`: `CharField`, `entity_type`: `CharField` (`GPE`, `ORG`, `PERSON`, `EVENT`) — powers multi-month linking & Cluster Graph View in PostgreSQL without Neo4j.

**`SynthesizedArticle`**
* `id`: Auto-increment PK.
* `cluster`: `ForeignKey` (`StoryCluster`).
* `headline`: `CharField`.
* `content`: `TextField`.
* `facts_timeline`: `JSONField` (structured list of atomic facts).
* `sources`: `JSONField` (array of contributing URLs).
* `search_vector`: `SearchVectorField` + GIN index (added in migrations for hybrid search).

**`ArticleVector`**
* `article`: `OneToOneField` (`SynthesizedArticle`).
* `embedding_model`: `CharField` (tracks model name, e.g. `BAAI/bge-small-en-v1.5`, for clean future multilingual swaps).
* `embedding`: `VectorField(dimensions=384)` + `HnswIndex` (for `BAAI/bge-small-en-v1.5`).
* `__str__`: References `self.article.headline`.

#### C. The User & Operations Layer
**`UserProfile`**, **`UserInteraction`**, and **`PipelineEvent`** (logs task outcomes and operator actions for the Operations Console).

---

### 3. Configurable Options (via `.env`)

* **LLM Routing:** `OPENAI_BASE_URL` (default `http://192.168.111.150:11434/v1`), `OPENAI_API_KEY`, `SUMMARY_LLM` (default `qwen3.5:4b`).
* **Django Security:** `SECRET_KEY`, `DEBUG`, `ALLOWED_HOSTS`, `POSTGRES_*`.
* **Data Retention:** `RAW_ARTICLE_RETENTION_DAYS` (default `7`).

---

### 4. Stepwise Execution for Phase 1

1. Retire `airflow/`, `docker/docker-compose.airflow.yml`, and legacy `docker/Dockerfile`.
2. Remove MongoDB routing (`DATABASE_ROUTERS`, `routers.py`, `mongo` service) and update `docker/requirements.txt` (`pgvector`, `djangorestframework`, `django-cors-headers`, `trafilatura`, `fastembed`, `django-celery-beat`).
3. Delete the 4 legacy migrations (`0001`–`0004`) and generate clean PostgreSQL migrations with `VectorExtension()`, `HnswIndex`, and GIN `SearchVectorField`.
4. Fix `ArticleVector.__str__` and `chitrapat/urls.py` (`feed_id` removal), add DRF API views + `/health`, and verify inside Docker (`docker compose run --rm django python manage.py check`).
