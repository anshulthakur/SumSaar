# SumSaar - Project Context for Gemini

**IMPORTANT RULES**
- Always create and update a `steps.md` file in the docs folder to lay out the plan of action stepwise and keep updating each step once it is done. This will serve as a cross-chat and cross-system state.
- Always club your actions into batch requests to avoid making too many calls to the LLM servers and exhaust the rate limit.
- All tests and verification commands must be executed inside Docker containers (e.g., `docker compose -f docker/docker-compose.yml run --rm ...`), not on the host `venv/`.
- **Container Log Rotation & Bounded Retention:** Every Docker service must configure log rotation (`logging` with `max-size` and `max-file`) and explicit data/task retention policies (e.g., `PHOENIX_DEFAULT_RETENTION_POLICY_DAYS`, Flower `--max_tasks`, `RAW_ARTICLE_RETENTION_DAYS`) so no container accumulates unbounded storage or fills the disk.

## Rules to abide by

### Refactor and condense instead of incremental grift
* Instead of blindly adding every new feature as a standalone code addition, always consider refactoring the existing logic to include the incoming feature instead of incurring performance and design penalties of doing the same thing multiple times.

### Incremental Execution & Atomic Commits Protocol
* **Single Task / Step-by-Step Execution:** When addressing multi-item feedback, user reviews, or backlog items, execute one item at a time rather than bundling multiple distinct fixes together.
* **Granular Verification:** Verify and test each item independently so changes can be cleanly reviewed and staged in separate git commits before proceeding to the next task.

### Testing Protocols
* **Test Coverage:** Any functional addition to the backend or frontend must also be accompanied by creation or updation of test cases to ensure maximum code coverage.
* **Test-Driven Bugfixing:** When performing a bugfix, write a test first to reproduce the issue, verify that it fails, then write the fix, and test again to confirm it passes.
* **Targeted Test Execution:** Only run tests for the component(s) that changed.

### Theme Awareness & CSS Variables Protocol
* Never assume a dark-only or light-only environment when adding or editing frontend styles.
* **Mandatory Light/Dark Theme Compatibility:** Every frontend component, modal, drawer, table, or control **must** be fully theme-aware and render legibly in both light mode and dark mode.
* **Strict CSS Variable Usage:** Never hardcode static background colors, borders, or text colors (e.g. raw `#ffffff`, `#121212`, or Bootstrap static utility classes like `text-dark` or `bg-white` on primary text/containers). Always use design token CSS variables defined in `src/index.css`:
  * **Backgrounds:** `var(--bg-color)`, `var(--panel-bg)`, `var(--bg-black-color)`
  * **Borders:** `var(--panel-border)`
  * **Typography:** `var(--text-color)`, `var(--text-muted-color)`
  * **Inputs & Controls:** `var(--input-bg)`, `var(--input-border)`, `var(--btn-close-filter)`

### Backend and DRY principle
* Backend is written in Django and Django REST framework. Extend features already provided in these frameworks rather than creating cheap implementatons.
* Leverage class-based views, serializers, decorators, dependency injection and middlewares as much as possible instead of repeating code blocks.
* For python, put imports on the top of the file instead of importing at the place of first use.
* Prefer splitting the module into smaller files instead of a large monolithic file with separation of concerns.
* **Schema & Preferences Modeling:** Keep core consumption, analytics, and relational fields (e.g., `followed_topics`, `excluded_topics`, `interest_vector`, foreign keys, indexed columns) as dedicated model fields/tables. Consolidate pure UI/display knobs (e.g., `page_size`, `default_sort`, `theme`, `topic_rank_mode`) into a single `JSONField` (`ui_preferences`) validated on write with a strict Pydantic schema (`extra='forbid'`) and merged with defaults on read rather than adding a new DB column per UI setting.

### Frontend
* Frontend uses React framework, and Bootstrap 5 for styling. Use Bootstrap react components extensively instead of relying on hard coding CSS classes.
* Reserve use of explicit css classes and overrides where conventional component based approach does not work.
* Avoid large monolithic code and bloat, create reusable components and follow best industry practices.
* **Destructive Action Confirmation:** Every destructive or high-impact UI operation (e.g., removing an item from a cluster, deleting/blacklisting a source, splitting/archiving a cluster) **must** require an explicit confirmation modal before executing.


## 1. Objective
The goal of **SumSaar** is to build a news aggregation pipeline that:
1.  Ingests news stories from multiple sources including RSS feeds.
2.  Detects and groups semantically similar stories (deduplication/clustering).
3.  Synthesizes a single, comprehensive article from a cluster of related news items using LLMs.
4.  Provides a simple web interface to browse and read these consolidated stories.

## 2. Repository Structure
- **`sumsaar/`**: Main application code (RSS/social scrapers, crawler, clustering/synthesis pipeline).
  - **`sumsaar/webserver/`**: Django + DRF backend (`chitrapat/` modularized into `models/`, `serializers/`, `views/`, `tasks.py`, `urls.py`).
  - **`sumsaar/frontend/`**: Responsive React + Bootstrap 5 SPA (Reader UI + Operations Console).
- **`docker/`**: Docker artifacts (`docker-compose.yml`, `Django_Dockerfile`, `Celery_Dockerfile`, `requirements.txt`).
- **`docs/`**: Documentation, plans (`docs/plan/`), and stepwise progress tracker (`docs/steps.md`).

## 3. Technical Stack
- **Language**: Python (backend/pipeline) & JavaScript/React (frontend).
- **Backend & Database**: Django + Django REST Framework (DRF) + unified PostgreSQL 18 with `pgvector` (`HnswIndex` + GIN `SearchVectorField`).
- **Orchestration**: Celery + Redis + `django-celery-beat` with isolated `ingestion` and `llm` (`concurrency=1`) queues.
- **Frontend**: Responsive React + Bootstrap 5 SPA (Vite) for desktop & mobile browsers.
- **Data Ingestion**: `trafilatura` (primary) with Playwright fallback (`scrape_with_playwright`) for JS-heavy sites; supports `rss`, `reddit`, `twitter`, and `web` sources, plus cold archival of configurable >N-day `RawArticle` payloads.
- **Embeddings & Verification**: CPU-offloaded FastEmbed ONNX (`BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-base`) + `spaCy` NER (`en_core_web_sm`) (reserving 8 GB VRAM exclusively for the LLM).
- **LLM Integration**: Uses the `openai` SDK against any OpenAI-compatible backend (defaulting to Ollama at `http://192.168.111.150:11434/v1` with `qwen3.5:4b`, reasoning low/off, `num_ctx=8192`, and optional per-role overrides).
- **Data Validation**: Pydantic models + OpenAI structured JSON schema outputs.

## 4. Key Algorithms & Decisions
- **Similarity Detection**:
    - **Current Approach**: Two-stage semantic clustering — CPU FastEmbed (`BAAI/bge-small-en-v1.5`, 384-dim) + `pgvector` HNSW cosine search (`>= 0.80` / `CosineDistance < 0.20`, tiered `breaking` 48–72h vs `long_running` multi-month) followed by CPU cross-encoder (`BAAI/bge-reranker-base`) + `spaCy` NER entity verification (`ClusterEntity`).
    - **Discarded Approaches**: Latent Dirichlet Allocation (LDA) resulted in too many false groupings; Latent Semantic Analysis (LSA) was superseded by dense `pgvector` embeddings.
- **Consolidation**:
    - Uses LLMs to rewrite the set of related articles into a single piece.
    - **Challenges**:
        - Handling "updates" (e.g., evolving casualty numbers in a developing story).
        - Merging dense numerical data without confusion.
        - Processing speed when dealing with large clusters.

## 5. Known Issues & Constraints
- **Scraping**: Playwright integration can be flaky; the code currently handles exceptions by skipping failed downloads.
- **Entity Extraction**: Standard NER tools sometimes miss obvious subject entities (e.g., "gold" in a financial article).
- **Development Philosophy**: Focus on a minimal working prototype first to avoid getting overwhelmed by complex LLM options.
