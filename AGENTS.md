# SumSaar - Project Context for Gemini

**IMPORTANT RULES**
- Always create and update a `steps.md` file in the docs folder to lay out the plan of action stepwise and keep updating each step once it is done. This will serve as a cross-chat and cross-system state.
- Always club your actions into batch requests to avoid making too many calls to the LLM servers and exhaust the rate limit.
- In case you want to write and execute tests to verify functionality, always do so within the virtual environment provided in the venv folder.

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

### Frontend
* Frontend uses React framework, and Bootstrap 5 for styling. Use Bootstrap react components extensively instead of relying on hard coding CSS classes.
* Reserve use of explicit css classes and overrides where conventional component based approach does not work.


## 1. Objective
The goal of **SumSaar** is to build a news aggregation pipeline that:
1.  Ingests news stories from multiple sources including RSS feeds.
2.  Detects and groups semantically similar stories (deduplication/clustering).
3.  Synthesizes a single, comprehensive article from a cluster of related news items using LLMs.
4.  Provides a simple web interface to browse and read these consolidated stories.

## 2. Repository Structure
- **`sumsaar/`**: Contains the main application code (scrapers, Pydantic models, similarity logic).
- **`dags/`**: Contains Apache Airflow DAGs for automation and pipelining.
- **`docker/`**: Contains Docker artifacts, including `docker-compose.yml` and `Dockerfile`s.
- **`docs/`**: Contains documentation, ideas, and conversation history.

## 3. Technical Stack
- **Language**: Python.
- **Orchestration**: Apache Airflow (configured with CeleryExecutor, Redis, and Postgres).
- **Frontend**: Streamlit (running as a service in Docker).
- **Data Ingestion**: `newspaper4k` integrated with Playwright (headless browsing) to handle JavaScript-heavy sites. Also interfaces with a `crawl4ai` Docker container to fetch content as Markdown.
- **LLM Integration**: Uses the `openai` library (replacing direct `ollama` usage) to support both local and paid cloud-based models.
- **Agents**: Combines custom-written AI agents with the `smolagents` library for refining summarization.
- **Data Validation**: Pydantic models used to constrain and validate JSON data structures.

## 4. Key Algorithms & Decisions
- **Similarity Detection**:
    - **Current Approach**: Latent Semantic Analysis (LSA). It has proven faster and more effective for this specific use case than LDA or pure LLM-based pairwise comparisons.
    - **Discarded Approaches**: Latent Dirichlet Allocation (LDA) resulted in too many false groupings.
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
