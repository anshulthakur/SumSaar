Phase 3 handles Semantic Clustering and LLM Synthesis on the `llm` queue (`concurrency=1`), keeping all 8GB VRAM reserved for the LLM while running embeddings, reranking, and NER in 32GB system RAM.

---

### Step 1: Environment & Dependency Setup

* Include `fastembed`, `spacy` (`en_core_web_sm`), `pgvector`, and `openai` in `docker/requirements.txt`.
* Route `process_item_task` exclusively to the `llm` queue with `--concurrency=1`.

---

### Step 2: CPU-Offloaded L2 Semantic Embedding

* Replace per-call `SentenceTransformer('all-MiniLM-L6-v2')` in `sumsaar/pipeline.py` with a **worker-level singleton** using **FastEmbed (ONNX)** with `BAAI/bge-small-en-v1.5` (384-dim, English) on **CPU** behind a clean embedder interface (`EMBEDDING_MODEL` / `EMBEDDING_DIM` in `settings.py` + `embedding_model` tracked on `ArticleVector`), plus a `reembed_vectors` management command so a future switch to a multilingual model (e.g., `BAAI/bge-m3`) requires zero pipeline rewrites.
* Drop/re-embed any existing `ArticleVector` rows during the model migration so all vectors share the same embedding space.

---

### Step 3: Fast Retrieval via `pgvector`

* Query `ArticleVector` using a tiered window: **48–72 hours** for `breaking` stories, and an extended window + `ClusterEntity` overlap for **`long_running`** multi-month investigative arcs (e.g., geopolitical conflicts, trade deals).
* Filter candidates to cosine similarity **>= 0.80** (`CosineDistance('embedding', embedding) < 0.20`).
* If zero candidates pass, branch to **New Story**. Otherwise, proceed to Step 4.

---

### Step 4: L3 Event Verification (CPU Reranker + NER)

* Run **FastEmbed Cross-Encoder** (`BAAI/bge-reranker-base`) + **spaCy** (`en_core_web_sm`) NER entity overlap (GPE, ORG, PERSON, EVENT, DATE) on CPU—seeding from the existing prototype in `sumsaar/pipeline2.py`.
* If locations, dates, or reranker score reject the match, classify as a distinct event and branch to **New Story**.

---

### Step 5: VRAM-Safe LLM Synthesis (`qwen3.5:4b` via OpenAI SDK)

* Configure the `openai` SDK client with a default endpoint (`OPENAI_BASE_URL=http://192.168.111.150:11434/v1`, `SUMMARY_LLM=qwen3.5:4b`, **reasoning level set to low/off**, `num_ctx=8192`) plus optional **per-role overrides** (`FactExtractor`, `Summarizer`, `StoryUpdater`) so different stages can target different models/servers (or a LiteLLM proxy).
* Fix `LLM.generate()` to use proper OpenAI structured JSON schema parsing and **remove error-swallowing** (do not persist `title='Error'` articles; raise so Celery retry/backoff handles transient failures and logs to `PipelineEvent`).
* **New Story:** Run `Summarizer` to create `StoryCluster`, `SynthesizedArticle`, and `ArticleVector`.
* **Update Story:** Run `FactExtractor` + `StoryUpdater` to append atomic facts to `facts_timeline`, resolve chronological/numerical conflicts, update `content` and `sources`, and update `ArticleVector`.

---

### Component Execution Summary

| Processing Stage | Technology | Hardware | Core Objective |
| --- | --- | --- | --- |
| **L2 Embedding** | FastEmbed ONNX (`bge-small-en-v1.5`) | CPU / RAM | Generate 384-dim vectors without touching VRAM. |
| **Retrieval** | PostgreSQL (`pgvector` + HNSW) | CPU / RAM | Cosine similarity >= 0.80 within 48–72h window. |
| **L3 Verification** | `bge-reranker-base` + `spaCy` NER | CPU / RAM | Prevent false merges on distinct events. |
| **LLM Synthesis** | `qwen3.5:4b` (Ollama, reasoning low/off) | 8GB VRAM | Structured JSON fact extraction & story synthesis. |
