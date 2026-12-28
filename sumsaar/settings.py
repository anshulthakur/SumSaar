import json
import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_DIRS = {
    'runtime': os.path.join(PROJECT_DIR, 'runtime'),
}


def _normalize_openai_base_url(url: str) -> str:
    url = url.rstrip('/')
    return url if url.endswith('/v1') else f'{url}/v1'


# LLM Configuration (OpenAI-compatible endpoint; local Ollama default)
_RAW_LLM_URL = os.getenv(
    'OPENAI_BASE_URL',
    os.getenv('OLLAMA_URL', 'http://192.168.111.150:11434/v1'),
)
OPENAI_BASE_URL = _normalize_openai_base_url(_RAW_LLM_URL)
OLLAMA_URL = OPENAI_BASE_URL  # Backward-compatible alias
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', 'ollama')
SUMMARY_LLM = os.getenv('SUMMARY_LLM', os.getenv('SUMMARY_MODEL', 'qwen3.5:4b'))
LLM_REASONING_LEVEL = os.getenv('LLM_REASONING_LEVEL', 'off')
LLM_NUM_CTX = int(os.getenv('LLM_NUM_CTX', '8192'))

# Optional JSON-encoded per-role overrides: {"FactExtractor": {"base_url": ..., "model": ..., "reasoning": ...}}
_RAW_ROLE_OVERRIDES = os.getenv('LLM_ROLE_OVERRIDES', '{}')
try:
    LLM_ROLE_OVERRIDES = json.loads(_RAW_ROLE_OVERRIDES)
except json.JSONDecodeError:
    LLM_ROLE_OVERRIDES = {}

# CPU-Offloaded Embeddings & Verification
EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'BAAI/bge-small-en-v1.5')
EMBEDDING_DIM = int(os.getenv('EMBEDDING_DIM', '384'))
RERANKER_MODEL = os.getenv('RERANKER_MODEL', 'BAAI/bge-reranker-base')
SIMILARITY_DISTANCE_THRESHOLD = float(
    os.getenv('SIMILARITY_DISTANCE_THRESHOLD', '0.28')
)  # Cosine similarity >= 0.72

# Tiered Search Windows & Cold Archival
BREAKING_WINDOW_HOURS = int(os.getenv('BREAKING_WINDOW_HOURS', '72'))
LONG_RUNNING_WINDOW_DAYS = int(os.getenv('LONG_RUNNING_WINDOW_DAYS', '180'))
RAW_ARTICLE_RETENTION_DAYS = int(os.getenv('RAW_ARTICLE_RETENTION_DAYS', '7'))

CRAWLER_URL = os.getenv('CRAWLER_URL', 'http://playwright:3000')
PLAYWRIGHT_WS_ENDPOINT = os.getenv(
    'PLAYWRIGHT_WS_ENDPOINT',
    CRAWLER_URL.replace('https://', 'wss://').replace('http://', 'ws://').rstrip('/') + '?ws=1',
)
