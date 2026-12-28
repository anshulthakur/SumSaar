import logging
from typing import List

from fastembed import TextEmbedding

from sumsaar.settings import EMBEDDING_MODEL

logger = logging.getLogger(__name__)

_EMBEDDER = None


def get_embedder() -> TextEmbedding:
    """Return a worker-level CPU ONNX FastEmbed singleton."""
    global _EMBEDDER
    if _EMBEDDER is None:
        logger.info('Loading FastEmbed model on CPU: %s', EMBEDDING_MODEL)
        _EMBEDDER = TextEmbedding(model_name=EMBEDDING_MODEL)
    return _EMBEDDER


def embed_text(text: str) -> List[float]:
    """Generate a normalized dense embedding vector for the given text."""
    return embed_texts([text])[0]


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Generate normalized dense embedding vectors for a batch of texts."""
    if not texts:
        return []
    embedder = get_embedder()
    truncated = [(t or '')[:4000] for t in texts]
    return [vec.tolist() for vec in embedder.embed(truncated)]
