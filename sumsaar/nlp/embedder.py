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
    embedder = get_embedder()
    truncated = (text or '')[:4000]
    vector = next(embedder.embed([truncated]))
    return vector.tolist()
