from typing import Dict, List

from django.contrib.postgres.search import SearchQuery, SearchRank
from django.db.models import F
from pgvector.django import CosineDistance

from chitrapat.models import SynthesizedArticle
from sumsaar.nlp import embed_text
from sumsaar.settings import EMBEDDING_MODEL


def hybrid_search(query: str, limit: int = 20, k: int = 60) -> List[Dict]:
    """
    Reciprocal Rank Fusion (RRF) over PostgreSQL tsvector BM25 rank
    and pgvector cosine distance.
    """
    cleaned = (query or '').strip()
    if not cleaned:
        return []

    search_query = SearchQuery(cleaned, search_type='websearch')
    bm25_qs = (
        SynthesizedArticle.objects.select_related('cluster')
        .exclude(cluster__status__in=['merged', 'rejected'])
        .filter(search_vector=search_query)
        .annotate(rank=SearchRank(F('search_vector'), search_query))
        .order_by('-rank')[: limit * 2]
    )

    query_vec = embed_text(cleaned)
    vec_qs = (
        SynthesizedArticle.objects.select_related('cluster', 'vector')
        .exclude(cluster__status__in=['merged', 'rejected'])
        .filter(vector__embedding_model=EMBEDDING_MODEL)
        .annotate(distance=CosineDistance('vector__embedding', query_vec))
        .order_by('distance')[: limit * 2]
    )

    scores: Dict[int, float] = {}
    articles_by_id: Dict[int, SynthesizedArticle] = {}

    for idx, art in enumerate(bm25_qs, start=1):
        articles_by_id[art.id] = art
        scores[art.id] = scores.get(art.id, 0.0) + 1.0 / (k + idx)

    for idx, art in enumerate(vec_qs, start=1):
        articles_by_id[art.id] = art
        scores[art.id] = scores.get(art.id, 0.0) + 1.0 / (k + idx)

    ranked_ids = sorted(scores.keys(), key=lambda aid: scores[aid], reverse=True)[:limit]
    return [
        {
            'article': articles_by_id[aid],
            'rrf_score': round(scores[aid], 6),
        }
        for aid in ranked_ids
    ]
