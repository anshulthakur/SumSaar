from rest_framework.response import Response
from rest_framework.views import APIView

from chitrapat.serializers import SynthesizedArticleListSerializer
from sumsaar.search import hybrid_search


class HybridSearchView(APIView):
    """Hybrid search combining PostgreSQL tsvector and pgvector cosine distance (RRF)."""

    def get(self, request):
        query = (request.query_params.get('q') or '').strip()
        if not query:
            return Response({'results': [], 'count': 0})

        hits = hybrid_search(query)
        results = []
        for hit in hits:
            item = SynthesizedArticleListSerializer(hit['article']).data
            item['rrf_score'] = hit['rrf_score']
            results.append(item)
        return Response({'results': results, 'count': len(results)})
