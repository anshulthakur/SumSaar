from django.db.models import prefetch_related_objects
from rest_framework.response import Response
from rest_framework.views import APIView

from chitrapat.models import RawArticle
from chitrapat.serializers import SynthesizedArticleListSerializer
from chitrapat.serializers.articles import build_user_interaction_map
from sumsaar.search import hybrid_search


class HybridSearchView(APIView):
    """Hybrid search combining PostgreSQL tsvector and pgvector cosine distance (RRF)."""

    def get(self, request):
        query = (request.query_params.get('q') or '').strip()
        if not query:
            return Response({'results': [], 'count': 0})

        hits = hybrid_search(query)
        articles = [h['article'] for h in hits]
        prefetch_related_objects(articles, 'cluster__entities')
        all_urls = {u for a in articles for u in (a.sources or [])}
        raw_by_url = (
            {r.url: r for r in RawArticle.objects.filter(url__in=all_urls)}
            if all_urls
            else {}
        )
        imap = build_user_interaction_map([a.id for a in articles], request.user)
        ctx = {
            'request': request,
            'interaction_map': imap,
            'raw_articles_by_url': raw_by_url,
        }
        results = []
        for hit in hits:
            item = SynthesizedArticleListSerializer(hit['article'], context=ctx).data
            item['rrf_score'] = hit['rrf_score']
            results.append(item)
        return Response({'results': results, 'count': len(results)})
