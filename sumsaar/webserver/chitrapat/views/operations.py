from django.db.models import Count
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from chitrapat.models import (
    ArticleVector,
    PipelineEvent,
    RawArticle,
    StoryCluster,
    SynthesizedArticle,
)
from chitrapat.tasks import fetch_articles_task


class FetchArticlesView(APIView):
    """Trigger on-demand RSS/source ingestion task."""

    def post(self, request):
        fetch_articles_task.delay()
        return Response(
            {'status': 'ok', 'message': 'Article fetch initiated.'},
            status=status.HTTP_202_ACCEPTED,
        )


class PipelineOverviewView(APIView):
    """Return high-level pipeline telemetry counts."""

    def get(self, request):
        cluster_counts = {
            row['status']: row['total']
            for row in StoryCluster.objects.values('status').annotate(total=Count('status'))
        }
        return Response(
            {
                'raw_articles': RawArticle.objects.count(),
                'synthesized_articles': SynthesizedArticle.objects.count(),
                'article_vectors': ArticleVector.objects.count(),
                'clusters_by_status': cluster_counts,
                'recent_events': PipelineEvent.objects.count(),
            }
        )
