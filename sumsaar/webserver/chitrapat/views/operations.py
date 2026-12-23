from datetime import timedelta
import os

from django.db.models import Count
from django.shortcuts import get_object_or_404
from django.utils import timezone
from django_celery_beat.models import CrontabSchedule, PeriodicTask
from rest_framework import generics, permissions, status
from rest_framework.response import Response
from rest_framework.views import APIView

from chitrapat.models import (
    ArticleVector,
    ClusterEntity,
    DataSource,
    PipelineEvent,
    RawArticle,
    RuntimeConfig,
    StoryCluster,
    SynthesizedArticle,
)
from chitrapat.serializers import (
    DataSourceSerializer,
    PipelineEventSerializer,
    RawArticleListSerializer,
    RuntimeConfigSerializer,
)
from chitrapat.tasks import fetch_articles_task, resynthesize_developing_clusters
from .pagination import StandardResultsPagination, apply_date_and_sort


class OpsPermission(permissions.BasePermission):
    """Enforce staff-only access when OPS_REQUIRE_AUTH is enabled."""

    def has_permission(self, request, view):
        require_auth = os.environ.get('OPS_REQUIRE_AUTH', 'False').lower() in (
            '1',
            'true',
            'yes',
        )
        if not require_auth:
            return True
        return bool(request.user and request.user.is_staff)


class FetchArticlesView(APIView):
    """Trigger on-demand RSS/source ingestion task."""

    permission_classes = [OpsPermission]

    def post(self, request):
        fetch_articles_task.delay()
        return Response(
            {'status': 'ok', 'message': 'Article fetch initiated.'},
            status=status.HTTP_202_ACCEPTED,
        )


class PipelineOverviewView(APIView):
    """Return high-level pipeline telemetry counts and 24h stage breakdown."""

    permission_classes = [OpsPermission]

    def get(self, request):
        since_24h = timezone.now() - timedelta(hours=24)
        cluster_counts = {
            row['status']: row['total']
            for row in StoryCluster.objects.values('status').annotate(total=Count('status'))
        }
        stage_rows = (
            PipelineEvent.objects.filter(created_at__gte=since_24h)
            .values('stage', 'outcome')
            .annotate(total=Count('id'))
        )
        return Response(
            {
                'raw_articles': RawArticle.objects.count(),
                'synthesized_articles': SynthesizedArticle.objects.count(),
                'article_vectors': ArticleVector.objects.count(),
                'clusters_by_status': cluster_counts,
                'recent_events': PipelineEvent.objects.count(),
                'stage_breakdown_24h': list(stage_rows),
            }
        )


class DataSourceListCreateView(generics.ListCreateAPIView):
    """List or create DB-backed DataSource entries."""

    permission_classes = [OpsPermission]
    queryset = DataSource.objects.order_by('-created_at')
    serializer_class = DataSourceSerializer


class DataSourceDetailView(generics.RetrieveUpdateDestroyAPIView):
    """Update (pause/blacklist/rate-limit) or delete a DataSource."""

    permission_classes = [OpsPermission]
    queryset = DataSource.objects.all()
    serializer_class = DataSourceSerializer


class DataSourceFetchView(APIView):
    """Trigger an on-demand fetch for a single DataSource."""

    permission_classes = [OpsPermission]

    def post(self, request, pk):
        source = get_object_or_404(DataSource, pk=pk)
        fetch_articles_task.delay(source_id=source.id)
        return Response(
            {'status': 'ok', 'message': f'Queued fetch for {source.name}.'},
            status=status.HTTP_202_ACCEPTED,
        )


class DataSourceEventsView(generics.ListAPIView):
    """List PipelineEvents for a specific DataSource with pagination, date range & sort."""

    permission_classes = [OpsPermission]
    serializer_class = PipelineEventSerializer
    pagination_class = StandardResultsPagination

    def get_queryset(self):
        qs = PipelineEvent.objects.filter(feed_id=self.kwargs['pk'])
        return apply_date_and_sort(
            qs,
            self.request,
            date_field='created_at',
            allowed_sorts={'newest': '-created_at', 'oldest': 'created_at'},
            default_sort='-created_at',
        )


class DataSourceArticlesView(generics.ListAPIView):
    """List RawArticles fetched from a specific DataSource with pagination, date range & sort."""

    permission_classes = [OpsPermission]
    serializer_class = RawArticleListSerializer
    pagination_class = StandardResultsPagination

    def get_queryset(self):
        qs = RawArticle.objects.filter(source_data__feed_id=self.kwargs['pk'])
        q = (self.request.query_params.get('q') or '').strip()
        if q:
            qs = qs.filter(url__icontains=q) | qs.filter(source_data__title__icontains=q)
        return apply_date_and_sort(
            qs,
            self.request,
            date_field='fetched_at',
            allowed_sorts={'newest': '-fetched_at', 'oldest': 'fetched_at'},
            default_sort='-fetched_at',
        )


class PipelineEventListView(generics.ListAPIView):
    """List PipelineEvents for the LLM Job Monitor with pagination, date range & sort."""

    permission_classes = [OpsPermission]
    serializer_class = PipelineEventSerializer
    pagination_class = StandardResultsPagination

    def get_queryset(self):
        qs = PipelineEvent.objects.all()
        q = (self.request.query_params.get('q') or '').strip()
        if q:
            qs = qs.filter(detail__icontains=q)
        return apply_date_and_sort(
            qs,
            self.request,
            date_field='created_at',
            allowed_sorts={'newest': '-created_at', 'oldest': 'created_at'},
            default_sort='-created_at',
        )


class ClusterActionView(APIView):
    """Curate StoryCluster status (settle/archive) or trigger re-synthesis."""

    permission_classes = [OpsPermission]

    def post(self, request, pk, action):
        cluster = get_object_or_404(StoryCluster, pk=pk)
        if action in ('settled', 'archived', 'developing'):
            cluster.status = action
            cluster.save(update_fields=['status', 'last_updated'])
            return Response({'id': cluster.id, 'status': cluster.status})
        if action == 'resynthesize':
            resynthesize_developing_clusters.delay()
            return Response(
                {'status': 'ok', 'message': f'Re-synthesis queued for cluster #{cluster.id}.'},
                status=status.HTTP_202_ACCEPTED,
            )
        return Response({'detail': 'Unknown action.'}, status=status.HTTP_400_BAD_REQUEST)


class ClusterItemsView(APIView):
    """Manually add or remove a RawArticle URL to/from a cluster's SynthesizedArticle."""

    permission_classes = [OpsPermission]

    def post(self, request, pk):
        cluster = get_object_or_404(StoryCluster, pk=pk)
        article = cluster.articles.first()
        if not article:
            return Response({'detail': 'No synthesized article in cluster.'}, status=404)

        raw_id = request.data.get('raw_article_id')
        op = request.data.get('operation', 'add')
        raw = get_object_or_404(RawArticle, pk=raw_id)

        sources = list(article.sources or [])
        if op == 'add' and raw.url not in sources:
            sources.append(raw.url)
        elif op == 'remove' and raw.url in sources:
            sources.remove(raw.url)

        article.sources = sources
        article.save(update_fields=['sources', 'updated_at'])
        return Response({'cluster_id': cluster.id, 'sources': article.sources})


class KeywordAnalyticsView(APIView):
    """Return top ClusterEntity mentions over a selectable timeframe."""

    permission_classes = [OpsPermission]

    def get(self, request):
        tf = request.query_params.get('timeframe', '24h')
        days_map = {'24h': 1, '7d': 7, '30d': 30, '90d': 90}
        days = days_map.get(tf, 1)
        cutoff = timezone.now() - timedelta(days=days)

        rows = (
            ClusterEntity.objects.filter(cluster__last_updated__gte=cutoff)
            .values('entity', 'entity_type')
            .annotate(count=Count('id'))
            .order_by('-count')[:20]
        )
        return Response({'timeframe': tf, 'results': list(rows)})


class RuntimeConfigView(APIView):
    """Read or update Beat schedules and RuntimeConfig knobs."""

    permission_classes = [OpsPermission]

    def get(self, request):
        configs = RuntimeConfigSerializer(RuntimeConfig.objects.all(), many=True).data
        tasks = [
            {
                'id': t.id,
                'name': t.name,
                'task': t.task,
                'enabled': t.enabled,
                'queue': t.queue or 'ingestion',
                'cron': (
                    f'{t.crontab.minute} {t.crontab.hour} {t.crontab.day_of_month} '
                    f'{t.crontab.month_of_year} {t.crontab.day_of_week}'
                    if t.crontab
                    else '*/15 * * * *'
                ),
            }
            for t in PeriodicTask.objects.select_related('crontab').order_by('id')
        ]
        return Response({'configs': configs, 'schedules': tasks})

    def post(self, request):
        for item in request.data.get('configs', []):
            RuntimeConfig.objects.update_or_create(
                key=item['key'],
                defaults={'value': item['value']},
            )
        for sched in request.data.get('schedules', []):
            task = PeriodicTask.objects.filter(id=sched.get('id')).first()
            if not task:
                continue
            if 'enabled' in sched:
                task.enabled = bool(sched['enabled'])
            parts = (sched.get('cron') or '').strip().split()
            if len(parts) == 5:
                cron, _ = CrontabSchedule.objects.get_or_create(
                    minute=parts[0],
                    hour=parts[1],
                    day_of_month=parts[2],
                    month_of_year=parts[3],
                    day_of_week=parts[4],
                )
                task.crontab = cron
            task.save()
        return Response({'status': 'ok'})
