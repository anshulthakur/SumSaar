from datetime import timedelta
import json
import os
import urllib.request

from celery import current_app as celery_app
from django.conf import settings
from django.db.models import Count, Q
from django.shortcuts import get_object_or_404
from django.utils import timezone
from django_celery_beat.models import CrontabSchedule, PeriodicTask
import redis

from sumsaar.runtime_config import get_runtime_config
from sumsaar.settings import EMBEDDING_MODEL, OPENAI_BASE_URL, RERANKER_MODEL, SUMMARY_LLM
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
from chitrapat.serializers.operations import build_source_telemetry_map
from chitrapat.tasks import (
    compact_developing_clusters,
    fetch_articles_task,
    resynthesize_developing_clusters,
)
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


def _probe_llm_hardware(base_url: str, model_name: str) -> dict:
    """Probe Ollama /api/ps for GPU VRAM vs CPU usage; degrade gracefully for non-Ollama/non-GPU."""
    root = (base_url or '').rstrip('/')
    if root.endswith('/v1'):
        root = root[:-3]
    result = {
        'backend': 'openai_compatible',
        'status': 'unknown',
        'compute_mode': 'cpu_or_remote',
        'vram_used_gb': None,
        'ram_used_gb': None,
        'loaded_models': [],
    }
    if not root.startswith(('http://', 'https://')):
        return result
    try:
        req = urllib.request.Request(f'{root}/api/ps', method='GET')
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            payload = json.loads(resp.read().decode('utf-8'))
        models = payload.get('models') or []
        total_vram = sum(int(m.get('size_vram') or 0) for m in models)
        total_size = sum(int(m.get('size') or 0) for m in models)
        result['backend'] = 'ollama'
        result['status'] = 'online'
        result['loaded_models'] = [m.get('name') for m in models if m.get('name')]
        result['vram_used_gb'] = round(total_vram / (1024 ** 3), 2)
        result['ram_used_gb'] = round(total_size / (1024 ** 3), 2)
        if not models:
            result['compute_mode'] = 'idle'
        elif total_vram > 0:
            result['compute_mode'] = 'gpu'
        else:
            result['compute_mode'] = 'cpu'
    except Exception:
        pass
    return result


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
        queues = [
            {'name': 'ingestion', 'concurrency': 4, 'active': 0, 'pending': 0, 'worker_status': 'offline'},
            {'name': 'llm', 'concurrency': 1, 'active': 0, 'pending': 0, 'worker_status': 'offline'},
        ]
        try:
            broker = getattr(settings, 'CELERY_BROKER_URL', '')
            if broker:
                client = redis.from_url(broker, socket_connect_timeout=0.5, socket_timeout=0.5)
                for q in queues:
                    q['pending'] = int(client.llen(q['name']) or 0)
            insp = celery_app.control.inspect(timeout=0.3)
            active_queues = insp.active_queues() or {}
            for _worker_name, q_list in active_queues.items():
                for q_info in q_list or []:
                    q_name = q_info.get('name')
                    for q in queues:
                        if q['name'] == q_name:
                            q['worker_status'] = 'online'
            active_map = insp.active() or {}
            for _worker_name, tasks in active_map.items():
                for t in tasks or []:
                    rk = (t.get('delivery_info') or {}).get('routing_key')
                    for q in queues:
                        if rk == q['name']:
                            q['active'] += 1
                            q['worker_status'] = 'online'
        except Exception:
            pass

        llm_probe = _probe_llm_hardware(
            get_runtime_config('OPENAI_BASE_URL', OPENAI_BASE_URL),
            get_runtime_config('SUMMARY_LLM', SUMMARY_LLM),
        )

        return Response(
            {
                'raw_articles': RawArticle.objects.count(),
                'synthesized_articles': SynthesizedArticle.objects.count(),
                'article_vectors': ArticleVector.objects.count(),
                'clusters_by_status': cluster_counts,
                'recent_events': PipelineEvent.objects.count(),
                'stage_breakdown_24h': list(stage_rows),
                'queues': queues,
                'hardware_and_models': {
                    'embedder': f'{EMBEDDING_MODEL} (ONNX)',
                    'reranker': RERANKER_MODEL,
                    'embedder_device': 'cpu',
                    'llm': llm_probe,
                },
            }
        )


class DataSourceListCreateView(generics.ListCreateAPIView):
    """List or create DB-backed DataSource entries."""

    permission_classes = [OpsPermission]
    queryset = DataSource.objects.order_by('-created_at')
    serializer_class = DataSourceSerializer

    def get_serializer_context(self):
        ctx = super().get_serializer_context()
        if self.request.method == 'GET':
            ids = list(self.get_queryset().values_list('id', flat=True))
            ctx['telemetry_map'] = build_source_telemetry_map(ids)
        return ctx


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


class DataSourceBulkActionView(APIView):
    """Bulk fetch or pause/resume multiple DataSources."""

    permission_classes = [OpsPermission]

    def post(self, request):
        ids = request.data.get('ids') or []
        action = request.data.get('action')
        sources = DataSource.objects.filter(pk__in=ids, is_blacklisted=False)
        if action == 'fetch':
            count = 0
            for src in sources:
                fetch_articles_task.delay(source_id=src.id)
                count += 1
            return Response(
                {'status': 'ok', 'queued': count},
                status=status.HTTP_202_ACCEPTED,
            )
        if action in ('pause', 'resume'):
            updated = sources.update(is_active=(action == 'resume'))
            return Response({'status': 'ok', 'updated': updated})
        return Response({'detail': 'Unsupported bulk action.'}, status=status.HTTP_400_BAD_REQUEST)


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
            qs = qs.filter(Q(url__icontains=q) | Q(source_data__title__icontains=q))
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
            resynthesize_developing_clusters.delay(cluster_id=cluster.id)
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


class ClusterLeadImageView(APIView):
    """Persist a selected lead_image onto the cluster's SynthesizedArticle."""

    permission_classes = [OpsPermission]

    def post(self, request, pk):
        cluster = get_object_or_404(StoryCluster, pk=pk)
        article = cluster.articles.first()
        if not article:
            return Response({'detail': 'No synthesized article in cluster.'}, status=404)
        article.lead_image = request.data.get('lead_image') or {}
        article.save(update_fields=['lead_image', 'updated_at'])
        return Response({'cluster_id': cluster.id, 'lead_image': article.lead_image})


class ClusterSplitView(APIView):
    """Split selected source URLs into a new StoryCluster."""

    permission_classes = [OpsPermission]

    def post(self, request, pk):
        cluster = get_object_or_404(StoryCluster, pk=pk)
        article = cluster.articles.first()
        if not article:
            return Response({'detail': 'No synthesized article in cluster.'}, status=404)
        split_urls = set(request.data.get('urls') or [])
        remaining = [u for u in (article.sources or []) if u not in split_urls]
        moved = [u for u in (article.sources or []) if u in split_urls]
        if not moved:
            return Response({'detail': 'No matching URLs to split.'}, status=400)

        article.sources = remaining
        article.save(update_fields=['sources', 'updated_at'])
        new_cluster = StoryCluster.objects.create(title=f'{cluster.title} (Split)')
        SynthesizedArticle.objects.create(
            cluster=new_cluster,
            headline=f'{article.headline} (Split)',
            content=article.content,
            topics=article.topics,
            sources=moved,
        )
        return Response({'new_cluster_id': new_cluster.id, 'moved_sources': moved})


class ClusterMergeView(APIView):
    """Merge another StoryCluster's sources into this cluster."""

    permission_classes = [OpsPermission]

    def post(self, request, pk):
        target = get_object_or_404(StoryCluster, pk=pk)
        source_id = request.data.get('source_cluster_id')
        source_cluster = get_object_or_404(StoryCluster, pk=source_id)
        target_art = target.articles.first()
        source_art = source_cluster.articles.first()
        if not target_art or not source_art:
            return Response({'detail': 'Both clusters must have articles.'}, status=400)

        merged_sources = list(dict.fromkeys([*(target_art.sources or []), *(source_art.sources or [])]))
        target_art.sources = merged_sources
        target_art.save(update_fields=['sources', 'updated_at'])
        source_cluster.status = 'archived'
        source_cluster.save(update_fields=['status', 'last_updated'])
        return Response({'cluster_id': target.id, 'merged_sources': merged_sources})


class ClusterCompactView(APIView):
    """Trigger asynchronous compaction of overlapping developing clusters."""

    permission_classes = [OpsPermission]

    def post(self, request):
        compact_developing_clusters.delay()
        return Response(
            {'status': 'ok', 'message': 'Cluster compaction queued.'},
            status=status.HTTP_202_ACCEPTED,
        )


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
