from datetime import timedelta
import json
import os
import re
import time
from urllib.parse import urlparse
import urllib.request

from celery import current_app as celery_app
from django.conf import settings
from django.contrib.postgres.search import SearchVector
from django.db.models import Aggregate, Avg, Count, FloatField, Max, Q
from django.shortcuts import get_object_or_404
from django.utils import timezone
from django_celery_beat.models import CrontabSchedule, PeriodicTask
import redis

from sumsaar.nlp import embed_text, extract_entities
from sumsaar.runtime_config import get_runtime_config, invalidate_runtime_config_cache
from sumsaar.settings import EMBEDDING_MODEL, OPENAI_BASE_URL, RERANKER_MODEL, SUMMARY_LLM
from rest_framework import generics, permissions, status
from rest_framework.response import Response
from rest_framework.views import APIView

from chitrapat.discovery import discover_source
from chitrapat.models import (
    ArticleVector,
    ClusterEntity,
    DataSource,
    InaccuracyFlag,
    PipelineEvent,
    RawArticle,
    RuntimeConfig,
    StoryCluster,
    SynthesizedArticle,
    UserInteraction,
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


def _resolve_task_priority(request, default_mode: str = 'immediate') -> tuple[str, int]:
    """Map 'immediate'/'normal' queue mode to Redis priority (0=highest, 9=background)."""
    raw = ''
    if request is not None:
        raw = str(
            (request.data.get('priority') if hasattr(request, 'data') and isinstance(request.data, dict) else '')
            or request.query_params.get('priority')
            or ''
        ).strip().lower()
    mode = raw or default_mode
    if mode in ('normal', 'background', '9', 'low'):
        return 'normal', 9
    return 'immediate', 0


def _enqueue_task(task, *args, request=None, default_mode: str = 'immediate', **kwargs) -> str:
    mode, priority = _resolve_task_priority(request, default_mode=default_mode)
    task.apply_async(args=args, kwargs=kwargs, priority=priority)
    return mode


class FetchArticlesView(APIView):
    """Trigger on-demand RSS/source ingestion task."""

    permission_classes = [permissions.IsAdminUser]

    def post(self, request):
        mode = _enqueue_task(fetch_articles_task, request=request)
        return Response(
            {'status': 'ok', 'priority': mode, 'message': 'Article fetch initiated.'},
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


_OVERVIEW_PROBE_CACHE: dict = {'ts': 0.0, 'queues': None, 'llm_probe': None}


class _PercentileCont(Aggregate):
    function = 'percentile_cont'
    name = 'percentile_cont'
    output_field = FloatField()
    template = '%(function)s(%(percentile)s) WITHIN GROUP (ORDER BY %(expressions)s)'


class PipelineOverviewView(APIView):
    """Return high-level pipeline telemetry counts and 24h stage breakdown."""

    permission_classes = [permissions.IsAdminUser]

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
        noise_filtered_24h = PipelineEvent.objects.filter(
            created_at__gte=since_24h,
            stage='dedup',
            outcome='dropped',
            error_code='noise_filtered',
        ).count()
        latency_rows = (
            PipelineEvent.objects.filter(created_at__gte=since_24h, duration_ms__isnull=False)
            .values('stage')
            .annotate(
                samples=Count('id'),
                avg_ms=Avg('duration_ms'),
                p50_ms=_PercentileCont('duration_ms', percentile=0.5),
                p95_ms=_PercentileCont('duration_ms', percentile=0.95),
                max_ms=Max('duration_ms'),
            )
        )
        stage_latencies_24h = {
            row['stage']: {
                'samples': row['samples'],
                'avg_ms': int(round(row['avg_ms'] or 0)),
                'p50_ms': int(round(row['p50_ms'] or 0)),
                'p95_ms': int(round(row['p95_ms'] or 0)),
                'max_ms': int(round(row['max_ms'] or 0)),
            }
            for row in latency_rows
        }
        now_mono = time.monotonic()
        if (
            _OVERVIEW_PROBE_CACHE['queues'] is not None
            and (now_mono - _OVERVIEW_PROBE_CACHE['ts']) < 10.0
        ):
            queues = _OVERVIEW_PROBE_CACHE['queues']
            llm_probe = _OVERVIEW_PROBE_CACHE['llm_probe']
        else:
            queues = [
                {'name': 'ingestion', 'concurrency': 4, 'active': 0, 'pending': 0, 'worker_status': 'offline'},
                {'name': 'llm', 'concurrency': 1, 'active': 0, 'pending': 0, 'worker_status': 'offline'},
            ]
            try:
                broker = getattr(settings, 'CELERY_BROKER_URL', '')
                if broker:
                    client = redis.from_url(broker, socket_connect_timeout=0.5, socket_timeout=0.5)
                    for q in queues:
                        q['pending'] = sum(
                            int(client.llen(k) or 0)
                            for k in (q['name'], f"{q['name']}:3", f"{q['name']}:6", f"{q['name']}:9")
                        )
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
            _OVERVIEW_PROBE_CACHE['ts'] = now_mono
            _OVERVIEW_PROBE_CACHE['queues'] = queues
            _OVERVIEW_PROBE_CACHE['llm_probe'] = llm_probe

        return Response(
            {
                'raw_articles': RawArticle.objects.count(),
                'synthesized_articles': SynthesizedArticle.objects.count(),
                'article_vectors': ArticleVector.objects.count(),
                'clusters_by_status': cluster_counts,
                'recent_events': PipelineEvent.objects.count(),
                'stage_breakdown_24h': list(stage_rows),
                'stage_latencies_24h': stage_latencies_24h,
                'noise_filtered_24h': noise_filtered_24h,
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

    permission_classes = [permissions.IsAdminUser]
    queryset = DataSource.objects.order_by('-created_at')
    serializer_class = DataSourceSerializer
    pagination_class = StandardResultsPagination

    def list(self, request, *args, **kwargs):
        qs = self.filter_queryset(self.get_queryset())
        page = self.paginate_queryset(qs)
        items = page if page is not None else list(qs)
        ctx = self.get_serializer_context()
        ctx['telemetry_map'] = build_source_telemetry_map([s.id for s in items])
        serializer = self.get_serializer(items, many=True, context=ctx)
        if page is not None:
            return self.get_paginated_response(serializer.data)
        return Response(serializer.data)


class DataSourceDetailView(generics.RetrieveUpdateDestroyAPIView):
    """Update (pause/blacklist/rate-limit) or delete a DataSource."""

    permission_classes = [permissions.IsAdminUser]
    queryset = DataSource.objects.all()
    serializer_class = DataSourceSerializer


class DataSourceFetchView(APIView):
    """Trigger an on-demand fetch for a single DataSource."""

    permission_classes = [permissions.IsAdminUser]

    def post(self, request, pk):
        source = get_object_or_404(DataSource, pk=pk)
        mode = _enqueue_task(fetch_articles_task, request=request, source_id=source.id)
        return Response(
            {'status': 'ok', 'priority': mode, 'message': f'Queued fetch for {source.name}.'},
            status=status.HTTP_202_ACCEPTED,
        )


class DataSourceDiscoverView(APIView):
    """Discover RSS/Atom feeds and SSR/JS rendering hints for a pasted URL."""

    permission_classes = [permissions.IsAdminUser]

    def post(self, request):
        url = (request.data.get('url') or '').strip()
        if not url:
            return Response({'detail': 'url is required.'}, status=400)
        return Response(discover_source(url))


class DataSourceBulkActionView(APIView):
    """Bulk fetch or pause/resume multiple DataSources."""

    permission_classes = [permissions.IsAdminUser]

    def post(self, request):
        raw_ids = request.data.get('ids') or []
        action = request.data.get('action')
        if not isinstance(raw_ids, list) or not raw_ids:
            return Response({'detail': 'ids must be a non-empty list.'}, status=400)
        try:
            ids = [int(i) for i in raw_ids]
        except (TypeError, ValueError):
            return Response({'detail': 'ids must contain valid integers.'}, status=400)
        if action not in ('fetch', 'pause', 'resume'):
            return Response({'detail': 'Invalid bulk action.'}, status=400)
        sources = DataSource.objects.filter(pk__in=ids, is_blacklisted=False)
        if action == 'fetch':
            count = 0
            for src in sources:
                _enqueue_task(fetch_articles_task, request=request, source_id=src.id)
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

    permission_classes = [permissions.IsAdminUser]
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

    permission_classes = [permissions.IsAdminUser]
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

    permission_classes = [permissions.IsAdminUser]
    serializer_class = PipelineEventSerializer
    pagination_class = StandardResultsPagination

    def get_queryset(self):
        qs = PipelineEvent.objects.all()
        stage = (self.request.query_params.get('stage') or '').strip().lower()
        if stage and stage != 'all':
            qs = qs.filter(stage=stage)
        outcome = (self.request.query_params.get('outcome') or '').strip().lower()
        if outcome and outcome != 'all':
            qs = qs.filter(outcome=outcome)
        q = (self.request.query_params.get('q') or '').strip()
        if q:
            num_str = q.lstrip('#').strip()
            query_filter = (
                Q(detail__icontains=q)
                | Q(stage__icontains=q)
                | Q(outcome__icontains=q)
                | Q(error_code__icontains=q)
                | Q(source_type__icontains=q)
            )
            if num_str.isdigit():
                num_val = int(num_str)
                query_filter |= Q(id=num_val) | Q(feed_id=num_val)
            qs = qs.filter(query_filter)
        return apply_date_and_sort(
            qs,
            self.request,
            date_field='created_at',
            allowed_sorts={'newest': '-created_at', 'oldest': 'created_at'},
            default_sort='-created_at',
        )


class ClusterActionView(APIView):
    """Curate StoryCluster status (settle/archive) or trigger re-synthesis."""

    permission_classes = [permissions.IsAdminUser]

    def post(self, request, pk, action):
        cluster = get_object_or_404(StoryCluster, pk=pk)
        if action in ('settled', 'archived', 'developing', 'merged', 'rejected'):
            cluster.status = action
            cluster.save(update_fields=['status', 'last_updated'])
            if action in ('merged', 'rejected'):
                ArticleVector.objects.filter(article__cluster=cluster).delete()
            return Response({'id': cluster.id, 'status': cluster.status})
        if action == 'resynthesize':
            mode = _enqueue_task(
                resynthesize_developing_clusters, request=request, cluster_id=cluster.id
            )
            return Response(
                {'status': 'ok', 'priority': mode, 'message': f'Re-synthesis queued for cluster #{cluster.id}.'},
                status=status.HTTP_202_ACCEPTED,
            )
        return Response({'detail': 'Unknown action.'}, status=status.HTTP_400_BAD_REQUEST)


class ClusterItemsView(APIView):
    """Manually add or remove a RawArticle URL to/from a cluster's SynthesizedArticle."""

    permission_classes = [permissions.IsAdminUser]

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
        elif op not in ('add', 'remove'):
            return Response({'detail': 'operation must be add or remove.'}, status=400)

        article.sources = sources
        article.save(update_fields=['sources', 'updated_at'])
        return Response({'cluster_id': cluster.id, 'sources': article.sources})


class ClusterLeadImageView(APIView):
    """Persist a selected lead_image onto the cluster's SynthesizedArticle."""

    permission_classes = [permissions.IsAdminUser]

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

    permission_classes = [permissions.IsAdminUser]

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
        if not remaining:
            return Response({'detail': 'Cannot split all sources out of a cluster.'}, status=400)

        article.sources = remaining
        article.save(update_fields=['sources', 'updated_at'])
        new_cluster = StoryCluster.objects.create(title=f'{cluster.title} (Split)')
        new_art = SynthesizedArticle.objects.create(
            cluster=new_cluster,
            headline=f'{article.headline} (Split)',
            content=article.content,
            topics=article.topics,
            sources=moved,
        )
        SynthesizedArticle.objects.filter(pk=new_art.pk).update(
            search_vector=SearchVector('headline', 'content')
        )
        ArticleVector.objects.create(
            article=new_art,
            embedding_model=EMBEDDING_MODEL,
            embedding=embed_text(f'{new_art.headline}\n{new_art.content}'),
        )
        for ent, etype in extract_entities(f'{new_art.headline}\n{new_art.content}'):
            ClusterEntity.objects.get_or_create(
                cluster=new_cluster, entity=ent[:255], entity_type=etype[:50]
            )
        return Response({'new_cluster_id': new_cluster.id, 'moved_sources': moved})


class ClusterMergeView(APIView):
    """Merge another StoryCluster's sources into this cluster."""

    permission_classes = [permissions.IsAdminUser]

    def post(self, request, pk):
        target = get_object_or_404(StoryCluster, pk=pk)
        source_id = request.data.get('source_cluster_id')
        if str(source_id) == str(pk):
            return Response({'detail': 'Cannot merge a cluster into itself.'}, status=400)
        source_cluster = get_object_or_404(StoryCluster, pk=source_id)
        target_art = target.articles.first()
        source_art = source_cluster.articles.first()
        if not target_art or not source_art:
            return Response({'detail': 'Both clusters must have articles.'}, status=400)

        from sumsaar.pipeline import merge_clusters_db

        merged_sources, _, _ = merge_clusters_db(target_art, [source_art])
        return Response({'cluster_id': target.id, 'merged_sources': merged_sources})


class ClusterCompactView(APIView):
    """Trigger asynchronous compaction of overlapping developing clusters."""

    permission_classes = [permissions.IsAdminUser]

    def post(self, request):
        mode = _enqueue_task(compact_developing_clusters, request=request)
        return Response(
            {'status': 'ok', 'priority': mode, 'message': 'Cluster compaction queued.'},
            status=status.HTTP_202_ACCEPTED,
        )


def _timeframe_cutoff(tf: str):
    """Return the UTC cutoff datetime for a 24h/7d/30d/90d analytics timeframe."""
    days_map = {'24h': 1, '7d': 7, '30d': 30, '90d': 90}
    return timezone.now() - timedelta(days=days_map.get(tf, 1))


class KeywordAnalyticsView(APIView):
    """Return top ClusterEntity mentions over a selectable timeframe."""

    permission_classes = [permissions.IsAdminUser]

    def get(self, request):
        tf = request.query_params.get('timeframe', '24h')
        cutoff = _timeframe_cutoff(tf)

        rows = (
            ClusterEntity.objects.filter(cluster__last_updated__gte=cutoff)
            .values('entity', 'entity_type')
            .annotate(count=Count('id'))
            .order_by('-count')[:20]
        )
        return Response({'timeframe': tf, 'results': list(rows)})


class FeedbackAnalyticsView(APIView):
    """Aggregate corpus-normalized, gently recency-weighted downvoted topics and clusters."""

    permission_classes = [permissions.IsAdminUser]

    def get(self, request):
        tf = request.query_params.get('timeframe', '24h')
        cutoff = _timeframe_cutoff(tf)
        now = timezone.now()
        window_hours = max(24.0, (now - cutoff).total_seconds() / 3600.0)
        # Gentle half-life (>= 48h) so recent votes nudge without creating a feedback loop.
        half_life_hours = max(48.0, window_hours * 0.5)

        interactions = UserInteraction.objects.filter(
            interaction_type__in=['like', 'downvote'],
            timestamp__gte=cutoff,
        ).values_list('article_id', 'interaction_type', 'timestamp')

        weighted_by_article = {}
        raw_by_article = {}
        for aid, itype, ts in interactions:
            age_hours = max(0.0, (now - ts).total_seconds() / 3600.0)
            decay = 0.5 ** (age_hours / half_life_hours)
            w_bucket = weighted_by_article.setdefault(aid, {'like': 0.0, 'downvote': 0.0})
            r_bucket = raw_by_article.setdefault(aid, {'like': 0, 'downvote': 0})
            w_bucket[itype] += decay
            r_bucket[itype] += 1

        articles = list(
            SynthesizedArticle.objects.select_related('cluster')
            .exclude(cluster__status__in=['merged', 'rejected'])
            .filter(Q(updated_at__gte=cutoff) | Q(id__in=raw_by_article.keys()))
            .order_by('-updated_at')
        )

        topic_stats = {}
        downvoted_articles = []
        global_w_downvotes = 0.0
        for art in articles:
            r_counts = raw_by_article.get(art.id, {'like': 0, 'downvote': 0})
            w_counts = weighted_by_article.get(art.id, {'like': 0.0, 'downvote': 0.0})
            global_w_downvotes += w_counts['downvote']

            for t in art.topics or []:
                bucket = topic_stats.setdefault(
                    t,
                    {
                        'topic': t,
                        'downvotes': 0,
                        'likes': 0,
                        'clusters': 0,
                        'total_clusters': 0,
                        'w_downvotes': 0.0,
                        'w_likes': 0.0,
                    },
                )
                bucket['total_clusters'] += 1
                bucket['downvotes'] += r_counts['downvote']
                bucket['likes'] += r_counts['like']
                bucket['w_downvotes'] += w_counts['downvote']
                bucket['w_likes'] += w_counts['like']
                if r_counts['downvote'] > 0:
                    bucket['clusters'] += 1

            if r_counts['downvote'] > 0:
                downvoted_articles.append((art, r_counts))

        downvoted_articles.sort(
            key=lambda item: (-item[1]['downvote'], item[1]['like'], -item[0].updated_at.timestamp())
        )

        clusters = []
        for art, r_counts in downvoted_articles[:20]:
            sources_set = set()
            for s in art.sources or []:
                if isinstance(s, dict):
                    label = s.get('outlet') or urlparse(s.get('url', '')).netloc or s.get('url', '')
                else:
                    label = urlparse(str(s)).netloc or str(s)
                if label:
                    sources_set.add(label)
            clusters.append(
                {
                    'cluster_id': art.cluster_id,
                    'article_id': art.id,
                    'headline': art.headline,
                    'status': art.cluster.status,
                    'topics': art.topics or [],
                    'downvotes': r_counts['downvote'],
                    'likes': r_counts['like'],
                    'sources': sorted(sources_set),
                }
            )

        # Bayesian smoothing across the full active article base prevents high-volume broad topics
        # (e.g., a country/state tag with 49 normal articles and 1 bad post) from being penalized.
        prior_strength = 5.0
        baseline_rate = global_w_downvotes / max(1, len(articles))

        topics = []
        for bucket in topic_stats.values():
            if bucket['downvotes'] <= 0:
                continue
            total_votes = bucket['downvotes'] + bucket['likes']
            effective_neg = max(0.0, bucket['w_downvotes'] - 0.5 * bucket['w_likes'])
            denom = bucket['total_clusters'] + prior_strength
            smoothed_score = (effective_neg + prior_strength * baseline_rate) / denom
            topics.append(
                {
                    'topic': bucket['topic'],
                    'downvotes': bucket['downvotes'],
                    'likes': bucket['likes'],
                    'clusters': bucket['clusters'],
                    'total_clusters': bucket['total_clusters'],
                    'score': round(smoothed_score, 3),
                    'downvote_ratio': round(bucket['downvotes'] / total_votes, 2) if total_votes else 0.0,
                }
            )
        topics.sort(key=lambda r: (-r['score'], -r['downvotes'], r['likes'], r['topic']))

        open_flags = [
            {
                'id': f.id,
                'article_id': f.article_id,
                'cluster_id': f.article.cluster_id,
                'headline': f.article.headline,
                'target_type': f.target_type,
                'target_index': f.target_index,
                'target_excerpt': f.target_excerpt,
                'reason': f.reason,
                'reporter': f.user.username if f.user else 'guest',
                'created_at': f.created_at.isoformat(),
            }
            for f in InaccuracyFlag.objects.select_related('article', 'user')
            .filter(status='open', created_at__gte=cutoff)
            .order_by('-created_at')[:30]
        ]

        return Response({'timeframe': tf, 'topics': topics[:20], 'clusters': clusters, 'flags': open_flags})


class FlagActionView(APIView):
    """Mark an InaccuracyFlag as resolved or dismissed."""

    permission_classes = [permissions.IsAdminUser]

    def post(self, request, pk, action):
        flag = get_object_or_404(InaccuracyFlag, pk=pk)
        if action not in ('resolved', 'dismissed', 'open'):
            return Response(
                {'detail': 'Invalid flag action.'},
                status=status.HTTP_400_BAD_REQUEST,
            )
        flag.status = action
        flag.save(update_fields=['status'])
        return Response({'id': flag.id, 'status': flag.status})


class RuntimeConfigView(APIView):
    """Read or update Beat schedules and RuntimeConfig knobs."""

    permission_classes = [permissions.IsAdminUser]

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
        configs_payload = request.data.get('configs', [])
        schedules_payload = request.data.get('schedules', [])
        if not isinstance(configs_payload, list) or not isinstance(schedules_payload, list):
            return Response({'detail': 'configs and schedules must be lists.'}, status=400)
        for item in configs_payload:
            if not isinstance(item, dict) or not item.get('key') or 'value' not in item:
                return Response({'detail': 'Each config item requires key and value.'}, status=400)
        for sched in schedules_payload:
            if not isinstance(sched, dict):
                return Response({'detail': 'Each schedule must be an object.'}, status=400)
            cron_str = (sched.get('cron') or '').strip()
            if cron_str and len(cron_str.split()) != 5:
                return Response({'detail': f'Invalid 5-field cron expression: {cron_str}'}, status=400)

        for item in configs_payload:
            RuntimeConfig.objects.update_or_create(
                key=str(item['key']),
                defaults={'value': item['value']},
            )
        if configs_payload:
            invalidate_runtime_config_cache()
        for sched in schedules_payload:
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


class RawArticleReprocessView(APIView):
    """Re-queue a RawArticle for processing, bypassing the proactive noise gate."""

    permission_classes = [permissions.IsAdminUser]

    def post(self, request, pk):
        raw_article = get_object_or_404(RawArticle, pk=pk)
        from chitrapat.tasks import process_item_task

        mode = _enqueue_task(
            process_item_task, raw_article.id, request=request, bypass_noise_gate=True
        )
        return Response(
            {'queued': True, 'raw_article_id': raw_article.id, 'bypass_noise_gate': True, 'priority': mode}
        )


class DailyBriefRefreshView(APIView):
    """Queue an on-demand regeneration of the rolling Daily Brief."""

    permission_classes = [permissions.IsAdminUser]

    def post(self, request):
        from chitrapat.tasks import generate_daily_brief_task

        mode = _enqueue_task(generate_daily_brief_task, request=request)
        return Response({'queued': True, 'priority': mode})


class PipelineEventRetryView(APIView):
    """Re-queue failed/selected PipelineEvent RawArticles (single, batch, or 48h unsynthesized)."""

    permission_classes = [permissions.IsAdminUser]

    def post(self, request):
        from chitrapat.tasks import process_item_task

        mode = str(request.data.get('mode') or '').strip().lower()
        event_ids = request.data.get('event_ids') or []
        raw_ids: list[int] = []
        seen: set[int] = set()

        if mode == 'unsynthesized_48h':
            since = timezone.now() - timedelta(hours=48)
            all_sources = {
                s
                for srcs in SynthesizedArticle.objects.values_list('sources', flat=True)
                for s in (srcs or [])
            }
            dropped_ids: set[int] = set()
            for det in PipelineEvent.objects.filter(
                created_at__gte=since, outcome='dropped'
            ).values_list('detail', flat=True):
                m = re.search(r'RawArticle #(\d+)', det or '')
                if m:
                    dropped_ids.add(int(m.group(1)))
            for r in RawArticle.objects.filter(fetched_at__gte=since).order_by('id'):
                if r.url not in all_sources and r.id not in dropped_ids and r.id not in seen:
                    seen.add(r.id)
                    raw_ids.append(r.id)
        else:
            if not isinstance(event_ids, list) or not event_ids:
                return Response(
                    {'detail': 'Provide event_ids or mode="unsynthesized_48h".'},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            for ev in PipelineEvent.objects.filter(pk__in=event_ids):
                m = re.search(r'RawArticle #(\d+)', ev.detail or '')
                if m:
                    rid = int(m.group(1))
                    if rid not in seen:
                        seen.add(rid)
                        raw_ids.append(rid)

        default_mode = 'normal' if mode == 'unsynthesized_48h' else 'immediate'
        chosen_mode = default_mode
        for rid in raw_ids:
            chosen_mode = _enqueue_task(
                process_item_task, rid, request=request, default_mode=default_mode
            )
        return Response({'queued': len(raw_ids), 'raw_article_ids': raw_ids, 'priority': chosen_mode})
