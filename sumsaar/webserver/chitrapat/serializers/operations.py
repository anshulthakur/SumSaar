from datetime import timedelta

from django.db.models import Avg, Count
from django.utils import timezone
from rest_framework import serializers

from chitrapat.models import DataSource, PipelineEvent, RawArticle, RuntimeConfig


class PipelineEventSerializer(serializers.ModelSerializer):
    """Serializer for per-source, per-stage pipeline telemetry events."""

    class Meta:
        model = PipelineEvent
        fields = [
            'id',
            'feed_id',
            'source_type',
            'stage',
            'outcome',
            'error_code',
            'duration_ms',
            'detail',
            'created_at',
        ]


class DataSourceSerializer(serializers.ModelSerializer):
    """Serializer for DB-backed DataSource registry with 24h telemetry."""

    health = serializers.SerializerMethodField()
    avg_latency_ms = serializers.SerializerMethodField()
    stage_counts = serializers.SerializerMethodField()
    error_breakdown = serializers.SerializerMethodField()

    class Meta:
        model = DataSource
        fields = [
            'id',
            'name',
            'url',
            'source_type',
            'is_active',
            'is_blacklisted',
            'rate_limit_rpm',
            'last_watermark',
            'config',
            'health',
            'avg_latency_ms',
            'stage_counts',
            'error_breakdown',
            'created_at',
            'updated_at',
        ]

    def _events_24h(self, obj):
        since = timezone.now() - timedelta(hours=24)
        return PipelineEvent.objects.filter(feed_id=obj.id, created_at__gte=since)

    def get_avg_latency_ms(self, obj):
        agg = self._events_24h(obj).filter(duration_ms__isnull=False).aggregate(
            avg=Avg('duration_ms')
        )
        return int(agg['avg']) if agg['avg'] is not None else 0

    def get_stage_counts(self, obj):
        since = timezone.now() - timedelta(hours=24)
        events = self._events_24h(obj)
        staged = RawArticle.objects.filter(
            fetched_at__gte=since,
            source_data__feed_id=obj.id,
        ).count()
        return {
            'fetch_ok': events.filter(stage='fetch', outcome='ok').count(),
            'fetch_err': events.filter(stage='fetch', outcome='error').count(),
            'staged_ok': staged,
            'extract_drop': events.filter(stage='extract', outcome='dropped').count(),
            'dup_drop': 0,
            'playwright_fallback': 0,
            'clustered': events.filter(stage='llm', outcome='ok').count(),
            'llm_err': events.filter(stage='llm', outcome='error').count(),
        }

    def get_error_breakdown(self, obj):
        rows = (
            self._events_24h(obj)
            .filter(outcome__in=['error', 'dropped'])
            .exclude(error_code='')
            .values('error_code')
            .annotate(total=Count('id'))
            .order_by('-total')[:4]
        )
        return [f"{r['total']}x {r['error_code']}" for r in rows]

    def get_health(self, obj):
        if obj.is_blacklisted:
            return 'failing'
        events = self._events_24h(obj)
        err_count = events.filter(outcome='error').count()
        if err_count >= 5:
            return 'failing'
        if err_count > 0:
            return 'degraded'
        return 'healthy'


class RuntimeConfigSerializer(serializers.ModelSerializer):
    """Serializer for PostgreSQL-persisted runtime configuration knobs."""

    class Meta:
        model = RuntimeConfig
        fields = ['key', 'value', 'updated_at']
