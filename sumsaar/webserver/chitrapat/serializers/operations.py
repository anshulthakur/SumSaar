from collections import defaultdict
from datetime import timedelta

from django.db.models import Avg, Count
from django.utils import timezone
from rest_framework import serializers

from chitrapat.models import DataSource, PipelineEvent, RawArticle, RuntimeConfig


def build_source_telemetry_map(source_ids):
    """Pre-aggregate 24h PipelineEvent and RawArticle telemetry in bulk (3 queries total)."""
    ids = list(source_ids)
    if not ids:
        return {}

    since = timezone.now() - timedelta(hours=24)
    telemetry = {
        sid: {
            'avg_latency_ms': 0,
            'stage_counts': {
                'fetch_ok': 0,
                'fetch_err': 0,
                'staged_ok': 0,
                'extract_drop': 0,
                'dup_drop': 0,
                'playwright_fallback': 0,
                'clustered': 0,
                'llm_err': 0,
            },
            'error_counts': defaultdict(int),
        }
        for sid in ids
    }

    events_24h = PipelineEvent.objects.filter(feed_id__in=ids, created_at__gte=since)

    for row in events_24h.filter(duration_ms__isnull=False).values('feed_id').annotate(
        avg_ms=Avg('duration_ms')
    ):
        sid = row['feed_id']
        if sid in telemetry and row['avg_ms'] is not None:
            telemetry[sid]['avg_latency_ms'] = int(row['avg_ms'])

    for row in events_24h.values('feed_id', 'stage', 'outcome', 'error_code').annotate(
        total=Count('id')
    ):
        sid = row['feed_id']
        if sid not in telemetry:
            continue
        sc = telemetry[sid]['stage_counts']
        stage, outcome, err_code, total = (
            row['stage'],
            row['outcome'],
            row['error_code'],
            row['total'],
        )
        if stage == 'fetch' and outcome == 'ok':
            sc['fetch_ok'] += total
        elif stage == 'fetch' and outcome == 'error':
            sc['fetch_err'] += total
        elif stage == 'extract' and outcome == 'ok' and err_code == 'playwright_fallback':
            sc['playwright_fallback'] += total
        elif stage == 'extract' and outcome == 'dropped':
            sc['extract_drop'] += total
        elif stage == 'dedup' and outcome == 'dropped':
            sc['dup_drop'] += total
        elif stage == 'llm' and outcome == 'ok':
            sc['clustered'] += total
        elif stage == 'llm' and outcome == 'error':
            sc['llm_err'] += total

    for row in (
        events_24h.filter(outcome__in=['error', 'dropped'])
        .exclude(error_code='')
        .values('feed_id', 'error_code')
        .annotate(total=Count('id'))
    ):
        sid = row['feed_id']
        if sid in telemetry:
            telemetry[sid]['error_counts'][row['error_code']] += row['total']

    for row in (
        RawArticle.objects.filter(fetched_at__gte=since, source_data__feed_id__in=ids)
        .values('source_data__feed_id')
        .annotate(total=Count('id'))
    ):
        sid = row['source_data__feed_id']
        if sid in telemetry:
            telemetry[sid]['stage_counts']['staged_ok'] = row['total']

    return telemetry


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

    def validate_config(self, value):
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise serializers.ValidationError('config must be a JSON object.')
        cleaned = dict(value)
        content_mode = cleaned.get('content_mode')
        if not content_mode and cleaned.get('feed_type') in ('title', 'story'):
            content_mode = 'blurb' if cleaned['feed_type'] == 'title' else 'full'
        if content_mode is not None:
            if content_mode not in ('auto', 'blurb', 'full'):
                raise serializers.ValidationError(
                    'config.content_mode must be one of: auto, blurb, full.'
                )
            cleaned['content_mode'] = content_mode
        render_mode = cleaned.get('render_mode')
        if render_mode is not None:
            if render_mode not in ('auto', 'ssr', 'js'):
                raise serializers.ValidationError(
                    'config.render_mode must be one of: auto, ssr, js.'
                )
            cleaned['render_mode'] = render_mode
        return cleaned

    def _get_entry(self, obj):
        tmap = self.context.get('telemetry_map')
        if tmap is not None and obj.id in tmap:
            return tmap[obj.id]
        return build_source_telemetry_map([obj.id]).get(obj.id, {})

    def get_avg_latency_ms(self, obj):
        return self._get_entry(obj).get('avg_latency_ms', 0)

    def get_stage_counts(self, obj):
        return self._get_entry(obj).get('stage_counts', {})

    def get_error_breakdown(self, obj):
        counts = self._get_entry(obj).get('error_counts', {})
        top = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:4]
        return [f'{total}x {code}' for code, total in top]

    def get_health(self, obj):
        if obj.is_blacklisted:
            return 'failing'
        sc = self.get_stage_counts(obj)
        err_count = sc.get('fetch_err', 0) + sc.get('llm_err', 0)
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
