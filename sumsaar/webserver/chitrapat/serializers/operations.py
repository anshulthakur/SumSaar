from rest_framework import serializers

from chitrapat.models import DataSource, PipelineEvent, RuntimeConfig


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
    """Serializer for DB-backed DataSource registry."""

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
            'created_at',
            'updated_at',
        ]


class RuntimeConfigSerializer(serializers.ModelSerializer):
    """Serializer for PostgreSQL-persisted runtime configuration knobs."""

    class Meta:
        model = RuntimeConfig
        fields = ['key', 'value', 'updated_at']
