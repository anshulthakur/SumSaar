from rest_framework import serializers

from chitrapat.models import PipelineEvent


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
