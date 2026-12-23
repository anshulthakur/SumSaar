from django.db import models


class PipelineEvent(models.Model):
    """Audit & telemetry log for per-source, per-stage pipeline outcomes."""

    STAGE_CHOICES = [
        ('fetch', 'Fetch'),
        ('extract', 'Extract'),
        ('cluster', 'Cluster'),
        ('llm', 'LLM'),
        ('archive', 'Archive'),
        ('config', 'Config'),
    ]
    OUTCOME_CHOICES = [
        ('ok', 'OK'),
        ('error', 'Error'),
        ('dropped', 'Dropped'),
    ]

    feed_id = models.IntegerField(null=True, blank=True, db_index=True)
    source_type = models.CharField(max_length=20, blank=True, default='')
    stage = models.CharField(max_length=20, choices=STAGE_CHOICES, db_index=True)
    outcome = models.CharField(max_length=20, choices=OUTCOME_CHOICES, db_index=True)
    error_code = models.CharField(max_length=64, blank=True, default='')
    duration_ms = models.IntegerField(null=True, blank=True)
    detail = models.TextField(blank=True, default='')
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)


class RuntimeConfig(models.Model):
    """PostgreSQL-persisted runtime knobs editable from the Operations Console."""

    key = models.CharField(max_length=100, unique=True)
    value = models.JSONField(default=dict)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return self.key
