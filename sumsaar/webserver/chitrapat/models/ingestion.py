from django.db import models

from sumsaar.ingestion.storage import get_storage_backend


class DataSource(models.Model):
    """DB-backed source registry replacing feeds.csv and feeds_blacklist.csv."""

    SOURCE_TYPE_CHOICES = [
        ('rss', 'RSS'),
        ('reddit', 'Reddit'),
        ('twitter', 'Twitter'),
        ('web', 'Web'),
    ]

    name = models.CharField(max_length=255)
    url = models.URLField(max_length=2000, unique=True)
    source_type = models.CharField(
        max_length=20, choices=SOURCE_TYPE_CHOICES, default='rss'
    )
    is_active = models.BooleanField(default=True, db_index=True)
    is_blacklisted = models.BooleanField(default=False, db_index=True)
    rate_limit_rpm = models.PositiveIntegerField(default=30)
    last_watermark = models.DateTimeField(null=True, blank=True)
    config = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f'{self.name} ({self.source_type})'


class RawArticle(models.Model):
    """Staging Layer: Stores raw/archived feed items."""

    SOURCE_TYPE_CHOICES = DataSource.SOURCE_TYPE_CHOICES

    url = models.URLField(max_length=2000, unique=True)
    source_type = models.CharField(
        max_length=20, choices=SOURCE_TYPE_CHOICES, default='rss'
    )
    source_data = models.JSONField(default=dict)
    fetched_at = models.DateTimeField(auto_now_add=True, db_index=True)
    is_archived = models.BooleanField(default=False, db_index=True)
    archive_uri = models.CharField(max_length=1000, blank=True, default='')

    def get_content(self) -> str:
        """Return content seamlessly from hot JSONB or cold archive storage."""
        if not self.is_archived or not self.archive_uri:
            return self.source_data.get('content', '')
        archived = get_storage_backend().load_json(self.archive_uri)
        return archived.get('content', self.source_data.get('content', ''))

    def __str__(self):
        return self.source_data.get('title', 'No Title')
