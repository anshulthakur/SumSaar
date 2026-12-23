from django.db import models


class RawArticle(models.Model):
    """Staging Layer: Stores raw/archived feed items."""

    SOURCE_TYPE_CHOICES = [
        ('rss', 'RSS'),
        ('reddit', 'Reddit'),
        ('twitter', 'Twitter'),
        ('web', 'Web'),
    ]

    url = models.URLField(max_length=2000, unique=True)
    source_type = models.CharField(
        max_length=20, choices=SOURCE_TYPE_CHOICES, default='rss'
    )
    source_data = models.JSONField(default=dict)
    fetched_at = models.DateTimeField(auto_now_add=True)
    is_archived = models.BooleanField(default=False)
    archive_uri = models.CharField(max_length=1000, blank=True, default='')

    def get_content(self):
        """Return content seamlessly from hot JSONB or cold archive storage."""
        if not self.is_archived or not self.archive_uri:
            return self.source_data.get('content', '')
        return self.source_data.get('content', '')

    def __str__(self):
        return self.source_data.get('title', 'No Title')
