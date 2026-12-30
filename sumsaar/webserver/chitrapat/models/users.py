from django.contrib.auth.models import User
from django.db import models
from pgvector.django import VectorField

from .synthesis import SynthesizedArticle


class UserProfile(models.Model):
    """Stores explicit topic preferences and implicit interest vector."""

    user = models.OneToOneField(User, on_delete=models.CASCADE)
    followed_topics = models.JSONField(default=list)
    excluded_topics = models.JSONField(default=list)
    home_country = models.CharField(max_length=2, blank=True, default='')
    ui_preferences = models.JSONField(default=dict, blank=True)
    interest_vector = VectorField(dimensions=384, null=True, blank=True)


class UserInteraction(models.Model):
    """Tracks user engagement signals for personalization."""

    user = models.ForeignKey(User, on_delete=models.CASCADE)
    article = models.ForeignKey(SynthesizedArticle, on_delete=models.CASCADE)
    interaction_type = models.CharField(max_length=50)
    timestamp = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [
            models.Index(fields=['article', 'interaction_type']),
            models.Index(fields=['user', 'article', 'interaction_type']),
        ]


class InaccuracyFlag(models.Model):
    """User or admin flag on a specific summary section or timeline item."""

    TARGET_CHOICES = [
        ('summary', 'Summary Section'),
        ('timeline', 'Timeline Item'),
    ]
    STATUS_CHOICES = [
        ('open', 'Open'),
        ('resolved', 'Resolved'),
        ('dismissed', 'Dismissed'),
    ]

    article = models.ForeignKey(
        SynthesizedArticle, on_delete=models.CASCADE, related_name='flags'
    )
    user = models.ForeignKey(User, null=True, blank=True, on_delete=models.SET_NULL)
    target_type = models.CharField(max_length=20, choices=TARGET_CHOICES)
    target_index = models.IntegerField(default=0)
    target_excerpt = models.TextField(blank=True, default='')
    reason = models.CharField(max_length=300, blank=True, default='')
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='open', db_index=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['status', 'created_at']),
        ]
