from django.contrib.auth.models import User
from django.db import models
from pgvector.django import VectorField

from .synthesis import SynthesizedArticle


class UserProfile(models.Model):
    """Stores explicit topic preferences and implicit interest vector."""

    user = models.OneToOneField(User, on_delete=models.CASCADE)
    followed_topics = models.JSONField(default=list)
    excluded_topics = models.JSONField(default=list)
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
