from django.contrib.postgres.indexes import GinIndex
from django.contrib.postgres.search import SearchVectorField
from django.db import models
from pgvector.django import HnswIndex, VectorField


class StoryCluster(models.Model):
    """Groups semantically related RawArticles into a living story."""

    STATUS_CHOICES = [
        ('developing', 'Developing'),
        ('settled', 'Settled'),
        ('archived', 'Archived'),
        ('merged', 'Merged'),
        ('rejected', 'Rejected / Noise'),
    ]
    HORIZON_CHOICES = [
        ('breaking', 'Breaking (48-72h)'),
        ('long_running', 'Long-Running (Multi-Month)'),
    ]

    title = models.CharField(max_length=500)
    status = models.CharField(
        max_length=20, choices=STATUS_CHOICES, default='developing'
    )
    horizon = models.CharField(
        max_length=20, choices=HORIZON_CHOICES, default='breaking'
    )
    last_updated = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            models.Index(fields=['status', 'last_updated']),
        ]

    def __str__(self):
        return self.title


class ClusterEntity(models.Model):
    """Normalized NER entities per cluster for multi-month linking & graph queries."""

    cluster = models.ForeignKey(
        StoryCluster, on_delete=models.CASCADE, related_name='entities'
    )
    entity = models.CharField(max_length=255, db_index=True)
    entity_type = models.CharField(max_length=50, db_index=True)

    class Meta:
        indexes = [
            models.Index(fields=['entity', 'entity_type']),
        ]
        unique_together = [('cluster', 'entity', 'entity_type')]

    def __str__(self):
        return f"{self.entity_type}: {self.entity}"


class SynthesizedArticle(models.Model):
    """LLM-synthesized narrative with timeline facts and source citations."""

    cluster = models.ForeignKey(
        StoryCluster, on_delete=models.CASCADE, related_name='articles'
    )
    headline = models.CharField(max_length=500)
    content = models.TextField()
    topics = models.JSONField(default=list, blank=True)
    countries = models.JSONField(default=list, blank=True)
    lead_image = models.JSONField(default=dict, blank=True)
    facts_timeline = models.JSONField(default=list)
    sources = models.JSONField(default=list)
    search_vector = SearchVectorField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            GinIndex(fields=['search_vector'], name='synth_search_vector_gin'),
            models.Index(fields=['created_at']),
            models.Index(fields=['updated_at']),
        ]

    def __str__(self):
        return self.headline


class ArticleVector(models.Model):
    """Stores embeddings for persistent SynthesizedArticles."""

    article = models.OneToOneField(
        SynthesizedArticle, on_delete=models.CASCADE, related_name='vector'
    )
    embedding_model = models.CharField(
        max_length=200, default='BAAI/bge-small-en-v1.5'
    )
    embedding = VectorField(dimensions=384)

    class Meta:
        indexes = [
            HnswIndex(
                name='article_vector_hnsw_idx',
                fields=['embedding'],
                m=16,
                ef_construction=64,
                opclasses=['vector_cosine_ops'],
            ),
        ]

    def __str__(self):
        return f"Vector for {self.article.headline}"
