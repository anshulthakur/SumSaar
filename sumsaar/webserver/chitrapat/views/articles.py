from rest_framework import generics

from chitrapat.models import RawArticle, SynthesizedArticle
from chitrapat.serializers import (
    RawArticleDetailSerializer,
    RawArticleListSerializer,
    SynthesizedArticleDetailSerializer,
    SynthesizedArticleListSerializer,
)


class SynthesizedArticleListView(generics.ListAPIView):
    """List synthesized articles for the reader feed."""

    queryset = SynthesizedArticle.objects.select_related('cluster').order_by('-updated_at')
    serializer_class = SynthesizedArticleListSerializer


class SynthesizedArticleDetailView(generics.RetrieveAPIView):
    """Retrieve a single synthesized article with timeline and sources."""

    queryset = SynthesizedArticle.objects.select_related('cluster')
    serializer_class = SynthesizedArticleDetailSerializer


class RawArticleListView(generics.ListAPIView):
    """List staged/archived RawArticle entries."""

    queryset = RawArticle.objects.order_by('-fetched_at')
    serializer_class = RawArticleListSerializer


class RawArticleDetailView(generics.RetrieveAPIView):
    """Retrieve cached RawArticle content transparently (hot or cold archive)."""

    queryset = RawArticle.objects.all()
    serializer_class = RawArticleDetailSerializer
