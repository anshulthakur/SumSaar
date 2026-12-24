from django.db.models import Q
from rest_framework import generics

from chitrapat.models import RawArticle, SynthesizedArticle
from chitrapat.serializers import (
    RawArticleDetailSerializer,
    RawArticleListSerializer,
    SynthesizedArticleDetailSerializer,
    SynthesizedArticleListSerializer,
)
from .pagination import StandardResultsPagination, apply_date_and_sort


class SynthesizedArticleListView(generics.ListAPIView):
    """List synthesized articles with pagination, date range, and sort ordering."""

    serializer_class = SynthesizedArticleListSerializer
    pagination_class = StandardResultsPagination

    def get_queryset(self):
        qs = SynthesizedArticle.objects.select_related('cluster')
        q = (self.request.query_params.get('q') or '').strip()
        if q:
            qs = qs.filter(headline__icontains=q)
        topic = (self.request.query_params.get('topic') or '').strip()
        if topic:
            qs = qs.filter(
                Q(topics__icontains=topic) | Q(cluster__entities__entity__iexact=topic)
            ).distinct()
        return apply_date_and_sort(
            qs,
            self.request,
            date_field='updated_at',
            allowed_sorts={
                'last_modified': '-updated_at',
                'newest': '-created_at',
                'oldest': 'created_at',
                'headline': 'headline',
            },
            default_sort='-updated_at',
        )


class SynthesizedArticleDetailView(generics.RetrieveAPIView):
    """Retrieve a single synthesized article with timeline and sources."""

    queryset = SynthesizedArticle.objects.select_related('cluster')
    serializer_class = SynthesizedArticleDetailSerializer


class RawArticleListView(generics.ListAPIView):
    """List staged/archived RawArticle entries with pagination, date range, and sort."""

    serializer_class = RawArticleListSerializer
    pagination_class = StandardResultsPagination

    def get_queryset(self):
        qs = RawArticle.objects.all()
        return apply_date_and_sort(
            qs,
            self.request,
            date_field='fetched_at',
            allowed_sorts={'newest': '-fetched_at', 'oldest': 'fetched_at'},
            default_sort='-fetched_at',
        )


class RawArticleDetailView(generics.RetrieveAPIView):
    """Retrieve cached RawArticle content transparently (hot or cold archive)."""

    queryset = RawArticle.objects.all()
    serializer_class = RawArticleDetailSerializer
