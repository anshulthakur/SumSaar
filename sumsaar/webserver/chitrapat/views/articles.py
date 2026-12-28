from django.db.models import F, Func, IntegerField, Q
from rest_framework import generics

from chitrapat.models import RawArticle, SynthesizedArticle
from chitrapat.serializers import (
    RawArticleDetailSerializer,
    RawArticleListSerializer,
    SynthesizedArticleDetailSerializer,
    SynthesizedArticleListSerializer,
)
from chitrapat.serializers.articles import build_user_interaction_map
from .pagination import StandardResultsPagination, apply_date_and_sort


class SynthesizedArticleListView(generics.ListAPIView):
    """List synthesized articles with pagination, date range, and sort ordering."""

    serializer_class = SynthesizedArticleListSerializer
    pagination_class = StandardResultsPagination

    def get_serializer_context(self):
        ctx = super().get_serializer_context()
        ids = list(self.get_queryset().values_list('id', flat=True)[:200])
        ctx['interaction_map'] = build_user_interaction_map(ids, self.request.user)
        return ctx

    def get_queryset(self):
        qs = SynthesizedArticle.objects.select_related('cluster').annotate(
            sources_count=Func(
                F('sources'),
                function='jsonb_array_length',
                output_field=IntegerField(),
            )
        )
        q = (self.request.query_params.get('q') or '').strip()
        if q:
            qs = qs.filter(headline__icontains=q)
        topic = (self.request.query_params.get('topic') or '').strip()
        if topic:
            qs = qs.filter(
                Q(topics__icontains=topic) | Q(cluster__entities__entity__iexact=topic)
            ).distinct()
        topics_csv = (self.request.query_params.get('topics') or '').strip()
        followed_only = (self.request.query_params.get('followed_only') or '').strip()
        if topics_csv or followed_only:
            q_acc = Q()
            for t in [x.strip() for x in topics_csv.split(',') if x.strip()]:
                q_acc |= (
                    Q(topics__icontains=t)
                    | Q(cluster__entities__entity__iexact=t)
                    | Q(headline__icontains=t)
                )
            if followed_only and getattr(self.request.user, 'is_authenticated', False):
                q_acc |= Q(
                    userinteraction__user=self.request.user,
                    userinteraction__interaction_type='follow',
                )
            if q_acc:
                qs = qs.filter(q_acc).distinct()
        wire_mode = (self.request.query_params.get('wire_mode') or '').strip().lower()
        if wire_mode == 'multi':
            qs = qs.filter(sources_count__gte=2)
        elif wire_mode == 'wires':
            qs = qs.filter(sources_count=1)
        return apply_date_and_sort(
            qs,
            self.request,
            date_field='updated_at',
            allowed_sorts={
                'last_modified': '-updated_at',
                'newest': '-created_at',
                'oldest': 'created_at',
                'sources': '-sources_count',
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
