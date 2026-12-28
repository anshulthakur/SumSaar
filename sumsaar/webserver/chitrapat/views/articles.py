from collections import Counter

from django.contrib.postgres.search import SearchQuery
from django.db.models import F, Func, IntegerField, Q
from rest_framework import generics, permissions
from rest_framework.response import Response
from rest_framework.views import APIView

from chitrapat.models import RawArticle, SynthesizedArticle, UserProfile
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

    def list(self, request, *args, **kwargs):
        qs = self.filter_queryset(self.get_queryset())
        page = self.paginate_queryset(qs)
        items = page if page is not None else list(qs)
        ctx = self.get_serializer_context()
        ctx['interaction_map'] = build_user_interaction_map(
            [a.id for a in items], request.user
        )
        all_urls = {u for a in items for u in (a.sources or [])}
        ctx['raw_articles_by_url'] = (
            {r.url: r for r in RawArticle.objects.filter(url__in=all_urls)}
            if all_urls
            else {}
        )
        serializer = self.get_serializer(items, many=True, context=ctx)
        if page is not None:
            return self.get_paginated_response(serializer.data)
        return Response(serializer.data)

    def get_queryset(self):
        qs = (
            SynthesizedArticle.objects.select_related('cluster')
            .prefetch_related('cluster__entities')
            .exclude(cluster__status='merged')
            .annotate(
                sources_count=Func(
                    F('sources'),
                    function='jsonb_array_length',
                    output_field=IntegerField(),
                )
            )
        )
        q = (self.request.query_params.get('q') or '').strip()
        if q:
            q_num = q.lstrip('#').strip()
            q_filter = (
                Q(search_vector=SearchQuery(q, search_type='websearch'))
                | Q(search_vector__isnull=True, headline__icontains=q)
            )
            if q_num.isdigit():
                q_filter |= Q(cluster_id=int(q_num))
            qs = qs.filter(q_filter)
        status_param = (self.request.query_params.get('status') or '').strip().lower()
        if status_param and status_param != 'all':
            qs = qs.filter(cluster__status=status_param)
        topic = (self.request.query_params.get('topic') or '').strip()
        if topic:
            qs = qs.filter(
                Q(topics__contains=[topic])
                | Q(cluster__entities__entity__iexact=topic)
            ).distinct()
        topics_csv = (self.request.query_params.get('topics') or '').strip()
        followed_only = (self.request.query_params.get('followed_only') or '').strip()
        if topics_csv or followed_only:
            q_acc = Q()
            has_clause = False
            for t in [x.strip() for x in topics_csv.split(',') if x.strip()]:
                q_acc |= (
                    Q(topics__contains=[t])
                    | Q(cluster__entities__entity__iexact=t)
                    | Q(headline__icontains=t)
                )
                has_clause = True
            if followed_only and getattr(self.request.user, 'is_authenticated', False):
                q_acc |= Q(
                    userinteraction__user=self.request.user,
                    userinteraction__interaction_type='follow',
                )
                has_clause = True
            if not has_clause:
                return qs.none()
            qs = qs.filter(q_acc).distinct()
        elif getattr(self.request.user, 'is_authenticated', False) and not topic:
            prof = UserProfile.objects.filter(user=self.request.user).first()
            if prof and prof.excluded_topics:
                for ex in prof.excluded_topics:
                    qs = qs.exclude(topics__contains=[ex])
        wire_mode = (self.request.query_params.get('wire_mode') or '').strip().lower()
        if wire_mode == 'multi':
            qs = qs.filter(sources_count__gte=2)
        elif wire_mode == 'wires':
            qs = qs.filter(sources_count=1)
        bookmarked_only = (self.request.query_params.get('bookmarked_only') or '').strip()
        if bookmarked_only:
            if not getattr(self.request.user, 'is_authenticated', False):
                return qs.none()
            qs = qs.filter(
                userinteraction__user=self.request.user,
                userinteraction__interaction_type='bookmark',
            ).distinct()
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

    permission_classes = [permissions.IsAdminUser]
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


class TopicListView(APIView):
    """Return top distinct topics across all non-merged synthesized articles."""

    def get(self, request):
        counts = Counter()
        for topics in (
            SynthesizedArticle.objects.exclude(cluster__status='merged')
            .order_by('-updated_at')
            .values_list('topics', flat=True)[:500]
        ):
            for t in topics or []:
                cleaned = str(t).strip()
                if cleaned:
                    counts[cleaned] += 1
        ordered = [topic for topic, _ in counts.most_common(100)]
        return Response({'results': ordered})


class RawArticleDetailView(generics.RetrieveAPIView):
    """Retrieve cached RawArticle content transparently (hot or cold archive)."""

    queryset = RawArticle.objects.all()
    serializer_class = RawArticleDetailSerializer
