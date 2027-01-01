from collections import Counter
import re

from django.contrib.postgres.search import SearchQuery
from django.db.models import Exists, F, Func, IntegerField, OuterRef, Q
from pgvector.django import CosineDistance
from rest_framework import generics, permissions
from rest_framework.response import Response
from rest_framework.views import APIView

from chitrapat.geo import BY_ALPHA2, normalize_country_code, resolve_country_terms
from chitrapat.models import ClusterEntity, DailyBrief, RawArticle, SynthesizedArticle, UserProfile
from chitrapat.serializers import (
    RawArticleDetailSerializer,
    RawArticleListSerializer,
    SynthesizedArticleDetailSerializer,
    SynthesizedArticleListSerializer,
)
from chitrapat.serializers.articles import build_article_list_context
from .pagination import StandardResultsPagination, apply_date_and_sort

_THEMATIC_TOPIC_EXPANSIONS = {
    'ai & tech': [
        'AI & Tech', 'AI', 'Artificial Intelligence', 'Tech', 'Technology',
        'Software', 'Semiconductor', 'Semiconductors', 'Cybersecurity',
        'OpenAI', 'Google', 'Apple', 'Microsoft', 'Nvidia', 'Robotics',
    ],
    'economy': [
        'Economy', 'Economic', 'Finance', 'Financial', 'Markets', 'Inflation',
        'GDP', 'Trade', 'Central Bank', 'Banking', 'Tariff', 'Tariffs', 'Stock',
    ],
    'stock market': [
        'Stock Market', 'Stocks', 'Equities', 'Sensex', 'Nifty', 'NSE', 'BSE',
        'IPO', 'Wall Street', 'Nasdaq', 'S&P', 'Market', 'Shares',
    ],
    'infrastructure': [
        'Infrastructure', 'Energy', 'Power', 'Grid', 'Railway', 'Railways',
        'Metro', 'Highway', 'Port', 'Airport', 'Telecom', 'Solar', 'Construction',
    ],
    'science': [
        'Science', 'Space', 'NASA', 'ISRO', 'Climate', 'Research',
        'Medicine', 'Biotech', 'Physics', 'Health', 'Astronomy',
    ],
    'policy': [
        'Policy', 'Government', 'Parliament', 'Supreme Court', 'Regulation',
        'Law', 'Election', 'Ministry', 'Senate', 'Legislation', 'Governance',
    ],
    'world': [
        'World', 'Geopolitics', 'Diplomacy', 'UN', 'Conflict',
        'Treaty', 'Foreign', 'International', 'Global',
    ],
}


def _topic_filter_q(topic: str, include_headline: bool = False) -> Q:
    """Build a Q filter for an exact or thematic umbrella topic."""
    terms = _THEMATIC_TOPIC_EXPANSIONS.get(topic.strip().lower())
    if not terms:
        terms = [topic.strip()]
    q_obj = Q()
    for term in terms:
        entity_subq = ClusterEntity.objects.filter(
            cluster_id=OuterRef('cluster_id'),
            entity__iexact=term,
        )
        q_obj |= Q(topics__contains=[term]) | Exists(entity_subq)
        if include_headline:
            q_obj |= Q(headline__iregex=rf'\y{re.escape(term)}\y')
    return q_obj


class SynthesizedArticleListView(generics.ListAPIView):
    """List synthesized articles with pagination, date range, and sort ordering."""

    serializer_class = SynthesizedArticleListSerializer
    pagination_class = StandardResultsPagination

    def list(self, request, *args, **kwargs):
        qs = self.filter_queryset(self.get_queryset())
        page = self.paginate_queryset(qs)
        items = page if page is not None else list(qs)
        ctx = {**self.get_serializer_context(), **build_article_list_context(items, request)}
        serializer = self.get_serializer(items, many=True, context=ctx)
        if page is not None:
            return self.get_paginated_response(serializer.data)
        return Response(serializer.data)

    def get_queryset(self):
        qs = (
            SynthesizedArticle.objects.select_related('cluster')
            .prefetch_related('cluster__entities')
            .exclude(cluster__status__in=['merged', 'rejected'])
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
            qs = qs.filter(_topic_filter_q(topic, include_headline=True)).distinct()
        topics_csv = (self.request.query_params.get('topics') or '').strip()
        followed_only = (self.request.query_params.get('followed_only') or '').strip()
        if topics_csv or followed_only:
            q_acc = Q()
            has_clause = False
            for t in [x.strip() for x in topics_csv.split(',') if x.strip()]:
                q_acc |= _topic_filter_q(t, include_headline=True)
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
            if getattr(self.request.user, 'is_authenticated', False):
                qs = qs.exclude(
                    userinteraction__user=self.request.user,
                    userinteraction__interaction_type='downvote',
                )
                prof = UserProfile.objects.filter(user=self.request.user).first()
                if prof and prof.interest_vector is not None:
                    # BGE embeddings share a positive mean cone (random pairs have cos_sim ~0.55),
                    # so a negated vector sits at distance ~1.60 from most articles; only suppress
                    # near-antipodal matches (> 1.80) so downvotes never wipe out For You.
                    qs = qs.annotate(
                        interest_dist=CosineDistance('vector__embedding', prof.interest_vector)
                    ).filter(Q(interest_dist__isnull=True) | Q(interest_dist__lte=1.80))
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
        countries_csv = (self.request.query_params.get('countries') or '').strip()
        if countries_csv:
            countries_mode = (self.request.query_params.get('countries_mode') or 'any').strip().lower()
            country_clauses = []
            for raw_code in [x.strip() for x in countries_csv.split(',') if x.strip()]:
                alpha2, terms = resolve_country_terms(raw_code)
                cq = Q()
                if alpha2:
                    cq |= Q(countries__contains=[alpha2])
                if terms:
                    ent_q = Q()
                    for term in terms:
                        ent_q |= Q(entity__iexact=term)
                    cq |= Q(countries=[]) & Exists(
                        ClusterEntity.objects.filter(
                            cluster_id=OuterRef('cluster_id'),
                            entity_type__in=['GPE', 'LOC'],
                        ).filter(ent_q)
                    )
                if cq:
                    country_clauses.append(cq)
            if country_clauses:
                if countries_mode == 'all':
                    for cq in country_clauses:
                        qs = qs.filter(cq)
                else:
                    any_q = Q()
                    for cq in country_clauses:
                        any_q |= cq
                    qs = qs.filter(any_q)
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

    queryset = SynthesizedArticle.objects.select_related('cluster', 'vector').prefetch_related(
        'cluster__entities'
    )
    serializer_class = SynthesizedArticleDetailSerializer

    def retrieve(self, request, *args, **kwargs):
        instance = self.get_object()
        ctx = build_article_list_context([instance], request)
        serializer = self.get_serializer(instance, context=ctx)
        return Response(serializer.data)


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
            SynthesizedArticle.objects.exclude(cluster__status__in=['merged', 'rejected'])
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


class CountryMapStatsView(APIView):
    """Aggregate active story counts per ISO-3166 country (LLM primary_countries with GPE/LOC fallback)."""

    def get(self, request):
        cluster_ids_by_country: dict[str, set[int]] = {}
        fallback_cluster_ids: set[int] = set()

        for cluster_id, countries in (
            SynthesizedArticle.objects.exclude(cluster__status__in=['merged', 'rejected'])
            .values_list('cluster_id', 'countries')
        ):
            if countries:
                for raw_c in countries:
                    alpha2 = normalize_country_code(str(raw_c or ''))
                    if alpha2:
                        cluster_ids_by_country.setdefault(alpha2, set()).add(cluster_id)
            else:
                fallback_cluster_ids.add(cluster_id)

        if fallback_cluster_ids:
            rows = ClusterEntity.objects.filter(
                cluster_id__in=fallback_cluster_ids,
                entity_type__in=['GPE', 'LOC'],
            ).values_list('cluster_id', 'entity')
            for cluster_id, entity in rows:
                alpha2 = normalize_country_code(entity)
                if alpha2:
                    cluster_ids_by_country.setdefault(alpha2, set()).add(cluster_id)

        results = []
        for alpha2, cids in cluster_ids_by_country.items():
            num_id, _a2, name, _aliases = BY_ALPHA2[alpha2]
            results.append(
                {
                    'code': alpha2,
                    'numeric_id': num_id,
                    'name': name,
                    'count': len(cids),
                }
            )
        results.sort(key=lambda r: (-r['count'], r['name']))
        return Response({'results': results})


class DailyBriefView(APIView):
    """Return the bird's-eye Daily Brief blended with user geo & preferences."""

    def get(self, request):
        from sumsaar.brief import build_daily_brief_snapshot, personalize_brief_payload

        date_str = (request.query_params.get('date') or '').strip()
        brief = None
        if date_str:
            brief = DailyBrief.objects.filter(brief_date=date_str).order_by('-generated_at').first()
        else:
            brief = DailyBrief.objects.order_by('-brief_date', '-generated_at').first()

        if brief is not None:
            brief_data = {
                'brief_date': brief.brief_date.isoformat(),
                'edition': brief.edition,
                'headline': brief.headline,
                'overview_bullets': brief.overview_bullets or [],
                'sections': brief.sections or [],
                'top_countries': brief.top_countries or [],
                'top_entities': brief.top_entities or [],
                'generated_at': brief.generated_at.isoformat(),
                'generation_ms': brief.generation_ms,
            }
        else:
            brief_data = build_daily_brief_snapshot()

        country_hint = (
            request.query_params.get('country')
            or request.COOKIES.get('sumsaar_home_country')
            or ''
        )
        payload = personalize_brief_payload(
            brief_data, user=request.user, country_hint=country_hint
        )
        return Response(payload)
