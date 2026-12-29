from django.db.models import Count
from pgvector.django import CosineDistance
from rest_framework import serializers

from chitrapat.models import ArticleVector, RawArticle, SynthesizedArticle, UserInteraction
from sumsaar.runtime_config import get_runtime_config
from sumsaar.settings import EMBEDDING_MODEL
from sumsaar.timeline import normalize_facts_timeline


def build_user_interaction_map(article_ids: list, user) -> dict:
    """Bulk-load likes/downvotes counts and per-user interaction flags for articles."""
    if not article_ids:
        return {}
    counts_by_type = {'like': {}, 'downvote': {}}
    for row in (
        UserInteraction.objects.filter(
            article_id__in=article_ids, interaction_type__in=['like', 'downvote']
        )
        .values('article_id', 'interaction_type')
        .annotate(total=Count('id'))
    ):
        counts_by_type[row['interaction_type']][row['article_id']] = row['total']

    user_flags = {}
    if user and getattr(user, 'is_authenticated', False):
        for aid, itype in UserInteraction.objects.filter(
            user=user,
            article_id__in=article_ids,
            interaction_type__in=['like', 'downvote', 'bookmark', 'follow'],
        ).values_list('article_id', 'interaction_type'):
            user_flags.setdefault(aid, set()).add(itype)

    return {
        aid: {
            'likes_count': counts_by_type['like'].get(aid, 0),
            'downvotes_count': counts_by_type['downvote'].get(aid, 0),
            'liked': 'like' in user_flags.get(aid, set()),
            'downvoted': 'downvote' in user_flags.get(aid, set()),
            'bookmarked': 'bookmark' in user_flags.get(aid, set()),
            'followed': 'follow' in user_flags.get(aid, set()),
        }
        for aid in article_ids
    }


def build_article_list_context(articles: list, request) -> dict:
    """Bulk-load user interactions and RawArticles for a list of SynthesizedArticles."""
    all_urls = {u for a in articles for u in (a.sources or [])}
    raw_by_url = (
        {r.url: r for r in RawArticle.objects.filter(url__in=all_urls)}
        if all_urls
        else {}
    )
    imap = build_user_interaction_map([a.id for a in articles], request.user)
    return {
        'request': request,
        'interaction_map': imap,
        'raw_articles_by_url': raw_by_url,
    }


class SynthesizedArticleListSerializer(serializers.ModelSerializer):
    """Serializer for synthesized story feed items."""

    status = serializers.CharField(source='cluster.status', read_only=True)
    horizon = serializers.CharField(source='cluster.horizon', read_only=True)
    topics = serializers.SerializerMethodField()
    lead_image = serializers.SerializerMethodField()
    source_details = serializers.SerializerMethodField()
    likes_count = serializers.SerializerMethodField()
    downvotes_count = serializers.SerializerMethodField()
    liked = serializers.SerializerMethodField()
    downvoted = serializers.SerializerMethodField()
    bookmarked = serializers.SerializerMethodField()
    followed = serializers.SerializerMethodField()

    class Meta:
        model = SynthesizedArticle
        fields = [
            'id',
            'cluster_id',
            'status',
            'horizon',
            'headline',
            'content',
            'topics',
            'lead_image',
            'sources',
            'source_details',
            'facts_timeline',
            'likes_count',
            'downvotes_count',
            'liked',
            'downvoted',
            'bookmarked',
            'followed',
            'updated_at',
        ]

    def _get_interaction(self, obj):
        imap = self.context.get('interaction_map')
        if imap is not None and obj.id in imap:
            return imap[obj.id]
        req = self.context.get('request')
        user = getattr(req, 'user', None) if req else None
        return build_user_interaction_map([obj.id], user).get(
            obj.id,
            {
                'likes_count': 0,
                'downvotes_count': 0,
                'liked': False,
                'downvoted': False,
                'bookmarked': False,
                'followed': False,
            },
        )

    def get_lead_image(self, obj):
        if not bool(get_runtime_config('ENABLE_SCRAPED_IMAGES', True)):
            return {}
        return obj.lead_image or {}

    def get_likes_count(self, obj):
        return self._get_interaction(obj)['likes_count']

    def get_downvotes_count(self, obj):
        return self._get_interaction(obj)['downvotes_count']

    def get_liked(self, obj):
        return self._get_interaction(obj)['liked']

    def get_downvoted(self, obj):
        return self._get_interaction(obj)['downvoted']

    def get_bookmarked(self, obj):
        return self._get_interaction(obj)['bookmarked']

    def get_followed(self, obj):
        return self._get_interaction(obj)['followed']

    def get_topics(self, obj):
        if obj.topics:
            return obj.topics
        rows = [
            (ce.entity, ce.entity_type)
            for ce in obj.cluster.entities.all()
            if ce.entity_type in ('GPE', 'ORG', 'EVENT', 'PERSON')
        ]
        title_text = f'{obj.cluster.title or ""} {obj.headline or ""}'.lower()
        cleaned = [
            (e.strip(), et)
            for e, et in rows
            if e and '\n' not in e and 2 <= len(e.strip()) <= 30 and 'updates' not in e.lower()
        ]
        cleaned.sort(
            key=lambda pair: (
                0 if pair[0].lower() in title_text else 1,
                0 if pair[1] in ('GPE', 'ORG') else 1,
                pair[0].lower(),
            )
        )
        seen = set()
        out = []
        for e, _ in cleaned:
            k = e.lower()
            if k not in seen:
                seen.add(k)
                out.append(e.title())
                if len(out) >= 5:
                    break
        return out

    def get_source_details(self, obj):
        urls = list(obj.sources or [])
        if not urls:
            return []
        preloaded = self.context.get('raw_articles_by_url')
        if preloaded is not None:
            by_url = {u: preloaded[u] for u in urls if u in preloaded}
        else:
            by_url = {r.url: r for r in RawArticle.objects.filter(url__in=urls)}
        details = []
        for url in urls:
            raw = by_url.get(url)
            if raw:
                sd = raw.source_data or {}
                details.append(
                    {
                        'raw_article_id': raw.id,
                        'url': raw.url,
                        'title': sd.get('title', raw.url),
                        'source_type': raw.source_type,
                        'published_at': sd.get('date', ''),
                        'fetched_at': raw.fetched_at,
                        'lead_image': sd.get('lead_image', ''),
                        'image_caption': sd.get('image_caption', ''),
                        'is_representational': bool(sd.get('is_representational', False)),
                    }
                )
            else:
                details.append(
                    {
                        'raw_article_id': None,
                        'url': url,
                        'title': url,
                        'source_type': 'rss',
                        'published_at': '',
                        'fetched_at': None,
                        'lead_image': '',
                        'image_caption': '',
                        'is_representational': False,
                    }
                )
        return details


class SynthesizedArticleDetailSerializer(SynthesizedArticleListSerializer):
    """Serializer for full synthesized article detail."""

    cluster_entities = serializers.SerializerMethodField()
    facts_timeline = serializers.SerializerMethodField()
    related_stories = serializers.SerializerMethodField()

    class Meta(SynthesizedArticleListSerializer.Meta):
        fields = SynthesizedArticleListSerializer.Meta.fields + [
            'created_at',
            'cluster_entities',
            'related_stories',
        ]

    def get_cluster_entities(self, obj):
        return list(obj.cluster.entities.values_list('entity', flat=True))

    def get_facts_timeline(self, obj):
        return normalize_facts_timeline(obj.facts_timeline or [])

    def get_related_stories(self, obj):
        try:
            vec = obj.vector
        except ArticleVector.DoesNotExist:
            vec = None
        if not vec:
            return []
        neighbors = (
            ArticleVector.objects.select_related('article', 'article__cluster')
            .filter(
                embedding_model=EMBEDDING_MODEL,
                article__cluster__status__in=['developing', 'settled'],
            )
            .exclude(article_id=obj.id)
            .annotate(distance=CosineDistance('embedding', vec.embedding))
            .filter(distance__lte=0.32)
            .order_by('distance')[:4]
        )
        return [
            {
                'id': n.article_id,
                'cluster_id': n.article.cluster_id,
                'headline': n.article.headline,
                'status': n.article.cluster.status,
                'source_count': len(n.article.sources or []),
                'similarity': round(max(0.0, 1.0 - float(n.distance)), 3),
            }
            for n in neighbors
        ]


class RawArticleListSerializer(serializers.ModelSerializer):
    """Serializer for staged/archived RawArticle list items."""

    title = serializers.SerializerMethodField()

    class Meta:
        model = RawArticle
        fields = ['id', 'url', 'source_type', 'title', 'is_archived', 'fetched_at']

    def get_title(self, obj):
        return obj.source_data.get('title', '')


class RawArticleDetailSerializer(serializers.ModelSerializer):
    """Serializer for cached RawArticle detail (hot or cold archive)."""

    content = serializers.SerializerMethodField()

    class Meta:
        model = RawArticle
        fields = [
            'id',
            'url',
            'source_type',
            'source_data',
            'content',
            'is_archived',
            'fetched_at',
        ]

    def get_content(self, obj):
        return obj.get_content()
