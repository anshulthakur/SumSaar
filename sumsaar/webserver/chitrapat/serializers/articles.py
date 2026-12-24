from rest_framework import serializers

from chitrapat.models import RawArticle, SynthesizedArticle


class SynthesizedArticleListSerializer(serializers.ModelSerializer):
    """Serializer for synthesized story feed items."""

    status = serializers.CharField(source='cluster.status', read_only=True)
    horizon = serializers.CharField(source='cluster.horizon', read_only=True)
    topics = serializers.SerializerMethodField()
    source_details = serializers.SerializerMethodField()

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
            'updated_at',
        ]

    def get_topics(self, obj):
        if obj.topics:
            return obj.topics
        rows = list(
            obj.cluster.entities.filter(entity_type__in=['GPE', 'ORG', 'EVENT', 'PERSON'])
            .values_list('entity', 'entity_type')
        )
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

    class Meta(SynthesizedArticleListSerializer.Meta):
        fields = SynthesizedArticleListSerializer.Meta.fields + ['created_at', 'cluster_entities']

    def get_cluster_entities(self, obj):
        return list(obj.cluster.entities.values_list('entity', flat=True))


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
            'archive_uri',
            'fetched_at',
        ]

    def get_content(self, obj):
        return obj.get_content()
