from rest_framework import serializers

from chitrapat.models import RawArticle, SynthesizedArticle


class SynthesizedArticleListSerializer(serializers.ModelSerializer):
    """Serializer for synthesized story feed items."""

    status = serializers.CharField(source='cluster.status', read_only=True)
    horizon = serializers.CharField(source='cluster.horizon', read_only=True)

    class Meta:
        model = SynthesizedArticle
        fields = [
            'id',
            'cluster_id',
            'status',
            'horizon',
            'headline',
            'content',
            'sources',
            'facts_timeline',
            'updated_at',
        ]


class SynthesizedArticleDetailSerializer(SynthesizedArticleListSerializer):
    """Serializer for full synthesized article detail."""

    class Meta(SynthesizedArticleListSerializer.Meta):
        fields = SynthesizedArticleListSerializer.Meta.fields + ['created_at']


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
