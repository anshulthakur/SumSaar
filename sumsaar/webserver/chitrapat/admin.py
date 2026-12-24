from django.contrib import admin

from .models import (
    ArticleVector,
    ClusterEntity,
    DataSource,
    PipelineEvent,
    RawArticle,
    RuntimeConfig,
    StoryCluster,
    SynthesizedArticle,
    UserInteraction,
    UserProfile,
)

admin.site.register(DataSource)
admin.site.register(RawArticle)
admin.site.register(StoryCluster)
admin.site.register(ClusterEntity)
admin.site.register(SynthesizedArticle)
admin.site.register(ArticleVector)
admin.site.register(UserProfile)
admin.site.register(UserInteraction)
admin.site.register(PipelineEvent)
admin.site.register(RuntimeConfig)
