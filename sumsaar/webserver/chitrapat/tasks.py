from datetime import timedelta
import logging

from celery import shared_task
from django.utils import timezone

from chitrapat.models import PipelineEvent, RawArticle, RuntimeConfig, StoryCluster
from sumsaar.ingestion import get_storage_backend
from sumsaar.llm import LLMArticle, Summarizer
from sumsaar.pipeline import (
    compact_developing_clusters_core,
    process_incoming_article,
    settle_stale_developing_clusters,
)
from sumsaar.rss import main as rss_main
from sumsaar.settings import RAW_ARTICLE_RETENTION_DAYS

logger = logging.getLogger(__name__)


@shared_task(
    queue='ingestion',
    autoretry_for=(Exception,),
    retry_backoff=True,
    max_retries=3,
)
def fetch_articles_task(source_id=None):
    """Celery task to fetch articles on the ingestion queue (all active or single source)."""
    return rss_main(source_id=source_id)


@shared_task(
    queue='llm',
    autoretry_for=(Exception,),
    retry_backoff=True,
    max_retries=3,
)
def process_item_task(raw_article_id):
    """Celery task to process a single raw article (Embed -> L3 Verify -> LLM)."""
    process_incoming_article(raw_article_id)


@shared_task(
    queue='llm',
    autoretry_for=(Exception,),
    retry_backoff=True,
    max_retries=2,
)
def resynthesize_developing_clusters(cluster_id=None):
    """Periodic or on-demand quality-control re-synthesis of clusters."""
    if cluster_id is not None:
        clusters = StoryCluster.objects.filter(pk=cluster_id).prefetch_related('articles')
    else:
        clusters = StoryCluster.objects.filter(status='developing').prefetch_related('articles')[:20]
    summarizer = Summarizer()
    updated_count = 0
    for cluster in clusters:
        article = cluster.articles.first()
        if not article or not article.facts_timeline:
            continue
        prompt = (
            f'Rewrite a clean, cohesive news synthesis for "{article.headline}" '
            f'from these verified facts:\n{article.facts_timeline}'
        )
        res: LLMArticle = summarizer.generate(prompt, schema_model=LLMArticle)
        article.headline = res.title
        article.content = res.content
        article.save(update_fields=['headline', 'content', 'updated_at'])
        updated_count += 1
    if cluster_id is None:
        settle_stale_developing_clusters()
    return updated_count


@shared_task(
    queue='llm',
    autoretry_for=(Exception,),
    retry_backoff=True,
    max_retries=2,
)
def compact_developing_clusters(max_distance: float = 0.28, limit: int = 50):
    """Merge overlapping developing StoryClusters using primary RawArticle contents."""
    merged = compact_developing_clusters_core(max_distance=max_distance, limit=limit)
    settle_stale_developing_clusters()
    return merged


@shared_task(
    queue='ingestion',
    autoretry_for=(Exception,),
    retry_backoff=True,
    max_retries=3,
)
def archive_expired_raw_articles():
    """Compress & offload RawArticle payloads older than N days to cold storage."""
    cfg = RuntimeConfig.objects.filter(key='RAW_ARTICLE_RETENTION_DAYS').first()
    days = int(cfg.value) if cfg and isinstance(cfg.value, (int, float, str)) else RAW_ARTICLE_RETENTION_DAYS
    cutoff = timezone.now() - timedelta(days=days)

    storage = get_storage_backend()
    expired = RawArticle.objects.filter(is_archived=False, fetched_at__lt=cutoff)
    archived_count = 0

    for raw in expired.iterator():
        uri = storage.save_json(f'raw_articles/{raw.id}', raw.source_data)
        trimmed_meta = {
            'title': raw.source_data.get('title', ''),
            'date': raw.source_data.get('date'),
            'feed_id': raw.source_data.get('feed_id'),
            'lead_image': raw.source_data.get('lead_image', ''),
        }
        raw.source_data = trimmed_meta
        raw.archive_uri = uri
        raw.is_archived = True
        raw.save(update_fields=['source_data', 'archive_uri', 'is_archived'])
        archived_count += 1

    PipelineEvent.objects.create(
        stage='archive',
        outcome='ok',
        detail=f'Archived {archived_count} RawArticles older than {days} days.',
    )
    return archived_count
