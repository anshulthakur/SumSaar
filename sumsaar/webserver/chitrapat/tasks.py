from datetime import timedelta
import logging
import time

from celery import shared_task
from django.utils import timezone

from chitrapat.models import PipelineEvent, RawArticle, RuntimeConfig, StoryCluster
from sumsaar.ingestion.storage import get_storage_backend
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
    from sumsaar.rss import main as rss_main

    return rss_main(source_id=source_id)


@shared_task(
    queue='llm',
    autoretry_for=(Exception,),
    retry_backoff=30,
    retry_backoff_max=300,
    max_retries=3,
)
def process_item_task(raw_article_id, bypass_noise_gate=False):
    """Celery task to process a single raw article (Embed -> L3 Verify -> LLM)."""
    from sumsaar.pipeline import process_incoming_article

    process_incoming_article(raw_article_id, bypass_noise_gate=bypass_noise_gate)


@shared_task(
    queue='llm',
    autoretry_for=(Exception,),
    retry_backoff=30,
    retry_backoff_max=300,
    max_retries=2,
)
def resynthesize_developing_clusters(cluster_id=None):
    """Periodic or on-demand quality-control re-synthesis of clusters."""
    from sumsaar.llm import Summarizer
    from sumsaar.pipeline import resynthesize_cluster_article, settle_stale_developing_clusters

    if cluster_id is not None:
        clusters = StoryCluster.objects.filter(pk=cluster_id).prefetch_related('articles')
    else:
        clusters = StoryCluster.objects.filter(status='developing').prefetch_related('articles')[:20]
    summarizer = Summarizer()
    updated_count = 0
    for cluster in clusters:
        if resynthesize_cluster_article(cluster, summarizer=summarizer):
            updated_count += 1
    if cluster_id is None:
        settle_stale_developing_clusters()
    return updated_count


@shared_task(
    queue='llm',
    autoretry_for=(Exception,),
    retry_backoff=True,
    max_retries=1,
)
def generate_daily_brief_task():
    """Periodic or on-demand Daily Brief synthesis over top corroborated stories."""
    from sumsaar.brief import generate_and_save_daily_brief

    generate_and_save_daily_brief(use_llm=True)


@shared_task(
    queue='llm',
    autoretry_for=(Exception,),
    retry_backoff=True,
    max_retries=2,
)
def compact_developing_clusters(max_distance: float = 0.28, limit: int = 50):
    """Merge overlapping developing StoryClusters using primary RawArticle contents."""
    from sumsaar.pipeline import compact_developing_clusters_core, settle_stale_developing_clusters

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
    start = time.monotonic()
    expired = RawArticle.objects.filter(is_archived=False, fetched_at__lt=cutoff).order_by('id')
    archived_count = 0
    batch = []

    for raw in expired.iterator(chunk_size=200):
        uri = storage.save_json(f'raw_articles/{raw.id // 1000}/{raw.id}', raw.source_data)
        sd = raw.source_data or {}
        trimmed_meta = {
            'title': sd.get('title', ''),
            'date': sd.get('date'),
            'feed_id': sd.get('feed_id'),
            'lead_image': sd.get('lead_image', ''),
            'image_caption': sd.get('image_caption', ''),
            'is_representational': bool(sd.get('is_representational', False)),
        }
        raw.source_data = trimmed_meta
        raw.archive_uri = uri
        raw.is_archived = True
        batch.append(raw)
        archived_count += 1
        if len(batch) >= 200:
            RawArticle.objects.bulk_update(batch, ['source_data', 'archive_uri', 'is_archived'])
            batch.clear()

    if batch:
        RawArticle.objects.bulk_update(batch, ['source_data', 'archive_uri', 'is_archived'])

    PipelineEvent.objects.create(
        stage='archive',
        outcome='ok',
        duration_ms=int((time.monotonic() - start) * 1000),
        detail=f'Archived {archived_count} RawArticles older than {days} days.',
    )
    return archived_count
