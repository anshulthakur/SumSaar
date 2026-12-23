from datetime import datetime, timezone as dt_timezone
import logging
import os
import time
from typing import Optional

from bs4 import BeautifulSoup
from celery import current_app
from dateutil import parser as date_parser
import django
from django.conf import settings
import feedparser
import trafilatura

if not settings.configured:
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'sumsaar.webserver.webserver.settings')
    django.setup()

from django.utils import timezone

from chitrapat.models import DataSource, PipelineEvent, RawArticle
from sumsaar.crawler import scrape_with_playwright
from sumsaar.ingestion import extract_lead_image, get_rate_limiter

logger = logging.getLogger(__name__)


def parse_date_utc(pub_date_str: Optional[str]) -> Optional[datetime]:
    """Parse an arbitrary RSS/Atom date string into a timezone-aware UTC datetime."""
    if not pub_date_str:
        return None
    try:
        dt = date_parser.parse(pub_date_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=dt_timezone.utc)
        return dt.astimezone(dt_timezone.utc)
    except Exception as exc:
        logger.debug('Error parsing date %r: %s', pub_date_str, exc)
        return None


def _extract_entry_content(url: str, rss_html: str) -> tuple[str, str]:
    """Return (raw_html, clean_text) using trafilatura first, Playwright fallback."""
    rss_text = BeautifulSoup(rss_html, 'html.parser').get_text(' ', strip=True) if rss_html else ''
    if len(rss_text) >= 250:
        return rss_html, rss_text

    downloaded = trafilatura.fetch_url(url)
    if downloaded:
        extracted = trafilatura.extract(downloaded) or ''
        if len(extracted) >= 120:
            return downloaded, extracted

    try:
        pw_html, pw_text = scrape_with_playwright(url)
        return pw_html, pw_text
    except Exception as exc:
        logger.warning('Playwright fallback failed for %s: %s', url, exc)
        return '', rss_text


def ingest_source(source: DataSource, max_entries: int = 25) -> int:
    """Ingest incremental items from a single DataSource using its watermark."""
    limiter = get_rate_limiter()
    start = time.monotonic()

    if not limiter.acquire(f'source:{source.id}', source.rate_limit_rpm):
        PipelineEvent.objects.create(
            feed_id=source.id,
            source_type=source.source_type,
            stage='fetch',
            outcome='dropped',
            error_code='rate_limited',
            duration_ms=int((time.monotonic() - start) * 1000),
            detail=f'Rate limit exceeded for {source.name} ({source.rate_limit_rpm} rpm)',
        )
        return 0

    if source.source_type == 'web':
        html, text = _extract_entry_content(source.url, '')
        if not text:
            PipelineEvent.objects.create(
                feed_id=source.id,
                source_type=source.source_type,
                stage='extract',
                outcome='dropped',
                error_code='empty_content',
                duration_ms=int((time.monotonic() - start) * 1000),
                detail=f'Empty web extraction for {source.url}',
            )
            return 0
        image_meta = extract_lead_image(html)
        ra, created = RawArticle.objects.get_or_create(
            url=source.url,
            defaults={
                'source_type': source.source_type,
                'source_data': {
                    'title': source.name,
                    'content': text,
                    'date': timezone.now().isoformat(),
                    'feed_id': source.id,
                    **image_meta,
                },
            },
        )
        if created:
            current_app.send_task('chitrapat.tasks.process_item_task', args=[ra.id], queue='llm')
            return 1
        return 0

    feed_obj = feedparser.parse(source.url)
    if getattr(feed_obj, 'bozo', False) and not feed_obj.entries:
        PipelineEvent.objects.create(
            feed_id=source.id,
            source_type=source.source_type,
            stage='fetch',
            outcome='error',
            error_code='feed_parse_error',
            duration_ms=int((time.monotonic() - start) * 1000),
            detail=str(getattr(feed_obj, 'bozo_exception', 'Feed parse failed')),
        )
        return 0

    newest_dt = source.last_watermark
    ingested_count = 0

    for entry in feed_obj.entries[:max_entries]:
        link = getattr(entry, 'link', None)
        title = getattr(entry, 'title', '') or 'Untitled'
        if not link:
            continue

        pub_str = getattr(entry, 'published', None) or getattr(entry, 'updated', None)
        pub_dt = parse_date_utc(pub_str)
        if source.last_watermark and pub_dt and pub_dt <= source.last_watermark:
            continue

        rss_html = next(
            (c.get('value', '') for c in entry.get('content', []) if 'html' in c.get('type', '')),
            getattr(entry, 'summary', '') or '',
        )
        raw_html, clean_text = _extract_entry_content(link, rss_html)
        if not clean_text:
            PipelineEvent.objects.create(
                feed_id=source.id,
                source_type=source.source_type,
                stage='extract',
                outcome='dropped',
                error_code='empty_content',
                detail=f'Empty content for {link}',
            )
            continue

        image_meta = extract_lead_image(raw_html, entry)
        ra, created = RawArticle.objects.get_or_create(
            url=link,
            defaults={
                'source_type': source.source_type,
                'source_data': {
                    'title': title,
                    'content': clean_text,
                    'date': pub_dt.isoformat() if pub_dt else timezone.now().isoformat(),
                    'feed_id': source.id,
                    **image_meta,
                },
            },
        )
        if created:
            ingested_count += 1
            current_app.send_task('chitrapat.tasks.process_item_task', args=[ra.id], queue='llm')

        if pub_dt and (newest_dt is None or pub_dt > newest_dt):
            newest_dt = pub_dt

    if newest_dt and newest_dt != source.last_watermark:
        source.last_watermark = newest_dt
        source.save(update_fields=['last_watermark', 'updated_at'])

    PipelineEvent.objects.create(
        feed_id=source.id,
        source_type=source.source_type,
        stage='fetch',
        outcome='ok',
        duration_ms=int((time.monotonic() - start) * 1000),
        detail=f'Ingested {ingested_count} new items from {source.name}',
    )
    return ingested_count


def main(max_entries: int = 25, source_id: Optional[int] = None) -> int:
    """Poll active, non-blacklisted DB DataSources (or a single source if source_id is given)."""
    if source_id is not None:
        sources = DataSource.objects.filter(pk=source_id, is_blacklisted=False)
    else:
        sources = DataSource.objects.filter(is_active=True, is_blacklisted=False)
    total = 0
    for source in sources:
        try:
            total += ingest_source(source, max_entries=max_entries)
        except Exception as exc:
            logger.exception('Ingestion failed for source %s: %s', source.name, exc)
            PipelineEvent.objects.create(
                feed_id=source.id,
                source_type=source.source_type,
                stage='fetch',
                outcome='error',
                error_code=type(exc).__name__,
                detail=str(exc),
            )
    return total
