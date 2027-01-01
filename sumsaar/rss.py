from datetime import datetime, timezone as dt_timezone
import logging
import os
import time
from types import SimpleNamespace
from typing import Optional
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from celery import current_app
from dateutil import parser as date_parser
import django
from django.conf import settings
import feedparser
import requests
import trafilatura

if not settings.configured:
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'sumsaar.webserver.webserver.settings')
    django.setup()

from django.utils import timezone

from chitrapat.models import DataSource, PipelineEvent, RawArticle
from sumsaar.crawler import scrape_with_playwright
from sumsaar.ingestion import extract_lead_image, get_rate_limiter
from sumsaar.ingestion.compliance import (
    get_bot_user_agent,
    has_noai_directive,
    is_url_allowed_by_robots,
)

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


def _resolve_source_hints(source: DataSource) -> tuple[str, str]:
    """Resolve (content_mode, render_mode) from DataSource.config with legacy feed_type support."""
    cfg = source.config if isinstance(source.config, dict) else {}
    content_mode = cfg.get('content_mode')
    if not content_mode:
        legacy_ft = cfg.get('feed_type')
        if legacy_ft == 'title':
            content_mode = 'blurb'
        elif legacy_ft == 'story':
            content_mode = 'full'
        else:
            content_mode = 'auto'
    render_mode = cfg.get('render_mode') or 'auto'
    return content_mode, render_mode


def _extract_entry_content(
    url: str,
    rss_html: str,
    content_mode: str = 'auto',
    render_mode: str = 'auto',
) -> tuple[str, str]:
    """Return (raw_html, clean_text) using configured content_mode and render_mode."""
    html, text, _ = _extract_entry_content_with_meta(
        url, rss_html, content_mode=content_mode, render_mode=render_mode
    )
    return html, text


def _extract_entry_content_with_meta(
    url: str,
    rss_html: str,
    content_mode: str = 'auto',
    render_mode: str = 'auto',
) -> tuple[str, str, bool]:
    """Return (raw_html, clean_text, used_playwright) honoring content_mode & render_mode."""
    rss_text = BeautifulSoup(rss_html, 'html.parser').get_text(' ', strip=True) if rss_html else ''
    if content_mode == 'full' and rss_text:
        return rss_html, rss_text, False
    if content_mode == 'auto' and len(rss_text) >= 250:
        return rss_html, rss_text, False

    if not is_url_allowed_by_robots(url):
        logger.info('Skipping external fetch disallowed by robots.txt: %s', url)
        return '', rss_text, False

    if render_mode == 'js':
        try:
            pw_html, pw_text = scrape_with_playwright(url)
            if has_noai_directive(pw_html):
                logger.info('Skipping JS content due to noai directive: %s', url)
                return '', rss_text, False
            return pw_html, pw_text, True
        except Exception as exc:
            logger.warning('Playwright JS extraction failed for %s: %s', url, exc)
            return '', rss_text, False

    downloaded = trafilatura.fetch_url(url)
    if downloaded:
        if has_noai_directive(downloaded):
            logger.info('Skipping extracted content due to noai directive: %s', url)
            return '', rss_text, False
        extracted = trafilatura.extract(downloaded) or ''
        if len(extracted) >= 120:
            return downloaded, extracted, False

    if render_mode == 'ssr':
        return downloaded or '', rss_text, False

    try:
        pw_html, pw_text = scrape_with_playwright(url)
        return pw_html, pw_text, True
    except Exception as exc:
        logger.warning('Playwright fallback failed for %s: %s', url, exc)
        return '', rss_text, False


def _fetch_reddit_json_entries(url: str) -> list:
    """Parse Reddit JSON listing into feedparser-compatible entry objects."""
    resp = requests.get(url, headers={'User-Agent': get_bot_user_agent()}, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    children = payload.get('data', {}).get('children', [])
    entries = []
    for child in children:
        post = child.get('data') or {}
        permalink = post.get('permalink') or ''
        link = post.get('url') or (f'https://www.reddit.com{permalink}' if permalink else '')
        if not link:
            continue
        created_utc = post.get('created_utc')
        pub_iso = (
            datetime.fromtimestamp(float(created_utc), tz=dt_timezone.utc).isoformat()
            if created_utc
            else None
        )
        entries.append(
            SimpleNamespace(
                link=link,
                title=post.get('title') or 'Untitled',
                published=pub_iso,
                updated=pub_iso,
                summary=post.get('selftext') or '',
                content=[],
                get=lambda k, default=None: default,
            )
        )
    return entries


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

    content_mode, render_mode = _resolve_source_hints(source)

    if source.source_type == 'web':
        html, text, used_pw = _extract_entry_content_with_meta(
            source.url, '', content_mode='blurb', render_mode=render_mode
        )
        if used_pw:
            PipelineEvent.objects.create(
                feed_id=source.id,
                source_type=source.source_type,
                stage='extract',
                outcome='ok',
                error_code='playwright_fallback',
                detail=f'Playwright fallback used for {source.url}',
            )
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
        ingested = 0
        if created:
            current_app.send_task('chitrapat.tasks.process_item_task', args=[ra.id], queue='llm')
            ingested = 1
        PipelineEvent.objects.create(
            feed_id=source.id,
            source_type=source.source_type,
            stage='fetch',
            outcome='ok',
            duration_ms=int((time.monotonic() - start) * 1000),
            detail=f'Ingested {ingested} web item from {source.name}',
        )
        return ingested

    entries = None
    if source.source_type == 'reddit' and source.url.rstrip('/').endswith('.json'):
        try:
            entries = _fetch_reddit_json_entries(source.url)
        except Exception as exc:
            PipelineEvent.objects.create(
                feed_id=source.id,
                source_type=source.source_type,
                stage='fetch',
                outcome='error',
                error_code='feed_parse_error',
                duration_ms=int((time.monotonic() - start) * 1000),
                detail=str(exc),
            )
            return 0
    else:
        try:
            resp = requests.get(
                source.url,
                headers={'User-Agent': get_bot_user_agent()},
                timeout=15,
            )
            resp.raise_for_status()
            feed_obj = feedparser.parse(resp.content)
        except requests.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else 0
            reason = exc.response.reason if exc.response is not None else str(exc)
            PipelineEvent.objects.create(
                feed_id=source.id,
                source_type=source.source_type,
                stage='fetch',
                outcome='error',
                error_code=f'http_{status_code}' if status_code else 'http_error',
                duration_ms=int((time.monotonic() - start) * 1000),
                detail=f'HTTP {status_code} {reason} fetching {source.url}'.strip(),
            )
            return 0
        except requests.RequestException as exc:
            PipelineEvent.objects.create(
                feed_id=source.id,
                source_type=source.source_type,
                stage='fetch',
                outcome='error',
                error_code='fetch_error',
                duration_ms=int((time.monotonic() - start) * 1000),
                detail=f'{type(exc).__name__}: {exc}',
            )
            return 0
        feed_status = int(getattr(feed_obj, 'status', 200) or 200)
        if feed_status >= 400 and not feed_obj.entries:
            PipelineEvent.objects.create(
                feed_id=source.id,
                source_type=source.source_type,
                stage='fetch',
                outcome='error',
                error_code=f'http_{feed_status}',
                duration_ms=int((time.monotonic() - start) * 1000),
                detail=f'HTTP {feed_status} fetching {source.url}',
            )
            return 0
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
        entries = list(feed_obj.entries)

    # Sort dated entries newest-first so oldest-first feeds don't starve recent items
    epoch_min = datetime.min.replace(tzinfo=dt_timezone.utc)
    dated_entries = []
    for idx, entry in enumerate(entries):
        pub_str = getattr(entry, 'published', None) or getattr(entry, 'updated', None)
        pub_dt = parse_date_utc(pub_str)
        dated_entries.append((pub_dt, idx, entry))
    dated_entries.sort(key=lambda item: (item[0] or epoch_min, -item[1]), reverse=True)
    candidate_entries = dated_entries[:max_entries]

    candidate_links = [
        getattr(entry, 'link', None)
        for _, _, entry in candidate_entries
        if getattr(entry, 'link', None)
    ]
    existing_urls = (
        set(RawArticle.objects.filter(url__in=candidate_links).values_list('url', flat=True))
        if candidate_links
        else set()
    )

    newest_dt = source.last_watermark
    ingested_count = 0

    for pub_dt, _, entry in candidate_entries:
        link = getattr(entry, 'link', None)
        title = getattr(entry, 'title', '') or 'Untitled'
        if not link:
            continue
        if link in existing_urls:
            continue

        if source.last_watermark and pub_dt and pub_dt <= source.last_watermark:
            continue

        domain = urlparse(link).netloc
        if domain and not limiter.acquire(f'domain:{domain}', max(source.rate_limit_rpm, 30)):
            continue

        rss_html = next(
            (c.get('value', '') for c in entry.get('content', []) if 'html' in c.get('type', '')),
            getattr(entry, 'summary', '') or '',
        )
        raw_html, clean_text, used_pw = _extract_entry_content_with_meta(
            link, rss_html, content_mode=content_mode, render_mode=render_mode
        )
        if used_pw:
            PipelineEvent.objects.create(
                feed_id=source.id,
                source_type=source.source_type,
                stage='extract',
                outcome='ok',
                error_code='playwright_fallback',
                detail=f'Playwright fallback used for {link}',
            )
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

        existing_urls.add(link)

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
