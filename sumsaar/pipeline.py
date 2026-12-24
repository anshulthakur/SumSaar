from datetime import timedelta
import json
import logging
import os
import time

import django
from django.conf import settings

if not settings.configured:
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'sumsaar.webserver.webserver.settings')
    django.setup()

from django.contrib.postgres.search import SearchVector
from django.db import transaction
from django.db.models import Q
from django.utils import timezone
from pgvector.django import CosineDistance

from chitrapat.models import (
    ArticleVector,
    ClusterEntity,
    PipelineEvent,
    RawArticle,
    StoryCluster,
    SynthesizedArticle,
)
from sumsaar.llm import FactExtractor, FactExtractorOutput, LLMArticle, StoryUpdater, Summarizer
from sumsaar.nlp import embed_text, extract_entities, verify_event_match
from sumsaar.runtime_config import get_runtime_config
from sumsaar.settings import (
    BREAKING_WINDOW_HOURS,
    EMBEDDING_MODEL,
    LONG_RUNNING_WINDOW_DAYS,
    SIMILARITY_DISTANCE_THRESHOLD,
)

logger = logging.getLogger(__name__)


def _sync_cluster_entities(cluster: StoryCluster, text: str) -> None:
    """Persist deduplicated spaCy NER entities onto ClusterEntity."""
    for entity, entity_type in extract_entities(text):
        ClusterEntity.objects.get_or_create(
            cluster=cluster,
            entity=entity[:255],
            entity_type=entity_type[:50],
        )


def _extract_lead_image_payload(raw_article: RawArticle) -> dict:
    """Build a SynthesizedArticle.lead_image dict from a RawArticle's source_data."""
    sd = raw_article.source_data or {}
    url = sd.get('lead_image') or ''
    if not url:
        return {}
    domain = raw_article.url.split('/')[2] if '://' in raw_article.url else ''
    return {
        'url': url,
        'caption': sd.get('image_caption') or sd.get('title') or '',
        'credit': domain,
        'is_representational': bool(sd.get('is_representational', False)),
    }


def _derive_topics(keywords: list, text: str) -> list:
    """Use LLM keywords and fall back to top NER entities so stories always have topics."""
    seen = set()
    topics = []
    for kw in keywords or []:
        cleaned = str(kw).strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            topics.append(cleaned)
    if len(topics) < 2:
        for ent, label in extract_entities(text):
            if label not in {'GPE', 'ORG', 'EVENT', 'PERSON'}:
                continue
            cleaned = ent.strip().title()
            if len(cleaned) < 2 or cleaned.lower() in seen:
                continue
            seen.add(cleaned.lower())
            topics.append(cleaned)
            if len(topics) >= 5:
                break
    return topics[:5]


def _find_matching_article(title: str, content: str, embedding: list[float]):
    """
    Two-stage semantic search:
    1. Tiered pgvector HNSW retrieval (breaking 72h vs long_running 180d, distance < 0.20)
    2. CPU cross-encoder + spaCy NER verification gate
    """
    now = timezone.now()
    breaking_hours = int(get_runtime_config('BREAKING_WINDOW_HOURS', BREAKING_WINDOW_HOURS))
    sim_threshold = get_runtime_config('SIMILARITY_THRESHOLD', None)
    dist_threshold = (
        max(0.01, min(1.0, 1.0 - float(sim_threshold)))
        if sim_threshold is not None
        else SIMILARITY_DISTANCE_THRESHOLD
    )
    breaking_cutoff = now - timedelta(hours=breaking_hours)
    long_cutoff = now - timedelta(days=LONG_RUNNING_WINDOW_DAYS)

    candidates = (
        ArticleVector.objects.select_related('article', 'article__cluster')
        .filter(embedding_model=EMBEDDING_MODEL)
        .filter(
            Q(
                article__cluster__horizon='breaking',
                article__cluster__last_updated__gte=breaking_cutoff,
            )
            | Q(
                article__cluster__horizon='long_running',
                article__cluster__last_updated__gte=long_cutoff,
            )
        )
        .annotate(distance=CosineDistance('embedding', embedding))
        .filter(distance__lt=dist_threshold)
        .order_by('distance')[:3]
    )

    incoming_text = f'{title}\n{content}'
    for candidate in candidates:
        cand_article = candidate.article
        cand_text = f'{cand_article.headline}\n{cand_article.content}'
        passed, details = verify_event_match(incoming_text, cand_text)
        if passed:
            logger.info(
                'Matched cluster #%s (%s) dist=%.4f details=%s',
                cand_article.cluster_id,
                cand_article.headline,
                candidate.distance,
                details,
            )
            return candidate
        logger.info(
            'L3 gate rejected candidate #%s (%s): %s',
            cand_article.cluster_id,
            cand_article.headline,
            details,
        )
    return None


def _log_event(
    raw_article: RawArticle,
    stage: str,
    outcome: str,
    duration_ms: int,
    detail: str = '',
    error_code: str = '',
) -> None:
    PipelineEvent.objects.create(
        feed_id=raw_article.source_data.get('feed_id'),
        source_type=raw_article.source_type,
        stage=stage,
        outcome=outcome,
        error_code=error_code,
        duration_ms=duration_ms,
        detail=detail,
    )


def process_incoming_article(raw_article_id: int) -> None:
    """Main pipeline entry point: CPU Embed -> Tiered Search + L3 Gate -> LLM Synthesis."""
    start = time.monotonic()
    try:
        raw_article = RawArticle.objects.get(id=raw_article_id)
    except RawArticle.DoesNotExist:
        logger.error('RawArticle %s not found.', raw_article_id)
        return

    title = raw_article.source_data.get('title', '')
    content = raw_article.get_content()
    if not content:
        _log_event(
            raw_article,
            stage='cluster',
            outcome='dropped',
            duration_ms=int((time.monotonic() - start) * 1000),
            error_code='empty_content',
            detail=f'RawArticle #{raw_article_id} had empty content.',
        )
        return

    text_for_embedding = f'{title}\n{content}'
    embedding = embed_text(text_for_embedding)
    matched_vector = _find_matching_article(title, content, embedding)

    try:
        if matched_vector:
            matched_article = matched_vector.article
            fact_extractor = FactExtractor()
            story_updater = StoryUpdater()

            extracted: FactExtractorOutput = fact_extractor.generate(
                f'Source URL: {raw_article.url}\nTitle: {title}\n\n{content}',
                schema_model=FactExtractorOutput,
            )
            prompt = (
                f'Current Story:\nHeadline: {matched_article.headline}\n{matched_article.content}\n\n'
                f'Existing Facts Timeline:\n{json.dumps(matched_article.facts_timeline)}\n\n'
                f'New Facts:\n{extracted.model_dump_json()}'
            )
            updated: LLMArticle = story_updater.generate(prompt, schema_model=LLMArticle)

            merged_timeline = (
                [f.model_dump() for f in updated.facts_timeline]
                if updated.facts_timeline
                else matched_article.facts_timeline + [f.model_dump() for f in extracted.facts]
            )

            with transaction.atomic():
                matched_article.headline = updated.title
                matched_article.content = updated.content
                derived_topics = _derive_topics(
                    updated.keywords, f'{updated.title}\n{updated.content}'
                )
                if derived_topics:
                    matched_article.topics = derived_topics
                incoming_img = _extract_lead_image_payload(raw_article)
                if incoming_img and (
                    not (matched_article.lead_image or {}).get('url')
                    or (
                        matched_article.lead_image.get('is_representational')
                        and not incoming_img.get('is_representational')
                    )
                ):
                    matched_article.lead_image = incoming_img
                matched_article.facts_timeline = merged_timeline
                if raw_article.url not in matched_article.sources:
                    matched_article.sources = [*matched_article.sources, raw_article.url]
                matched_article.save()
                SynthesizedArticle.objects.filter(pk=matched_article.pk).update(
                    search_vector=SearchVector('headline', 'content')
                )

                matched_vector.embedding = embed_text(f'{updated.title}\n{updated.content}')
                matched_vector.embedding_model = EMBEDDING_MODEL
                matched_vector.save(update_fields=['embedding', 'embedding_model'])

                _sync_cluster_entities(matched_article.cluster, f'{updated.title}\n{updated.content}')
                matched_article.cluster.save(update_fields=['last_updated'])

            _log_event(
                raw_article,
                stage='llm',
                outcome='ok',
                duration_ms=int((time.monotonic() - start) * 1000),
                detail=f'StoryUpdater merged RawArticle #{raw_article.id} into Cluster #{matched_article.cluster_id}',
            )
        else:
            summarizer = Summarizer()
            summary: LLMArticle = summarizer.generate(
                f'Title: {title}\nSource URL: {raw_article.url}\n\n{content}',
                schema_model=LLMArticle,
            )
            timeline = [f.model_dump() for f in summary.facts_timeline]

            with transaction.atomic():
                cluster = StoryCluster.objects.create(title=summary.title)
                new_article = SynthesizedArticle.objects.create(
                    cluster=cluster,
                    headline=summary.title,
                    content=summary.content,
                    topics=_derive_topics(
                        summary.keywords, f'{summary.title}\n{summary.content}'
                    ),
                    lead_image=_extract_lead_image_payload(raw_article),
                    sources=[raw_article.url],
                    facts_timeline=timeline,
                )
                SynthesizedArticle.objects.filter(pk=new_article.pk).update(
                    search_vector=SearchVector('headline', 'content')
                )
                ArticleVector.objects.create(
                    article=new_article,
                    embedding_model=EMBEDDING_MODEL,
                    embedding=embedding,
                )
                _sync_cluster_entities(cluster, f'{summary.title}\n{summary.content}')

            _log_event(
                raw_article,
                stage='llm',
                outcome='ok',
                duration_ms=int((time.monotonic() - start) * 1000),
                detail=f'Summarizer created Cluster #{cluster.id} / Article #{new_article.id}',
            )
    except Exception as exc:
        _log_event(
            raw_article,
            stage='llm',
            outcome='error',
            duration_ms=int((time.monotonic() - start) * 1000),
            error_code=type(exc).__name__,
            detail=str(exc),
        )
        raise
