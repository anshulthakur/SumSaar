from contextlib import ExitStack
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
from sumsaar.llm import (
    FactExtractor,
    FactExtractorOutput,
    LLMArticle,
    StoryUpdater,
    Summarizer,
    TimelineReconciler,
)
from sumsaar.nlp import (
    embed_text,
    extract_entities,
    verify_event_match,
    verify_event_matches_batch,
)

_ORIG_VERIFY_EVENT_MATCH = verify_event_match
from sumsaar.runtime_config import get_runtime_config
from sumsaar.settings import (
    BREAKING_WINDOW_HOURS,
    EMBEDDING_MODEL,
    LONG_RUNNING_WINDOW_DAYS,
    SIMILARITY_DISTANCE_THRESHOLD,
)
from sumsaar.telemetry import init_llm_telemetry, trace_span
from sumsaar.timeline import normalize_facts_timeline, split_dated_and_context_facts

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


def format_numbered_sources(
    urls: list,
    raw_articles_by_url: dict | None = None,
    char_budget: int = 1500,
) -> str:
    """Format numbered [1], [2], ... source blocks so LLM outputs align with SynthesizedArticle.sources."""
    blocks = []
    for idx, url in enumerate(urls or [], start=1):
        raw = raw_articles_by_url.get(url) if raw_articles_by_url else None
        if raw:
            sd = raw.source_data or {}
            text = (raw.get_content() or '')[:char_budget]
            blocks.append(f"[{idx}] {url} — {sd.get('title', '')}\n{text}".strip())
        else:
            blocks.append(f'[{idx}] {url}')
    return '\n\n---\n\n'.join(blocks)


def format_tagged_facts(facts: list, urls: list) -> tuple[str, str]:
    """
    Format reconciled facts into (dated_timeline_block, undated_context_block),
    prefixing each item with its deterministic [n] citation index from urls.
    """
    url_to_idx = {u: idx for idx, u in enumerate(urls or [], start=1)}
    dated, context = split_dated_and_context_facts(facts)

    def _fmt(item: dict) -> str:
        src = str(item.get('source') or '').strip()
        tag = f'[{url_to_idx[src]}]' if src in url_to_idx else (f'[{src}]' if src else '')
        ts = str(item.get('timestamp') or '').strip()
        prefix = ' '.join(p for p in (f'[{ts}]' if ts else '', tag) if p)
        status_note = ' (updated)' if item.get('conflict_resolved') else ''
        return f"- {prefix} {item.get('entity', '')}: {item.get('value', '')}{status_note}".strip()

    dated_block = '\n'.join(_fmt(f) for f in dated) or 'None'
    context_block = '\n'.join(_fmt(f) for f in context) or 'None'
    return dated_block, context_block


def resynthesize_cluster_article(cluster: StoryCluster, summarizer: Summarizer | None = None) -> bool:
    """Re-synthesize a cluster from primary RawArticles + facts_timeline and refresh all derived indexes."""
    article = cluster.articles.first()
    if not article or (not article.facts_timeline and not article.sources):
        return False

    summarizer = summarizer or Summarizer()
    urls = list(article.sources or [])
    raw_by_url = {r.url: r for r in RawArticle.objects.filter(url__in=urls)}
    char_budget = max(400, 12000 // max(1, len(urls)))

    if raw_by_url:
        sources_block = format_numbered_sources(urls, raw_by_url, char_budget=char_budget)
        prompt = (
            f'Re-synthesize a cohesive, accurate news article for "{article.headline}" '
            f'with inline [1], [2] citations from these Numbered Sources:\n\n{sources_block}\n\n'
            f'Verified Atomic Facts:\n{article.facts_timeline}'
        )
    else:
        sources_block = format_numbered_sources(urls)
        prompt = (
            f'Rewrite a clean, cohesive news synthesis for "{article.headline}" '
            f'with inline [1], [2] citations matching:\n{sources_block}\n\n'
            f'Verified Facts:\n{article.facts_timeline}'
        )

    res: LLMArticle = summarizer.generate(prompt, schema_model=LLMArticle)
    updated_timeline = (
        normalize_facts_timeline([f.model_dump() for f in res.facts_timeline])
        if res.facts_timeline
        else article.facts_timeline
    )
    with transaction.atomic():
        article.headline = res.title
        article.content = res.content
        derived_topics = _derive_topics(res.keywords, f'{res.title}\n{res.content}')
        if derived_topics:
            article.topics = derived_topics
        article.facts_timeline = updated_timeline
        article.save()
        SynthesizedArticle.objects.filter(pk=article.pk).update(
            search_vector=SearchVector('headline', 'content')
        )
        vec, _ = ArticleVector.objects.get_or_create(
            article=article,
            defaults={
                'embedding_model': EMBEDDING_MODEL,
                'embedding': embed_text(f'{res.title}\n{res.content}'),
            },
        )
        vec.embedding = embed_text(f'{res.title}\n{res.content}')
        vec.embedding_model = EMBEDDING_MODEL
        vec.save(update_fields=['embedding', 'embedding_model'])
        _sync_cluster_entities(cluster, f'{res.title}\n{res.content}')
        cluster.save(update_fields=['last_updated'])
    return True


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

    candidates = list(
        ArticleVector.objects.select_related('article', 'article__cluster')
        .exclude(article__cluster__status='merged')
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
            | Q(
                article__cluster__status__in=['settled', 'archived'],
                article__cluster__last_updated__gte=long_cutoff,
            )
        )
        .annotate(distance=CosineDistance('embedding', embedding))
        .filter(distance__lt=dist_threshold)
        .order_by('distance')[:3]
    )
    if not candidates:
        return None

    incoming_text = f'{title}\n{content}'
    cand_texts = [f'{c.article.headline}\n{c.article.content}' for c in candidates]
    if verify_event_match is not _ORIG_VERIFY_EVENT_MATCH:
        verifications = [verify_event_match(incoming_text, ct) for ct in cand_texts]
    else:
        verifications = verify_event_matches_batch(incoming_text, cand_texts)
    for candidate, (passed, details) in zip(candidates, verifications):
        cand_article = candidate.article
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
    cluster_ms = int((time.monotonic() - start) * 1000)
    _log_event(
        raw_article,
        stage='cluster',
        outcome='ok',
        duration_ms=cluster_ms,
        detail=(
            f'Matched Cluster #{matched_vector.article.cluster_id}'
            if matched_vector
            else f'No match; creating new cluster for RawArticle #{raw_article_id}'
        ),
    )

    start = time.monotonic()
    init_llm_telemetry()
    stack = ExitStack()
    try:
        stack.enter_context(
            trace_span(
                'process_incoming_article',
                {'raw_article_id': raw_article_id, 'matched': bool(matched_vector)},
            )
        )
        if matched_vector:
            matched_article = matched_vector.article
            story_updater = StoryUpdater()
            char_budget = max(2400, story_updater.num_ctx * 2)

            all_urls = list(dict.fromkeys([*(matched_article.sources or []), raw_article.url]))
            numbered_sources = format_numbered_sources(all_urls)
            source_num = all_urls.index(raw_article.url) + 1
            pub_date = (raw_article.source_data or {}).get('date', '')

            # Step 1: Extract dated events & undated context facts from the incoming article
            step1_start = time.monotonic()
            fact_extractor = FactExtractor()
            extracted: FactExtractorOutput = fact_extractor.generate(
                (
                    f'Source URL: {raw_article.url}\n'
                    f'Published Date: {pub_date}\n'
                    f'Title: {title}\n\n'
                    f'{content[:char_budget]}'
                ),
                schema_model=FactExtractorOutput,
            )
            extracted_facts_list = [
                {**f.model_dump(), 'source': raw_article.url} for f in extracted.facts
            ]
            _log_event(
                raw_article,
                stage='extract_facts',
                outcome='ok',
                duration_ms=int((time.monotonic() - step1_start) * 1000),
                detail=f'FactExtractor extracted {len(extracted_facts_list)} fact(s) from RawArticle #{raw_article.id}',
            )

            # Step 2: Reconcile new facts with the established timeline (preserving source URLs)
            step2_start = time.monotonic()
            existing_facts = list(matched_article.facts_timeline or [])
            if existing_facts and extracted_facts_list:
                reconciler = TimelineReconciler()
                reconciled: FactExtractorOutput = reconciler.generate(
                    (
                        f'Existing Timeline & Context:\n{json.dumps(existing_facts[-40:])}\n\n'
                        f'New Facts (from [{source_num}] {raw_article.url}):\n'
                        f'{json.dumps(extracted_facts_list)}'
                    ),
                    schema_model=FactExtractorOutput,
                )
                reconciled_list = [
                    {**f.model_dump(), 'source': f.source or raw_article.url}
                    for f in reconciled.facts
                ]
                merged_timeline = normalize_facts_timeline(
                    reconciled_list if reconciled_list else existing_facts + extracted_facts_list
                )
                _log_event(
                    raw_article,
                    stage='reconcile',
                    outcome='ok',
                    duration_ms=int((time.monotonic() - step2_start) * 1000),
                    detail=f'TimelineReconciler produced {len(merged_timeline)} timeline item(s) for Cluster #{matched_article.cluster_id}',
                )
            else:
                merged_timeline = normalize_facts_timeline(existing_facts + extracted_facts_list)

            # Step 3: Synthesize comprehensive article from reconciled timeline + [n] provenance
            step3_start = time.monotonic()
            dated_block, context_block = format_tagged_facts(merged_timeline, all_urls)
            prompt = (
                f'Current Story:\nHeadline: {matched_article.headline}\n'
                f'{(matched_article.content or "")[:char_budget // 2]}\n\n'
                f'Numbered Sources:\n{numbered_sources}\n\n'
                f'Reconciled Chronological Timeline:\n{dated_block}\n\n'
                f'Background & Context Facts:\n{context_block}\n\n'
                f'Latest Source Excerpt ([{source_num}] {raw_article.url}):\n'
                f'Title: {title}\n{content[:1200]}'
            )
            updated: LLMArticle = story_updater.generate(prompt, schema_model=LLMArticle)
            if updated.facts_timeline and not extracted_facts_list:
                merged_timeline = normalize_facts_timeline(
                    [f.model_dump() for f in updated.facts_timeline]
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
                if matched_article.cluster.status in ('settled', 'archived'):
                    matched_article.cluster.status = 'developing'
                    matched_article.cluster.save(update_fields=['status', 'last_updated'])
                else:
                    matched_article.cluster.save(update_fields=['last_updated'])

            _log_event(
                raw_article,
                stage='llm',
                outcome='ok',
                duration_ms=int((time.monotonic() - step3_start) * 1000),
                detail=f'StoryUpdater merged RawArticle #{raw_article.id} into Cluster #{matched_article.cluster_id}',
            )
        else:
            summarizer = Summarizer()
            summary: LLMArticle = summarizer.generate(
                f'Numbered Sources:\n[1] {raw_article.url} — {title}\n\n{content}',
                schema_model=LLMArticle,
            )
            timeline = normalize_facts_timeline(
                [f.model_dump() for f in summary.facts_timeline]
            )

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
    finally:
        stack.close()


def _merge_facts_timelines(facts_a: list, facts_b: list) -> list:
    """Union atomic facts timelines, infer missing timestamps, and sort chronologically."""
    return normalize_facts_timeline([*(facts_a or []), *(facts_b or [])])


def merge_clusters_db(
    target_art: SynthesizedArticle,
    absorbed_articles: list[SynthesizedArticle],
) -> tuple[list, list, dict]:
    """
    Canonical DB merge of absorbed_articles into target_art:
    unions sources, facts_timeline, ClusterEntity rows, selects best lead_image,
    and retires absorbed clusters as status='merged' with vectors deleted.
    """
    merged_sources = list(target_art.sources or [])
    merged_timeline = list(target_art.facts_timeline or [])
    best_image = target_art.lead_image or {}

    for art_b in absorbed_articles:
        merged_sources = list(dict.fromkeys([*merged_sources, *(art_b.sources or [])]))
        merged_timeline = _merge_facts_timelines(merged_timeline, art_b.facts_timeline)
        cand_img = art_b.lead_image or {}
        if cand_img.get('url') and (
            not best_image.get('url')
            or (
                best_image.get('is_representational')
                and not cand_img.get('is_representational')
            )
        ):
            best_image = cand_img

    with transaction.atomic():
        target_art.sources = merged_sources
        target_art.facts_timeline = merged_timeline
        if best_image:
            target_art.lead_image = best_image
        target_art.save(update_fields=['sources', 'facts_timeline', 'lead_image', 'updated_at'])

        for art_b in absorbed_articles:
            for ce in art_b.cluster.entities.all():
                ClusterEntity.objects.get_or_create(
                    cluster=target_art.cluster,
                    entity=ce.entity,
                    entity_type=ce.entity_type,
                )
            StoryCluster.objects.filter(pk=art_b.cluster_id).update(status='merged')
            ArticleVector.objects.filter(article=art_b).delete()

    return merged_sources, merged_timeline, best_image


def compact_developing_clusters_core(
    max_distance: float = 0.28,
    min_entity_jaccard: float = 0.15,
    limit: int = 50,
) -> int:
    """
    Merge overlapping developing StoryClusters using primary RawArticle contents
    (avoiding summary-of-summary data loss) and unioned facts_timeline.
    """
    vectors = list(
        ArticleVector.objects.select_related('article', 'article__cluster')
        .filter(
            embedding_model=EMBEDDING_MODEL,
            article__cluster__status='developing',
        )
        .order_by('-article__cluster__last_updated')[:limit]
    )
    absorbed_cluster_ids = set()
    merged_count = 0
    summarizer = Summarizer()

    for vec_a in vectors:
        art_a = vec_a.article
        if art_a.cluster_id in absorbed_cluster_ids:
            continue

        neighbors = (
            ArticleVector.objects.select_related('article', 'article__cluster')
            .filter(
                embedding_model=EMBEDDING_MODEL,
                article__cluster__status='developing',
            )
            .exclude(article__cluster_id__in=absorbed_cluster_ids | {art_a.cluster_id})
            .annotate(distance=CosineDistance('embedding', vec_a.embedding))
            .filter(distance__lte=max_distance)
            .order_by('distance')[:5]
        )

        to_absorb = []
        text_a = f'{art_a.headline}\n{art_a.content}'
        for vec_b in neighbors:
            art_b = vec_b.article
            text_b = f'{art_b.headline}\n{art_b.content}'
            matched, diag = verify_event_match(
                text_a, text_b, min_entity_jaccard=min_entity_jaccard
            )
            if not matched and diag.get('reason') == 'location_conflict':
                # Allow cross-angle compaction if entity overlap is strong (e.g. same person/org)
                ents_a = {e for e, _ in extract_entities(text_a)}
                ents_b = {e for e, _ in extract_entities(text_b)}
                union = ents_a | ents_b
                jaccard = len(ents_a & ents_b) / len(union) if union else 0.0
                matched = jaccard >= 0.20
            if matched:
                to_absorb.append(art_b)

        if not to_absorb:
            continue

        merged_sources = list(art_a.sources or [])
        merged_timeline = list(art_a.facts_timeline or [])
        best_image = art_a.lead_image or {}

        for art_b in to_absorb:
            merged_sources = list(dict.fromkeys([*merged_sources, *(art_b.sources or [])]))
            merged_timeline = _merge_facts_timelines(merged_timeline, art_b.facts_timeline)
            cand_img = art_b.lead_image or {}
            if cand_img.get('url') and (
                not best_image.get('url')
                or (
                    best_image.get('is_representational')
                    and not cand_img.get('is_representational')
                )
            ):
                best_image = cand_img

        compact_start = time.monotonic()
        raw_by_url = {
            r.url: r for r in RawArticle.objects.filter(url__in=merged_sources).order_by('fetched_at')
        }
        char_budget = max(400, 12000 // max(1, len(raw_by_url) or len(merged_sources)))
        sources_text = format_numbered_sources(
            merged_sources, raw_by_url, char_budget=char_budget
        )

        prompt = (
            'Synthesize a single comprehensive, accurate article with inline [1], [2] citations '
            'from these Numbered Sources and verified atomic facts without dropping numerical details:\n\n'
            + sources_text
            + f'\n\nVerified Atomic Facts:\n{merged_timeline}'
        )
        res: LLMArticle = summarizer.generate(prompt, schema_model=LLMArticle)
        final_timeline = (
            _merge_facts_timelines(
                merged_timeline, [f.model_dump() for f in res.facts_timeline]
            )
            if res.facts_timeline
            else merged_timeline
        )

        with transaction.atomic():
            merged_sources, _, _ = merge_clusters_db(art_a, to_absorb)
            art_a.headline = res.title
            art_a.content = res.content
            art_a.facts_timeline = final_timeline
            art_a.topics = _derive_topics(res.keywords, f'{res.title}\n{res.content}')
            art_a.save()
            SynthesizedArticle.objects.filter(pk=art_a.pk).update(
                search_vector=SearchVector('headline', 'content')
            )
            vec_a.embedding = embed_text(f'{res.title}\n{res.content}')
            vec_a.save(update_fields=['embedding'])
            _sync_cluster_entities(art_a.cluster, f'{res.title}\n{res.content}')
            art_a.cluster.save(update_fields=['last_updated'])

            for art_b in to_absorb:
                absorbed_cluster_ids.add(art_b.cluster_id)
                merged_count += 1

        PipelineEvent.objects.create(
            stage='cluster',
            outcome='ok',
            duration_ms=int((time.monotonic() - compact_start) * 1000),
            detail=(
                f'Compacted {len(to_absorb)} duplicate cluster(s) into '
                f'Cluster #{art_a.cluster_id} ({len(merged_sources)} sources)'
            ),
        )

    return merged_count


def settle_stale_developing_clusters(long_running_days: int = 30) -> int:
    """
    Transition quiet developing clusters to settled after inactivity:
    - breaking: inactive > BREAKING_WINDOW_HOURS
    - long_running: inactive > long_running_days (default 30d)
    """
    now = timezone.now()
    breaking_hours = int(get_runtime_config('BREAKING_WINDOW_HOURS', BREAKING_WINDOW_HOURS))
    breaking_cutoff = now - timedelta(hours=breaking_hours)
    long_cutoff = now - timedelta(days=long_running_days)

    settled_count = StoryCluster.objects.filter(status='developing').filter(
        Q(horizon='breaking', last_updated__lt=breaking_cutoff)
        | Q(horizon='long_running', last_updated__lt=long_cutoff)
    ).update(status='settled')

    if settled_count:
        PipelineEvent.objects.create(
            stage='cluster',
            outcome='ok',
            detail=f'Auto-settled {settled_count} inactive developing cluster(s)',
        )
    return settled_count
