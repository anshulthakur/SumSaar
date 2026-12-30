from collections import Counter
from datetime import timedelta
import logging
import re
import time

from django.db.models import F, Func, IntegerField
from django.utils import timezone
import numpy as np

from chitrapat.geo import BY_ALPHA2, normalize_country_code
from chitrapat.models import (
    ArticleVector,
    ClusterEntity,
    DailyBrief,
    PipelineEvent,
    SynthesizedArticle,
    UserInteraction,
    UserProfile,
)
from sumsaar.llm import DailyBriefGenerator, DailyBriefOutput

logger = logging.getLogger(__name__)

_WIRE_ARTIFACT_RE = re.compile(
    r'(?:^|\s)-\s*(?:Edited by|Published On|Last Updated On)\b.*?(?=\s+[A-Z][a-z]|$)',
    re.IGNORECASE,
)


def _extract_clean_tldr(article: SynthesizedArticle) -> str:
    raw_content = (article.content or '').strip()
    if not raw_content:
        return ''
    first_para = raw_content.split('\n\n', 1)[0].strip()
    if first_para.lower().startswith('tl;dr:'):
        candidate = first_para[6:].strip()
    else:
        candidate = first_para
    headline_norm = (article.headline or '').strip()
    if headline_norm and candidate.lower().startswith(headline_norm.lower()):
        candidate = candidate[len(headline_norm):].lstrip(' :-–—')
    candidate = _WIRE_ARTIFACT_RE.sub(' ', candidate)
    candidate = re.sub(r'\s+', ' ', candidate).strip()
    return candidate[:240]


def build_daily_brief_snapshot(hours: int = 24, max_items: int = 18) -> dict:
    """Build a deterministic, corroborated 24h snapshot for DailyBrief."""
    now = timezone.now()
    cutoff = now - timedelta(hours=hours)

    qs = (
        SynthesizedArticle.objects.select_related('cluster')
        .exclude(cluster__status__in=['merged', 'rejected'])
        .filter(updated_at__gte=cutoff)
        .annotate(
            sources_count=Func(
                F('sources'),
                function='jsonb_array_length',
                output_field=IntegerField(),
            )
        )
        .order_by('-sources_count', '-updated_at')
    )
    all_recent = list(qs[: max_items * 3])
    if not all_recent:
        all_recent = list(
            SynthesizedArticle.objects.select_related('cluster')
            .exclude(cluster__status__in=['merged', 'rejected'])
            .annotate(
                sources_count=Func(
                    F('sources'),
                    function='jsonb_array_length',
                    output_field=IntegerField(),
                )
            )
            .order_by('-sources_count', '-updated_at')[:max_items]
        )

    multi = [a for a in all_recent if (getattr(a, 'sources_count', 0) or 0) >= 2]
    pool = multi if len(multi) >= 5 else all_recent

    scored = []
    for art in pool:
        sc = max(1, int(getattr(art, 'sources_count', None) or len(art.sources or []) or 1))
        age_hours = max(0.0, (now - art.updated_at).total_seconds() / 3600.0)
        importance = sc * (0.5 ** (age_hours / 24.0))
        scored.append((importance, sc, art))
    scored.sort(key=lambda x: (-x[0], -x[1], -x[2].updated_at.timestamp()))
    selected = scored[:max_items]

    sections_map: dict[str, list[dict]] = {}
    country_counts: Counter = Counter()
    selected_cluster_ids: list[int] = []

    for importance, sc, art in selected:
        selected_cluster_ids.append(art.cluster_id)
        topics = [str(t).strip() for t in (art.topics or []) if str(t).strip()]
        primary_topic = topics[0] if topics else 'Top Developments'
        countries = []
        for raw_c in art.countries or []:
            code = normalize_country_code(raw_c)
            if code and code not in countries:
                countries.append(code)
                country_counts[code] += 1

        item = {
            'article_id': art.id,
            'cluster_id': art.cluster_id,
            'headline': art.headline,
            'tldr': _extract_clean_tldr(art),
            'sources_count': sc,
            'countries': countries,
            'topics': topics,
            'importance_score': round(importance, 3),
            'status': art.cluster.status,
            'updated_at': art.updated_at.isoformat(),
        }
        bucket = sections_map.setdefault(primary_topic, [])
        if len(bucket) < 4:
            bucket.append(item)

    sections = [
        {'topic': topic, 'items': items}
        for topic, items in sorted(
            sections_map.items(),
            key=lambda kv: (-sum(i['importance_score'] for i in kv[1]), kv[0]),
        )[:5]
    ]

    top_countries = []
    for code, cnt in country_counts.most_common(8):
        entry = BY_ALPHA2.get(code)
        top_countries.append(
            {'code': code, 'name': entry[2] if entry else code, 'count': cnt}
        )

    entity_counts: Counter = Counter()
    if selected_cluster_ids:
        for ent, etype in ClusterEntity.objects.filter(
            cluster_id__in=selected_cluster_ids
        ).values_list('entity', 'entity_type'):
            if etype != 'DATE' and ent:
                entity_counts[(ent, etype)] += 1
    top_entities = [
        {'entity': ent, 'entity_type': etype, 'count': cnt}
        for (ent, etype), cnt in entity_counts.most_common(10)
    ]

    fallback_bullets = []
    for _imp, _sc, art in selected[:4]:
        tldr = _extract_clean_tldr(art)
        text = f'{art.headline} — {tldr}' if tldr else art.headline
        fallback_bullets.append({'text': text[:260], 'cluster_ids': [art.cluster_id]})

    return {
        'brief_date': now.date().isoformat(),
        'edition': 'rolling_24h',
        'headline': f"Daily Brief — {now.strftime('%b %d, %Y')}",
        'overview_bullets': fallback_bullets,
        'sections': sections,
        'top_countries': top_countries,
        'top_entities': top_entities,
        'generated_at': now.isoformat(),
        'generation_ms': 0,
    }


def generate_and_save_daily_brief(use_llm: bool = True, hours: int = 24) -> DailyBrief:
    """Build snapshot, optionally synthesize Big Picture bullets via LLM, and persist DailyBrief."""
    start = time.monotonic()
    snapshot = build_daily_brief_snapshot(hours=hours)
    headline = snapshot['headline']
    bullets = snapshot['overview_bullets']

    all_items = [item for sec in snapshot['sections'] for item in sec['items']]
    if use_llm and all_items:
        try:
            lines = [
                f"[Cluster #{it['cluster_id']}] ({', '.join(it['topics'][:2]) or 'News'}, {it['sources_count']} sources) "
                f"{it['headline']}: {it['tldr']}"
                for it in all_items[:15]
            ]
            prompt = (
                f"Date: {snapshot['brief_date']}\n"
                f"Top Corroborated Stories:\n" + '\n'.join(lines)
            )
            gen = DailyBriefGenerator()
            out = gen.generate(prompt, DailyBriefOutput)
            if out and out.overview_bullets:
                headline = (out.headline or headline)[:300]
                bullets = [
                    {
                        'text': b.text.strip(),
                        'cluster_ids': [int(cid) for cid in (b.cluster_ids or [])],
                    }
                    for b in out.overview_bullets[:5]
                    if b.text and b.text.strip()
                ]
        except Exception as exc:
            logger.warning('DailyBriefGenerator failed, using deterministic fallback: %s', exc)

    duration_ms = int((time.monotonic() - start) * 1000)
    brief_date = timezone.now().date()
    obj, _ = DailyBrief.objects.update_or_create(
        brief_date=brief_date,
        edition='rolling_24h',
        defaults={
            'headline': headline,
            'overview_bullets': bullets,
            'sections': snapshot['sections'],
            'top_countries': snapshot['top_countries'],
            'top_entities': snapshot['top_entities'],
            'generation_ms': duration_ms,
        },
    )
    PipelineEvent.objects.create(
        stage='daily_brief',
        outcome='ok',
        duration_ms=duration_ms,
        detail=f'DailyBriefGenerator updated rolling_24h brief for {brief_date} ({len(all_items)} stories).',
    )
    return obj


def personalize_brief_payload(brief_data: dict, user=None, country_hint: str = '') -> dict:
    """Overlay balanced Global (55%) + Geo (25%) + Preference (20%) ranking without hiding global news."""
    profile = None
    downvoted_ids: set[int] = set()
    if user is not None and getattr(user, 'is_authenticated', False):
        profile = UserProfile.objects.filter(user=user).first()
        downvoted_ids = set(
            UserInteraction.objects.filter(
                user=user, interaction_type='downvote'
            ).values_list('article_id', flat=True)
        )

    user_country = ''
    if profile and profile.home_country:
        user_country = normalize_country_code(profile.home_country) or ''
    if not user_country and country_hint:
        user_country = normalize_country_code(country_hint) or ''

    followed = {t.lower() for t in (profile.followed_topics if profile else []) if t}
    excluded = {t.lower() for t in (profile.excluded_topics if profile else []) if t}

    filtered_sections = []
    candidates: list[dict] = []
    seen_ids: set[int] = set()
    for sec in brief_data.get('sections') or []:
        kept_items = []
        for item in sec.get('items') or []:
            aid = item.get('article_id')
            item_topics = {str(t).lower() for t in (item.get('topics') or [])}
            if aid in downvoted_ids or (excluded & item_topics):
                continue
            kept_items.append(item)
            if aid not in seen_ids:
                seen_ids.add(aid)
                candidates.append(item)
        if kept_items:
            filtered_sections.append({'topic': sec.get('topic'), 'items': kept_items})

    # Preload vectors only if user has an interest_vector
    vec_map: dict[int, np.ndarray] = {}
    user_vec = None
    if profile and profile.interest_vector is not None and candidates:
        user_vec = np.array(profile.interest_vector, dtype=np.float32)
        u_norm = float(np.linalg.norm(user_vec))
        if u_norm > 1e-6:
            user_vec = user_vec / u_norm
            for aid, emb in ArticleVector.objects.filter(
                article_id__in=[c['article_id'] for c in candidates]
            ).values_list('article_id', 'embedding'):
                if emb is not None:
                    v = np.array(emb, dtype=np.float32)
                    v_norm = float(np.linalg.norm(v))
                    if v_norm > 1e-6:
                        vec_map[aid] = v / v_norm

    max_imp = max((float(c.get('importance_score') or 0.0) for c in candidates), default=1.0) or 1.0
    scored_highlights = []
    for item in candidates:
        norm_imp = float(item.get('importance_score') or 0.0) / max_imp
        item_countries = {str(c).upper() for c in (item.get('countries') or [])}
        geo_boost = 1.0 if (user_country and user_country in item_countries) else 0.0

        item_topics = {str(t).lower() for t in (item.get('topics') or [])}
        topic_aff = 1.0 if (followed and (followed & item_topics)) else 0.0
        vec_aff = 0.5
        if user_vec is not None and item.get('article_id') in vec_map:
            cos = float(np.dot(user_vec, vec_map[item['article_id']]))
            vec_aff = max(0.0, min(1.0, (cos + 1.0) / 2.0))
        pref_aff = (0.6 * topic_aff + 0.4 * vec_aff) if (followed or user_vec is not None) else 0.0

        composite = round(0.55 * norm_imp + 0.25 * geo_boost + 0.20 * pref_aff, 4)
        reasons = []
        if norm_imp >= 0.7:
            reasons.append('Global Impact')
        if geo_boost > 0:
            reasons.append(f'Regional ({user_country})')
        if topic_aff > 0 or (user_vec is not None and vec_aff >= 0.6):
            reasons.append('For You')

        scored_highlights.append(
            {
                **item,
                'brief_score': composite,
                'relevance_reasons': reasons or ['Top Story'],
            }
        )

    scored_highlights.sort(key=lambda x: (-x['brief_score'], -x.get('sources_count', 0)))
    return {
        **brief_data,
        'user_country': user_country,
        'sections': filtered_sections,
        'personalized_highlights': scored_highlights[:6],
    }
