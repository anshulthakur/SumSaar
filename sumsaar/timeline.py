from datetime import datetime, timezone as dt_timezone
import re
from typing import List

from dateutil import parser as date_parser

_MONTHS_RE = (
    r'(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|'
    r'Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)'
)

_DATE_PATTERN = re.compile(
    r'\b(?:'
    r'\d{4}-\d{2}-\d{2}|'
    rf'\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS_RE}(?:,?\s+\d{{4}})?|'
    rf'{_MONTHS_RE}(?:\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s*[-–]\s*\d{{1,2}})?(?:,?\s+\d{{4}})?|\s+\d{{4}})|'
    r'(?:19|20)\d{2}'
    r')\b',
    re.IGNORECASE,
)

_JUNK_ENTITIES = (
    'article publication date',
    'publication date',
    'quick answer date',
)


_STOPWORDS = frozenset({
    'a', 'an', 'the', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'after',
    'into', 'from', 'and', 'or', 'by', 'as', 'was', 'were', 'is', 'are',
    'had', 'has', 'have', 'that', 'this', 'his', 'her', 'their', 'its',
    'following', 'connection', 'about',
})


def _fact_tokens(text: str) -> set[str]:
    cleaned = re.sub(r"'s\b", '', (text or '').lower())
    words = re.findall(r'[a-z0-9]+', cleaned)
    return {w for w in words if (w not in _STOPWORDS and (len(w) > 1 or w.isdigit()))}


def _is_near_duplicate(tokens_a: set[str], tokens_b: set[str]) -> bool:
    if not tokens_a or not tokens_b:
        return False
    inter = len(tokens_a & tokens_b)
    if inter == 0:
        return False
    union = len(tokens_a | tokens_b)
    min_len = min(len(tokens_a), len(tokens_b))
    return (inter / union) >= 0.72 or (inter >= 4 and (inter / min_len) >= 0.85)


def _fact_quality_score(fact: dict) -> tuple:
    src = fact.get('source') or ''
    return (
        1 if src.startswith('http') else 0,
        1 if src else 0,
        1 if fact.get('conflict_resolved') else 0,
        1 if fact.get('timestamp') else 0,
        len(fact.get('value') or ''),
    )


def _extract_date_str(text: str) -> str:
    match = _DATE_PATTERN.search(text or '')
    return match.group(0).strip() if match else ''


def _sort_key(ts: str) -> tuple:
    if not ts:
        return (1, datetime.max.replace(tzinfo=dt_timezone.utc))
    cleaned = re.sub(r'(\d{1,2})\s*[-–]\s*\d{1,2}', r'\1', ts)
    try:
        current_year = datetime.now(dt_timezone.utc).year
        dt = date_parser.parse(cleaned, fuzzy=True, default=datetime(current_year, 1, 1))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=dt_timezone.utc)
        return (0, dt.astimezone(dt_timezone.utc))
    except Exception:
        return (1, datetime.max.replace(tzinfo=dt_timezone.utc))


def normalize_facts_timeline(facts: list, default_date: str = '') -> List[dict]:
    """
    Filter out meta-date fluff, infer missing timestamps from fact text,
    and sort facts_timeline chronologically (oldest -> newest, undated last).
    """
    seen = set()
    normalized = []
    kept_tokens = []

    for item in facts or []:
        if not isinstance(item, dict):
            continue
        entity = str(item.get('entity') or '').strip()
        value = str(item.get('value') or '').strip()
        if not entity and not value:
            continue
        if entity.lower() in _JUNK_ENTITIES:
            continue

        ts = str(item.get('timestamp') or '').strip()
        if not ts:
            ts = _extract_date_str(value) or _extract_date_str(entity) or default_date

        # If value is only a bare date (e.g. "August 2024"), keep entity as the readable event
        if value and _DATE_PATTERN.fullmatch(value.strip(' .,')) and entity:
            value = entity

        key = (entity.lower(), value.lower())
        if key in seen:
            continue
        seen.add(key)

        candidate = {
            'entity': entity,
            'value': value,
            'timestamp': ts,
            'source': str(item.get('source') or '').strip(),
            'conflict_resolved': bool(item.get('conflict_resolved', False)),
        }
        cand_ent_tokens = _fact_tokens(entity)
        cand_val_tokens = _fact_tokens(value)

        dup_idx = None
        for idx, (kept_ent, kept_val) in enumerate(kept_tokens):
            same_or_overlapping_entity = (
                entity.lower() == normalized[idx]['entity'].lower()
                or bool(cand_ent_tokens & kept_ent)
            )
            val_inter = len(cand_val_tokens & kept_val)
            val_union = len(cand_val_tokens | kept_val)
            very_high_val_match = bool(val_union and (val_inter / val_union) >= 0.88)
            if very_high_val_match or (
                same_or_overlapping_entity and _is_near_duplicate(cand_val_tokens, kept_val)
            ):
                dup_idx = idx
                break

        if dup_idx is not None:
            if _fact_quality_score(candidate) > _fact_quality_score(normalized[dup_idx]):
                normalized[dup_idx] = candidate
                kept_tokens[dup_idx] = (cand_ent_tokens, cand_val_tokens)
            continue

        normalized.append(candidate)
        kept_tokens.append((cand_ent_tokens, cand_val_tokens))

    normalized.sort(key=lambda f: _sort_key(f['timestamp']))
    return normalized


def split_dated_and_context_facts(facts: list) -> tuple[List[dict], List[dict]]:
    """Split normalized facts into (dated_timeline_events, undated_context_facts)."""
    dated = [f for f in (facts or []) if str(f.get('timestamp') or '').strip()]
    context = [f for f in (facts or []) if not str(f.get('timestamp') or '').strip()]
    return dated, context
