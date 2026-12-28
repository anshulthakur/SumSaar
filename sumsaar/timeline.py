from datetime import datetime, timezone as dt_timezone
import re
from typing import List

from dateutil import parser as date_parser

_DATE_PATTERN = re.compile(
    r'\b(?:'
    r'\d{4}-\d{2}-\d{2}|'
    r'(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|'
    r'Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)'
    r'(?:\s+\d{1,2}(?:\s*[-–]\s*\d{1,2})?(?:,?\s+\d{4})?|\s+\d{4})|'
    r'(?:19|20)\d{2}'
    r')\b',
    re.IGNORECASE,
)

_JUNK_ENTITIES = (
    'article publication date',
    'publication date',
    'quick answer date',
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

        normalized.append(
            {
                'entity': entity,
                'value': value,
                'timestamp': ts,
                'source': str(item.get('source') or '').strip(),
                'conflict_resolved': bool(item.get('conflict_resolved', False)),
            }
        )

    normalized.sort(key=lambda f: _sort_key(f['timestamp']))
    return normalized


def split_dated_and_context_facts(facts: list) -> tuple[List[dict], List[dict]]:
    """Split normalized facts into (dated_timeline_events, undated_context_facts)."""
    dated = [f for f in (facts or []) if str(f.get('timestamp') or '').strip()]
    context = [f for f in (facts or []) if not str(f.get('timestamp') or '').strip()]
    return dated, context
