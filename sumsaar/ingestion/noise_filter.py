import re

from sumsaar.runtime_config import get_runtime_config

DEFAULT_NOISE_PATTERNS = [
    'lottery result',
    'lottery results',
    'bumper lottery',
    'daily horoscope',
    'weekly horoscope',
    'monthly horoscope',
    'astrology prediction',
    'panchangam',
    'daily crossword',
    'sudoku puzzle',
    'sponsored post',
    'partner content',
    'affiliate link',
]


def _normalize_patterns(raw_patterns) -> list[str]:
    if isinstance(raw_patterns, str):
        parts = re.split(r'[\n,]+', raw_patterns)
        return [p.strip() for p in parts if p and p.strip()]
    if isinstance(raw_patterns, (list, tuple, set)):
        return [str(p).strip() for p in raw_patterns if str(p).strip()]
    return list(DEFAULT_NOISE_PATTERNS)


def is_noise_article(title: str, content: str) -> tuple[bool, str]:
    """Check title/lead text against configurable noise/non-news patterns."""
    enabled = get_runtime_config('ENABLE_NOISE_GATE', True)
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() not in ('0', 'false', 'no', 'off')
    if not enabled:
        return False, ''

    patterns = _normalize_patterns(
        get_runtime_config('NOISE_FILTER_PATTERNS', DEFAULT_NOISE_PATTERNS)
    )
    if not patterns:
        return False, ''

    haystack = f'{title or ""}\n{(content or "")[:1500]}'.lower()
    for pat in patterns:
        needle = pat.lower()
        if not needle:
            continue
        if re.search(rf'\b{re.escape(needle)}\b', haystack):
            return True, pat
    return False, ''
