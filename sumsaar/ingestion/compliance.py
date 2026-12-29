import logging
import os
import re
import time
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

logger = logging.getLogger(__name__)

_ROBOTS_CACHE: dict[tuple[str, str], tuple[float, RobotFileParser | None]] = {}
_ROBOTS_TTL_SECONDS = 3600

_NOAI_RE = re.compile(r'\b(noai|noimageai)\b', re.IGNORECASE)
_META_ROBOTS_RE = re.compile(
    r'<meta\b[^>]*name=["\']?(?:robots|googlebot|bingbot)["\']?[^>]*content=["\']([^"\']*)["\']',
    re.IGNORECASE,
)


def get_bot_name() -> str:
    return (os.environ.get('BOT_NAME') or 'narada-bot').strip()


def get_site_domain() -> str:
    return (os.environ.get('SITE_DOMAIN') or 'sumsaar.com').strip()


def get_bot_user_agent() -> str:
    return f'{get_bot_name()}/1.0 (+https://{get_site_domain()}/bot)'


def is_url_allowed_by_robots(url: str, user_agent: str | None = None) -> bool:
    """Check cached robots.txt rules for url; fails open if robots.txt is unreachable."""
    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        return True
    key = (parsed.scheme, parsed.netloc.lower())
    now = time.monotonic()
    cached = _ROBOTS_CACHE.get(key)
    if cached and (now - cached[0]) < _ROBOTS_TTL_SECONDS:
        rp = cached[1]
    else:
        robots_url = f'{parsed.scheme}://{parsed.netloc}/robots.txt'
        rp = None
        try:
            resp = requests.get(
                robots_url,
                headers={'User-Agent': user_agent or get_bot_user_agent()},
                timeout=5,
            )
            if resp.status_code == 200 and resp.text:
                rp = RobotFileParser()
                rp.parse(resp.text.splitlines())
        except Exception as exc:
            logger.debug('robots.txt check skipped for %s: %s', robots_url, exc)
        _ROBOTS_CACHE[key] = (now, rp)

    if rp is None:
        return True
    return rp.can_fetch(user_agent or get_bot_name(), url)


def has_noai_directive(html: str = '', headers: dict | None = None) -> bool:
    """Return True if HTTP headers or HTML meta tags declare noai/noimageai."""
    if headers:
        for k, v in headers.items():
            if k.lower() == 'x-robots-tag' and _NOAI_RE.search(str(v)):
                return True
    if html:
        for match in _META_ROBOTS_RE.finditer(html[:32768]):
            if _NOAI_RE.search(match.group(1)):
                return True
    return False
