import ipaddress
import logging
import socket
from urllib.parse import urljoin, urlparse
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
import requests

logger = logging.getLogger(__name__)

_USER_AGENT = 'Mozilla/5.0 (compatible; SumSaar/1.0)'
_MAX_BYTES = 2 * 1024 * 1024
_FEED_MIME_TYPES = {'application/rss+xml', 'application/atom+xml', 'application/xml', 'text/xml'}


def _validate_public_url(url: str) -> str:
    """Ensure URL is http(s) and does not resolve to private/loopback/link-local IPs (SSRF guard)."""
    cleaned = (url or '').strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc or not parsed.hostname:
        raise ValueError('URL must start with http:// or https:// and include a valid hostname.')

    host = parsed.hostname
    if host.lower() in ('localhost', 'localhost.localdomain'):
        raise ValueError('Localhost URLs are not permitted.')

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == 'https' else 80))
    except socket.gaierror as exc:
        raise ValueError(f'Could not resolve hostname: {host}') from exc

    for info in infos:
        ip_str = info[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
        ):
            raise ValueError(f'Private or non-routable IP addresses are not permitted ({ip_str}).')
    return cleaned


def _fetch_limited(url: str, timeout: int = 10) -> tuple[int, str, bytes]:
    """Fetch up to _MAX_BYTES with explicit timeout and return (status_code, content_type, body)."""
    resp = requests.get(
        url,
        headers={'User-Agent': _USER_AGENT, 'Accept': 'application/rss+xml, application/atom+xml, text/html, application/xhtml+xml, */*'},
        timeout=timeout,
        stream=True,
    )
    resp.raise_for_status()
    chunks = []
    total = 0
    for chunk in resp.iter_content(chunk_size=32768):
        if not chunk:
            continue
        chunks.append(chunk)
        total += len(chunk)
        if total >= _MAX_BYTES:
            break
    ctype = (resp.headers.get('Content-Type') or '').split(';')[0].strip().lower()
    return resp.status_code, ctype, b''.join(chunks)


def _strip_ns(tag: str) -> str:
    return tag.split('}', 1)[-1].lower() if '}' in tag else tag.lower()


def _parse_feed_xml(body: bytes) -> dict | None:
    """Parse RSS 2.0 or Atom XML bytes via stdlib ElementTree without extra dependencies."""
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return None

    root_tag = _strip_ns(root.tag)
    if root_tag == 'rss' or root_tag == 'rdf':
        channel = next((c for c in root if _strip_ns(c.tag) == 'channel'), root)
        title = ''
        items = []
        for child in channel:
            t = _strip_ns(child.tag)
            if t == 'title' and child.text:
                title = child.text.strip()
            elif t == 'item':
                items.append(child)
        if not items and root_tag != 'rss':
            return None
        lengths = []
        has_encoded = False
        sample_link = ''
        for item in items[:10]:
            text_len = 0
            for el in item:
                el_tag = _strip_ns(el.tag)
                if el_tag == 'encoded' and el.text:
                    has_encoded = True
                    text_len = max(text_len, len(BeautifulSoup(el.text, 'html.parser').get_text(' ', strip=True)))
                elif el_tag == 'description' and el.text:
                    text_len = max(text_len, len(BeautifulSoup(el.text, 'html.parser').get_text(' ', strip=True)))
                elif el_tag == 'link' and el.text and not sample_link:
                    sample_link = el.text.strip()
            lengths.append(text_len)
        avg_len = (sum(lengths) / len(lengths)) if lengths else 0
        content_mode = 'full' if (has_encoded or avg_len >= 900) else 'blurb'
        return {
            'title': title,
            'type': 'rss',
            'entry_count': len(items),
            'suggested_content_mode': content_mode,
            'sample_link': sample_link,
        }

    if root_tag == 'feed':
        title = ''
        entries = []
        for child in root:
            t = _strip_ns(child.tag)
            if t == 'title' and child.text:
                title = child.text.strip()
            elif t == 'entry':
                entries.append(child)
        lengths = []
        has_content = False
        sample_link = ''
        for entry in entries[:10]:
            text_len = 0
            for el in entry:
                el_tag = _strip_ns(el.tag)
                if el_tag == 'content' and el.text:
                    has_content = True
                    text_len = max(text_len, len(BeautifulSoup(el.text, 'html.parser').get_text(' ', strip=True)))
                elif el_tag == 'summary' and el.text:
                    text_len = max(text_len, len(BeautifulSoup(el.text, 'html.parser').get_text(' ', strip=True)))
                elif el_tag == 'link' and el.attrib.get('href') and not sample_link:
                    sample_link = el.attrib['href'].strip()
            lengths.append(text_len)
        avg_len = (sum(lengths) / len(lengths)) if lengths else 0
        content_mode = 'full' if (has_content or avg_len >= 900) else 'blurb'
        return {
            'title': title,
            'type': 'atom',
            'entry_count': len(entries),
            'suggested_content_mode': content_mode,
            'sample_link': sample_link,
        }

    return None


def _detect_render_mode(html: str) -> str:
    """Heuristically classify HTML as SSR vs JS SPA shell."""
    if not html:
        return 'auto'
    lower = html.lower()
    soup = BeautifulSoup(html, 'html.parser')
    for tag in soup(['script', 'style', 'noscript']):
        tag.decompose()
    text_len = len(soup.get_text(' ', strip=True))
    js_markers = ('enable javascript', 'id="root"', 'id="app"', '__next_data__', 'window.__nuxt__')
    if text_len < 300 and any(m in lower for m in js_markers):
        return 'js'
    if text_len >= 400:
        return 'ssr'
    return 'auto'


def discover_source(url: str) -> dict:
    """
    Probe a user-supplied URL for RSS/Atom feeds or web scraping suitability.
    Returns structured discovery metadata without mutating DB state.
    """
    try:
        clean_url = _validate_public_url(url)
    except ValueError as exc:
        return {
            'status': 'unreachable',
            'suggested_name': '',
            'discovered_feeds': [],
            'recommended_source_type': 'rss',
            'recommended_render_mode': 'auto',
            'detail': str(exc),
        }

    parsed = urlparse(clean_url)
    default_name = parsed.netloc

    try:
        _, ctype, body = _fetch_limited(clean_url, timeout=10)
    except Exception as exc:
        return {
            'status': 'unreachable',
            'suggested_name': default_name,
            'discovered_feeds': [],
            'recommended_source_type': 'rss',
            'recommended_render_mode': 'auto',
            'detail': f'Failed to fetch URL: {exc}',
        }

    # 1. Direct RSS/Atom feed check
    direct_feed = _parse_feed_xml(body)
    if direct_feed:
        feed_title = direct_feed['title'] or default_name
        return {
            'status': 'feeds_found',
            'suggested_name': feed_title,
            'discovered_feeds': [
                {
                    'url': clean_url,
                    'title': feed_title,
                    'type': direct_feed['type'],
                    'entry_count': direct_feed['entry_count'],
                    'suggested_content_mode': direct_feed['suggested_content_mode'],
                }
            ],
            'recommended_source_type': 'rss',
            'recommended_render_mode': 'auto',
            'detail': f"Direct {direct_feed['type'].upper()} feed detected ({direct_feed['entry_count']} entries).",
        }

    # 2. HTML page: inspect <title>, <link rel="alternate">, and SSR/JS signals
    html = body.decode('utf-8', errors='replace')
    soup = BeautifulSoup(html, 'html.parser')
    page_title = (soup.title.get_text(' ', strip=True) if soup.title else '') or default_name
    render_mode = _detect_render_mode(html)

    candidate_urls = []
    seen = set()
    for link in soup.find_all('link', rel=lambda v: v and 'alternate' in str(v).lower()):
        ltype = (link.get('type') or '').split(';')[0].strip().lower()
        href = (link.get('href') or '').strip()
        if href and ltype in _FEED_MIME_TYPES:
            abs_url = urljoin(clean_url, href)
            if abs_url not in seen:
                seen.add(abs_url)
                candidate_urls.append((abs_url, (link.get('title') or '').strip()))

    # Fallback common feed paths if <head> didn't declare any
    if not candidate_urls:
        base_root = f'{parsed.scheme}://{parsed.netloc}'
        for suffix in ('/feed', '/rss.xml', '/atom.xml'):
            abs_url = urljoin(base_root, suffix)
            if abs_url not in seen:
                seen.add(abs_url)
                candidate_urls.append((abs_url, ''))

    discovered = []
    for cand_url, link_title in candidate_urls[:6]:
        try:
            _validate_public_url(cand_url)
            _, _, feed_body = _fetch_limited(cand_url, timeout=6)
            parsed_feed = _parse_feed_xml(feed_body)
            if parsed_feed:
                discovered.append(
                    {
                        'url': cand_url,
                        'title': parsed_feed['title'] or link_title or cand_url,
                        'type': parsed_feed['type'],
                        'entry_count': parsed_feed['entry_count'],
                        'suggested_content_mode': parsed_feed['suggested_content_mode'],
                    }
                )
        except Exception:
            continue

    if discovered:
        return {
            'status': 'feeds_found',
            'suggested_name': page_title,
            'discovered_feeds': discovered,
            'recommended_source_type': 'rss',
            'recommended_render_mode': render_mode,
            'detail': f'Discovered {len(discovered)} RSS/Atom feed(s).',
        }

    return {
        'status': 'web_only',
        'suggested_name': page_title,
        'discovered_feeds': [],
        'recommended_source_type': 'web',
        'recommended_render_mode': render_mode,
        'detail': f'No RSS/Atom feeds discovered. Recommended Web mode ({render_mode.upper()}).',
    }
