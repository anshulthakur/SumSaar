import logging
import os
import threading
from typing import Tuple

from playwright.sync_api import sync_playwright
import trafilatura

logger = logging.getLogger(__name__)

_thread_state = threading.local()
_BLOCKED_RESOURCE_TYPES = frozenset({'image', 'media', 'font', 'stylesheet'})


def _resolve_ws_endpoint() -> str:
    explicit = os.getenv('PLAYWRIGHT_WS_ENDPOINT')
    if explicit is not None:
        return explicit
    crawler_url = os.getenv('CRAWLER_URL', 'http://playwright:3000').rstrip('/')
    if not crawler_url:
        return ''
    ws_url = crawler_url.replace('https://', 'wss://').replace('http://', 'ws://')
    return ws_url if '?' in ws_url else f'{ws_url}?ws=1'


def _get_browser(timeout_ms: int):
    """Return a thread-local Playwright browser connection, reconnecting if needed."""
    ws_endpoint = _resolve_ws_endpoint()
    browser = getattr(_thread_state, 'browser', None)
    if browser is not None:
        try:
            if browser.is_connected():
                return browser
        except Exception:
            pass
        _reset_browser()

    pw = sync_playwright().start()
    try:
        if ws_endpoint:
            logger.info('Connecting to remote Playwright at %s', ws_endpoint)
            browser = pw.chromium.connect(ws_endpoint, timeout=timeout_ms)
        else:
            browser = pw.chromium.launch()
    except Exception:
        pw.stop()
        raise

    _thread_state.pw = pw
    _thread_state.browser = browser
    return browser


def _reset_browser() -> None:
    browser = getattr(_thread_state, 'browser', None)
    pw = getattr(_thread_state, 'pw', None)
    _thread_state.browser = None
    _thread_state.pw = None
    try:
        if browser is not None:
            browser.close()
    except Exception:
        pass
    try:
        if pw is not None:
            pw.stop()
    except Exception:
        pass


def scrape_with_playwright(
    url: str,
    timeout_ms: int = 20000,
) -> Tuple[str, str]:
    """
    Fetch JS-rendered HTML via a reused remote Playwright browser (or local fallback)
    while blocking heavy non-HTML assets. Returns (raw_html, extracted_text).
    """
    html = ''
    for attempt in range(2):
        context = None
        try:
            browser = _get_browser(timeout_ms)
            context = browser.new_context()
            page = context.new_page()
            page.set_default_timeout(timeout_ms)
            page.route(
                '**/*',
                lambda route: (
                    route.abort()
                    if route.request.resource_type in _BLOCKED_RESOURCE_TYPES
                    else route.continue_()
                ),
            )
            page.goto(url, wait_until='domcontentloaded', timeout=timeout_ms)
            html = page.content()
            break
        except Exception:
            _reset_browser()
            if attempt == 1:
                raise
        finally:
            if context is not None:
                try:
                    context.close()
                except Exception:
                    pass

    extracted = trafilatura.extract(html) if html else ''
    return html, (extracted or '')
