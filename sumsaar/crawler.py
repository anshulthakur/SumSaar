import logging
import os
from typing import Tuple

from playwright.sync_api import sync_playwright
import trafilatura

logger = logging.getLogger(__name__)


def scrape_with_playwright(
    url: str,
    timeout_ms: int = 20000,
) -> Tuple[str, str]:
    """
    Fetch JS-rendered HTML via the remote Playwright container (or local fallback)
    with explicit navigation timeouts and guaranteed context/browser cleanup.
    Returns (raw_html, extracted_text).
    """
    ws_endpoint = os.getenv('PLAYWRIGHT_WS_ENDPOINT', 'ws://playwright:3000?ws=1')
    html = ''

    with sync_playwright() as p:
        if ws_endpoint:
            logger.info('Connecting to remote Playwright at %s', ws_endpoint)
            browser = p.chromium.connect(ws_endpoint, timeout=timeout_ms)
        else:
            browser = p.chromium.launch()

        context = None
        try:
            context = browser.new_context()
            page = context.new_page()
            page.set_default_timeout(timeout_ms)
            page.goto(url, wait_until='domcontentloaded', timeout=timeout_ms)
            html = page.content()
        finally:
            if context is not None:
                context.close()
            browser.close()

    extracted = trafilatura.extract(html) if html else ''
    return html, (extracted or '')
