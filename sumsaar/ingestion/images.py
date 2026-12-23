import re
from typing import Dict, List, Optional

from bs4 import BeautifulSoup
import numpy as np

from sumsaar.nlp import embed_text

JUNK_IMAGE_PATTERNS = re.compile(
    r'(logo|favicon|avatar|icon|sprite|pixel|1x1|placeholder|default[-_]?og|banner[-_]?ad)',
    re.IGNORECASE,
)

REPRESENTATIONAL_PATTERNS = re.compile(
    r'\b(file\s+photo|representational|illustrative|stock\s+(photo|image)|archive\s+(photo|image)|reuters\s+file)\b',
    re.IGNORECASE,
)


def _is_junk_url(url: str) -> bool:
    if not url or not url.startswith(('http://', 'https://')):
        return True
    return bool(JUNK_IMAGE_PATTERNS.search(url))


def extract_lead_image(html: str = '', entry: Optional[dict] = None) -> Dict:
    """
    Extract lead_image URL, caption, and representational flag from HTML or RSS entry.
    Runs deterministically with zero VRAM.
    """
    image_url = ''
    caption = ''

    if entry:
        for media in entry.get('media_content', []) or []:
            candidate = media.get('url', '')
            if not _is_junk_url(candidate):
                image_url = candidate
                break
        if not image_url:
            for enc in entry.get('enclosures', []) or []:
                if str(enc.get('type', '')).startswith('image/'):
                    candidate = enc.get('href', '') or enc.get('url', '')
                    if not _is_junk_url(candidate):
                        image_url = candidate
                        break

    if html and not image_url:
        soup = BeautifulSoup(html, 'html.parser')
        og_img = soup.find('meta', attrs={'property': 'og:image'})
        tw_img = soup.find('meta', attrs={'name': 'twitter:image'})
        for tag in (og_img, tw_img):
            if tag and tag.get('content') and not _is_junk_url(tag['content']):
                image_url = tag['content'].strip()
                break

        og_alt = soup.find('meta', attrs={'property': 'og:image:alt'})
        if og_alt and og_alt.get('content'):
            caption = og_alt['content'].strip()
        if not caption:
            fig = soup.find('figcaption')
            if fig:
                caption = fig.get_text(strip=True)[:300]

    is_repr = bool(REPRESENTATIONAL_PATTERNS.search(f'{caption} {image_url}'))
    return {
        'lead_image': image_url,
        'image_caption': caption,
        'is_representational': is_repr,
    }


def rank_cluster_images(headline: str, candidates: List[Dict]) -> Optional[Dict]:
    """
    Rank candidate images for a StoryCluster using CPU semantic caption-vs-headline
    similarity and penalizing representational/file photos.
    """
    valid = [c for c in candidates if c.get('lead_image')]
    if not valid:
        return None

    head_vec = np.array(embed_text(headline), dtype=np.float32)
    best = None
    best_score = -1.0

    for cand in valid:
        caption = cand.get('image_caption', '') or headline
        cap_vec = np.array(embed_text(caption), dtype=np.float32)
        denom = float(np.linalg.norm(head_vec) * np.linalg.norm(cap_vec)) or 1.0
        sim = float(np.dot(head_vec, cap_vec) / denom)
        penalty = 0.25 if cand.get('is_representational') else 0.0
        score = sim - penalty
        if score > best_score:
            best_score = score
            best = {**cand, 'relevance_score': round(score, 4)}

    return best
