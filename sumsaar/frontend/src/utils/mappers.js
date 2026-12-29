function stripMarkdown(text) {
  return (text || '')
    .replace(/^#{1,6}\s+/gm, '')
    .replace(/^[-*]\s+/gm, '')
    .replace(/^\d+\.\s+/gm, '')
    .replace(/\*\*(.+?)\*\*/g, '$1')
    .replace(/__(.+?)__/g, '$1')
    .replace(/\*(.+?)\*/g, '$1')
    .replace(/\s+/g, ' ')
    .trim();
}

function splitArticleBlocks(content) {
  const normalized = (content || '')
    .replace(/\r\n/g, '\n')
    .replace(/(^|\n)(#{1,6}\s+[^\n]+)\n(?!\n)/g, '$1$2\n\n');
  return normalized
    .split(/\n{2,}/)
    .map((b) => b.trim())
    .filter(Boolean);
}

function cleanWireBoilerplate(text, headline = '') {
  let cleaned = String(text || '').replace(/\s+/g, ' ').trim();
  const h = String(headline || '').replace(/\s+/g, ' ').trim();
  if (h && cleaned.toLowerCase().startsWith(h.toLowerCase())) {
    cleaned = cleaned.slice(h.length).replace(/^[\s\-–—:|]+/, '');
  }
  cleaned = cleaned
    .replace(
      /^(?:\s*[-–—|•]?\s*(?:(?:Edited|Written|Reported|Updated)\s+by\s*:?\s*[^\-–—|\n]{1,60}|(?:Published|Last\s+Updated|Updated)\s+On\s*:?\s*[A-Za-z]+\s+\d{1,2},?\s+\d{4}(?:\s*\|\s*[\d:]+\s*(?:IST|UTC|GMT|EST|PST)?)?)\s*)+/i,
      ''
    )
    .replace(/^[\s\-–—:|]+/, '');
  return cleaned;
}

function extractTldrAndBlocks(content, headline = '') {
  const blocks = splitArticleBlocks(content);
  if (blocks.length > 0) {
    const match = blocks[0].match(/^(?:#{1,6}\s+)?(?:\*\*)?tl;dr:?(?:\*\*)?\s*:?\s*(.+)$/is);
    if (match && match[1]) {
      const tldr = cleanWireBoilerplate(stripMarkdown(match[1]), headline);
      return { tldr, paragraphs: blocks.slice(1) };
    }
  }
  return { tldr: '', paragraphs: blocks };
}

export function mapArticle(a) {
  const sources = (a.source_details || a.sources || []).map((src, idx) => {
    if (typeof src === 'string') {
      return {
        id: idx + 1,
        raw_article_id: null,
        source_type: 'rss',
        outlet: src.split('/')[2] || 'Source',
        title: src,
        url: src,
        published_at: '',
        fetched_at: '',
        fetched_at_iso: '',
        l2_similarity: '—',
        ner_entities: [],
        cached_text: '',
      };
    }
    return {
      id: idx + 1,
      raw_article_id: src.raw_article_id,
      source_type: src.source_type || 'rss',
      outlet: (src.url || '').split('/')[2] || 'Source',
      title: src.title || src.url,
      url: src.url,
      published_at: src.published_at || '',
      fetched_at: src.fetched_at ? new Date(src.fetched_at).toLocaleString() : '',
      fetched_at_iso: src.fetched_at || '',
      l2_similarity: '—',
      ner_entities: src.ner_entities || a.cluster_entities || [],
      image: src.lead_image
        ? {
            url: src.lead_image,
            caption: src.image_caption || src.title,
            is_representational: src.is_representational,
          }
        : null,
      cached_text: '',
    };
  });
  const fallbackImgSrc =
    sources.find((s) => s.image?.url && !s.image.is_representational) ||
    sources.find((s) => s.image?.url);
  const leadImage = a.lead_image?.url
    ? a.lead_image
    : fallbackImgSrc
    ? {
        url: fallbackImgSrc.image.url,
        caption: fallbackImgSrc.image.caption,
        credit: fallbackImgSrc.outlet,
        is_representational: fallbackImgSrc.image.is_representational,
      }
    : null;

  const { tldr, paragraphs } = extractTldrAndBlocks(a.content || '', a.headline || '');
  const wordCount = (a.content || '').trim().split(/\s+/).filter(Boolean).length;
  const readMins = Math.max(1, Math.ceil(wordCount / 200));

  return {
    id: a.id,
    cluster_id: a.cluster_id,
    headline: a.headline,
    tldr,
    summary: tldr || stripMarkdown(a.content || '').slice(0, 180),
    topics: Array.isArray(a.topics) && a.topics.length > 0 ? a.topics : ['General'],
    lead_image: leadImage,
    status: a.status || 'developing',
    updated_at: new Date(a.updated_at).toLocaleString(),
    updated_iso: a.updated_at,
    read_time: `${readMins} min read`,
    likes: a.likes_count || 0,
    downvotes: a.downvotes_count || 0,
    liked: Boolean(a.liked),
    downvoted: Boolean(a.downvoted),
    bookmarked: Boolean(a.bookmarked),
    following: Boolean(a.followed),
    rrf_score: a.rrf_score || 0,
    paragraphs,
    facts_timeline: a.facts_timeline || [],
    related_stories: a.related_stories || null,
    sources,
  };
}
