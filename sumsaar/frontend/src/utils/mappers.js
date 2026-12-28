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

  const wordCount = (a.content || '').trim().split(/\s+/).filter(Boolean).length;
  const readMins = Math.max(1, Math.ceil(wordCount / 200));

  return {
    id: a.id,
    cluster_id: a.cluster_id,
    headline: a.headline,
    summary: (a.content || '').slice(0, 180),
    topics: Array.isArray(a.topics) && a.topics.length > 0 ? a.topics : ['General'],
    lead_image: leadImage,
    status: a.status || 'developing',
    updated_at: new Date(a.updated_at).toLocaleString(),
    updated_iso: a.updated_at,
    read_time: `${readMins} min read`,
    likes: a.likes_count || 0,
    liked: Boolean(a.liked),
    bookmarked: Boolean(a.bookmarked),
    following: Boolean(a.followed),
    rrf_score: a.rrf_score || 0,
    paragraphs: (a.content || '').split('\n\n').filter(Boolean),
    facts_timeline: a.facts_timeline || [],
    related_stories: a.related_stories || null,
    sources,
  };
}
