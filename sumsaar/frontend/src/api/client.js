const API_BASE =
  import.meta.env.VITE_API_BASE_URL ||
  `http://${typeof window !== 'undefined' ? window.location.hostname : 'localhost'}:8010/api`;

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    throw new Error(`API ${res.status}: ${res.statusText}`);
  }
  return res.json();
}

export const api = {
  health: () => request('/health/'),
  getArticles: () => request('/articles/'),
  searchArticles: (q) => request(`/search/?q=${encodeURIComponent(q)}`),
  getRawArticle: (id) => request(`/raw-articles/${id}/`),
  getPipelineOverview: () => request('/pipeline/'),
  getSources: () => request('/sources/'),
  createSource: (payload) =>
    request('/sources/', { method: 'POST', body: JSON.stringify(payload) }),
  updateSource: (id, payload) =>
    request(`/sources/${id}/`, { method: 'PATCH', body: JSON.stringify(payload) }),
  fetchSource: (id) => request(`/sources/${id}/fetch/`, { method: 'POST' }),
  getEvents: () => request('/events/'),
  getKeywordAnalytics: (tf = '24h') =>
    request(`/analytics/keywords/?timeframe=${encodeURIComponent(tf)}`),
  getConfig: () => request('/config/'),
  saveConfig: (payload) =>
    request('/config/', { method: 'POST', body: JSON.stringify(payload) }),
  clusterAction: (clusterId, action) =>
    request(`/clusters/${clusterId}/${action}/`, { method: 'POST' }),
  clusterItemOp: (clusterId, rawArticleId, operation) =>
    request(`/clusters/${clusterId}/items/`, {
      method: 'POST',
      body: JSON.stringify({ raw_article_id: rawArticleId, operation }),
    }),
};
