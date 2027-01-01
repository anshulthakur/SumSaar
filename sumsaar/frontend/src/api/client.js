const API_BASE =
  import.meta.env.VITE_API_BASE_URL ||
  `http://${typeof window !== 'undefined' ? window.location.hostname : 'localhost'}:8010/api`;

let cachedCsrfToken = '';

function getCookie(name) {
  if (typeof document === 'undefined') return '';
  const match = document.cookie.match(new RegExp(`(^| )${name}=([^;]+)`));
  return match ? decodeURIComponent(match[2]) : '';
}

async function request(path, options = {}) {
  const method = (options.method || 'GET').toUpperCase();
  const headers = { 'Content-Type': 'application/json', ...(options.headers || {}) };
  if (method !== 'GET' && method !== 'HEAD') {
    const csrfToken = getCookie('csrftoken') || cachedCsrfToken;
    if (csrfToken) {
      headers['X-CSRFToken'] = csrfToken;
    }
  }
  const res = await fetch(`${API_BASE}${path}`, {
    credentials: 'include',
    ...options,
    headers,
  });
  if (!res.ok) {
    throw new Error(`API ${res.status}: ${res.statusText}`);
  }
  const data = await res.json();
  if (data && typeof data === 'object' && data.csrf_token) {
    cachedCsrfToken = data.csrf_token;
  }
  return data;
}

function toQuery(params = {}) {
  const qs = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && String(v).trim() !== '') {
      qs.set(k, String(v).trim());
    }
  });
  const str = qs.toString();
  return str ? `?${str}` : '';
}

export const api = {
  health: () => request('/health/'),
  getTopics: () => request('/topics/'),
  getDailyBrief: (params) => request(`/brief/${toQuery(params)}`),
  refreshDailyBrief: (priority = 'immediate') =>
    request('/brief/refresh/', { method: 'POST', body: JSON.stringify({ priority }) }),
  getCountryMapStats: () => request('/map/countries/'),
  getArticles: (params) => request(`/articles/${toQuery(params)}`),
  getArticle: (id) => request(`/articles/${id}/`),
  searchArticles: (q) => request(`/search/?q=${encodeURIComponent(q)}`),
  getRawArticles: (params) => request(`/raw-articles/${toQuery(params)}`),
  getRawArticle: (id) => request(`/raw-articles/${id}/`),
  reprocessRawArticle: (id, priority = 'immediate') =>
    request(`/raw-articles/${id}/reprocess/`, {
      method: 'POST',
      body: JSON.stringify({ priority }),
    }),
  getPipelineOverview: () => request('/pipeline/'),
  getSources: (params) => request(`/sources/${toQuery(params)}`),
  discoverSource: (url) =>
    request('/sources/discover/', { method: 'POST', body: JSON.stringify({ url }) }),
  createSource: (payload) =>
    request('/sources/', { method: 'POST', body: JSON.stringify(payload) }),
  updateSource: (id, payload) =>
    request(`/sources/${id}/`, { method: 'PATCH', body: JSON.stringify(payload) }),
  deleteSource: (id) => request(`/sources/${id}/`, { method: 'DELETE' }),
  fetchSource: (id) => request(`/sources/${id}/fetch/`, { method: 'POST' }),
  bulkSourceAction: (ids, action) =>
    request('/sources/bulk/', { method: 'POST', body: JSON.stringify({ ids, action }) }),
  getSourceEvents: (id, params) => request(`/sources/${id}/events/${toQuery(params)}`),
  getSourceArticles: (id, params) => request(`/sources/${id}/articles/${toQuery(params)}`),
  getEvents: (params) => request(`/events/${toQuery(params)}`),
  retryPipelineEvents: (payload) =>
    request('/events/retry/', { method: 'POST', body: JSON.stringify(payload) }),
  getKeywordAnalytics: (tf = '24h') =>
    request(`/analytics/keywords/?timeframe=${encodeURIComponent(tf)}`),
  getFeedbackAnalytics: (tf = '24h') =>
    request(`/analytics/feedback/?timeframe=${encodeURIComponent(tf)}`),
  flagArticleInaccuracy: (id, payload) =>
    request(`/articles/${id}/flag/`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  flagAction: (id, action) =>
    request(`/flags/${id}/${action}/`, { method: 'POST' }),
  getConfig: () => request('/config/'),
  saveConfig: (payload) =>
    request('/config/', { method: 'POST', body: JSON.stringify(payload) }),
  clusterAction: (clusterId, action, payload = null) =>
    request(`/clusters/${clusterId}/${action}/`, {
      method: 'POST',
      body: payload ? JSON.stringify(payload) : undefined,
    }),
  compactClusters: (priority = 'immediate') =>
    request('/clusters/compact/', { method: 'POST', body: JSON.stringify({ priority }) }),
  clusterItemOp: (clusterId, rawArticleId, operation) =>
    request(`/clusters/${clusterId}/items/`, {
      method: 'POST',
      body: JSON.stringify({ raw_article_id: rawArticleId, operation }),
    }),
  setClusterLeadImage: (clusterId, leadImage) =>
    request(`/clusters/${clusterId}/lead-image/`, {
      method: 'POST',
      body: JSON.stringify({ lead_image: leadImage }),
    }),
  splitCluster: (clusterId, urls) =>
    request(`/clusters/${clusterId}/split/`, {
      method: 'POST',
      body: JSON.stringify({ urls }),
    }),
  mergeCluster: (clusterId, sourceClusterId) =>
    request(`/clusters/${clusterId}/merge/`, {
      method: 'POST',
      body: JSON.stringify({ source_cluster_id: sourceClusterId }),
    }),
  authMe: () => request('/auth/me/'),
  authLogin: (username, password) =>
    request('/auth/login/', { method: 'POST', body: JSON.stringify({ username, password }) }),
  authLogout: () => request('/auth/logout/', { method: 'POST' }),
  getPreferences: () => request('/preferences/'),
  savePreferences: (payload) =>
    request('/preferences/', { method: 'PUT', body: JSON.stringify(payload) }),
  interactArticle: (articleId, interactionType) =>
    request(`/articles/${articleId}/interact/`, {
      method: 'POST',
      body: JSON.stringify({ interaction_type: interactionType }),
    }),
};
