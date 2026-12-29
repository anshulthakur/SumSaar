const UMAMI_SCRIPT_URL = import.meta.env.VITE_UMAMI_SCRIPT_URL || '';
const UMAMI_WEBSITE_ID = import.meta.env.VITE_UMAMI_WEBSITE_ID || '';

export function isAnalyticsEnabled() {
  if (typeof window === 'undefined') return false;
  if (localStorage.getItem('umami.disabled') === '1') return false;
  return Boolean(UMAMI_SCRIPT_URL && UMAMI_WEBSITE_ID);
}

export function initUmami() {
  if (typeof document === 'undefined' || !isAnalyticsEnabled()) return false;
  if (document.querySelector('script[data-sumsaar-umami="1"]')) return true;

  const script = document.createElement('script');
  script.defer = true;
  script.src = UMAMI_SCRIPT_URL;
  script.setAttribute('data-website-id', UMAMI_WEBSITE_ID);
  script.setAttribute('data-auto-track', 'false');
  script.setAttribute('data-do-not-track', 'true');
  script.setAttribute('data-sumsaar-umami', '1');
  document.head.appendChild(script);
  return true;
}

export function trackPageView(url, title) {
  if (typeof window === 'undefined' || localStorage.getItem('umami.disabled') === '1') return;
  if (typeof window.umami?.track !== 'function') return;
  window.umami.track((props) => ({
    ...props,
    url: url || window.location.pathname,
    ...(title ? { title } : {}),
  }));
}

export function trackEvent(name, data = {}) {
  if (typeof window === 'undefined' || localStorage.getItem('umami.disabled') === '1') return;
  if (typeof window.umami?.track !== 'function') return;
  window.umami.track(name, data);
}
