import { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react';
import { Alert, Button, Card, Container, Spinner } from 'react-bootstrap';
import { api } from './api/client';
import NavbarBar from './components/NavbarBar';
import ReaderFeed from './components/ReaderFeed';
import { LoginModal, PreferencesModal } from './components/ReaderModals';
import SiteFooter from './components/SiteFooter';
import { ALL_TOPICS } from './constants/topics';
import { initUmami, trackEvent, trackPageView } from './utils/analytics';
import { mapArticle } from './utils/mappers';

const ArticleDetail = lazy(() => import('./components/ArticleDetail'));
const CompliancePage = lazy(() => import('./components/CompliancePage'));
const DailyBriefPage = lazy(() => import('./components/DailyBriefPage'));
const OpsConsole = lazy(() => import('./components/OpsConsole'));
const ProfilePage = lazy(() => import('./components/ProfilePage'));
const WorldMapExplorer = lazy(() => import('./components/WorldMapExplorer'));

const VALID_PAGE_SIZES = [4, 8, 12, 24, 40];
const VALID_TIMELINE_PAGE_SIZES = [5, 10, 20, 50];

function readPageSizeCookie() {
  if (typeof document === 'undefined') return 8;
  const match = document.cookie.match(/(?:^| )sumsaar_page_size=(\d+)/);
  const parsed = match ? Number(match[1]) : 8;
  return VALID_PAGE_SIZES.includes(parsed) ? parsed : 8;
}

function writePageSizeCookie(size) {
  if (typeof document === 'undefined') return;
  document.cookie = `sumsaar_page_size=${size}; path=/; max-age=31536000; SameSite=Lax`;
}

function readHomeCountryCookie() {
  if (typeof document === 'undefined') return '';
  const match = document.cookie.match(/(?:^| )sumsaar_home_country=([A-Za-z]{2})/);
  return match ? match[1].toUpperCase() : '';
}

function writeHomeCountryCookie(code) {
  if (typeof document === 'undefined') return;
  if (!code) {
    document.cookie = 'sumsaar_home_country=; path=/; max-age=0; SameSite=Lax';
  } else {
    document.cookie = `sumsaar_home_country=${code.toUpperCase()}; path=/; max-age=31536000; SameSite=Lax`;
  }
}

export function parseRoute(pathname, search = '') {
  const [cleanPath, inlineSearch] = String(pathname || '/').split('?');
  const params = new URLSearchParams(search || (inlineSearch ? `?${inlineSearch}` : ''));
  const parsedPage = Number(params.get('page'));
  const page = Number.isFinite(parsedPage) && parsedPage >= 1 ? Math.floor(parsedPage) : 1;
  const parts = cleanPath.replace(/^\/+|\/+$/g, '').split('/').filter(Boolean);
  if (parts[0] === 'articles' && parts[1]) {
    return { mode: 'reader', storyId: Number(parts[1]) || null, opsTab: 'overview', feedMode: 'all', page: 1 };
  }
  if (parts[0] === 'for-you') {
    return { mode: 'reader', storyId: null, opsTab: 'overview', feedMode: 'following', page };
  }
  if (parts[0] === 'ops') {
    return { mode: 'ops', storyId: null, opsTab: parts[1] || 'overview', feedMode: 'all', page: 1 };
  }
  if (parts[0] === 'profile') {
    return { mode: 'profile', storyId: null, opsTab: 'overview', feedMode: 'all', page: 1 };
  }
  if (parts[0] === 'map') {
    return { mode: 'map', storyId: null, opsTab: 'overview', feedMode: 'all', page: 1 };
  }
  if (parts[0] === 'brief') {
    return { mode: 'brief', storyId: null, opsTab: 'overview', feedMode: 'all', page: 1 };
  }
  if (['about', 'publishers', 'terms', 'privacy'].includes(parts[0])) {
    return { mode: parts[0], storyId: null, opsTab: 'overview', feedMode: 'all', page: 1 };
  }
  if (parts[0] === 'bot') {
    return { mode: 'publishers', storyId: null, opsTab: 'overview', feedMode: 'all', page: 1 };
  }
  return { mode: 'reader', storyId: null, opsTab: 'overview', feedMode: 'all', page };
}

export default function App() {
  const initialRoute = parseRoute(
    typeof window !== 'undefined' ? window.location.pathname : '/',
    typeof window !== 'undefined' ? window.location.search : ''
  );
  const [theme, setTheme] = useState(
    () => (typeof window !== 'undefined' && localStorage.getItem('sumsaar-theme')) || 'light'
  );
  const [activeMode, setActiveMode] = useState(initialRoute.mode);
  const [opsTab, setOpsTab] = useState(initialRoute.opsTab);
  const [stories, setStories] = useState([]);
  const [feeds, setFeeds] = useState([]);
  const [unclustered, setUnclustered] = useState([]);
  const [initialLoading, setInitialLoading] = useState(true);
  const [appError, setAppError] = useState(null);
  const [selectedStoryId, setSelectedStoryId] = useState(initialRoute.storyId);

  const [selectedTopic, setSelectedTopic] = useState('All');
  const [statusFilter, setStatusFilter] = useState('all');
  const [feedMode, setFeedMode] = useState(initialRoute.feedMode || 'all');
  const [searchQuery, setSearchQuery] = useState('');

  const [followedTopics, setFollowedTopics] = useState(['AI & Tech', 'Infrastructure']);
  const [excludedTopics, setExcludedTopics] = useState([]);
  const [suggestedMutedTopics, setSuggestedMutedTopics] = useState([]);
  const [dismissedMutedTopics, setDismissedMutedTopics] = useState([]);
  const [prefsVersion, setPrefsVersion] = useState(0);
  const [showPrefs, setShowPrefs] = useState(false);
  const [topTopicsCount, setTopTopicsCount] = useState(12);
  const [pageSize, setPageSize] = useState(readPageSizeCookie);
  const [timelinePageSize, setTimelinePageSize] = useState(() => {
    if (typeof window === 'undefined') return 10;
    const saved = Number(localStorage.getItem('sumsaar-timeline-page-size'));
    return VALID_TIMELINE_PAGE_SIZES.includes(saved) ? saved : 10;
  });
  const [serverPage, setServerPage] = useState(initialRoute.page || 1);
  const [serverTotalCount, setServerTotalCount] = useState(0);
  const [apiConnected, setApiConnected] = useState(false);
  const [searchResults, setSearchResults] = useState(null);
  const [topicResults, setTopicResults] = useState(null);
  const [sortOrder, setSortOrder] = useState('last_modified');
  const [wireMode, setWireMode] = useState('multi');
  const [homeCountry, setHomeCountry] = useState(readHomeCountryCookie);
  const [dailyBrief, setDailyBrief] = useState(null);
  const [briefLoading, setBriefLoading] = useState(false);
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');
  const [serverTopics, setServerTopics] = useState([]);
  const [serverBookmarks, setServerBookmarks] = useState(null);
  const [fetchedStory, setFetchedStory] = useState(null);
  const [user, setUser] = useState(null);
  const [showLogin, setShowLogin] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    document.documentElement.setAttribute('data-bs-theme', theme);
    localStorage.setItem('sumsaar-theme', theme);
  }, [theme]);

  useEffect(() => {
    initUmami();
  }, []);

  useEffect(() => {
    trackPageView(typeof window !== 'undefined' ? window.location.pathname : '/');
    if (selectedStoryId) {
      trackEvent('article_open', { article_id: selectedStoryId });
    }
  }, [activeMode, selectedStoryId]);

  const handleServerPageChange = (nextPage, replace = false) => {
    const validPage = Math.max(1, Number(nextPage) || 1);
    setServerPage(validPage);
    if (typeof window !== 'undefined') {
      const url = new URL(window.location.href);
      if (validPage > 1) url.searchParams.set('page', String(validPage));
      else url.searchParams.delete('page');
      const target = `${url.pathname}${url.search}`;
      if (`${window.location.pathname}${window.location.search}` !== target) {
        window.history[replace ? 'replaceState' : 'pushState']({}, '', target);
      }
    }
  };

  const navigate = useCallback((path) => {
    if (`${window.location.pathname}${window.location.search}` !== path) {
      window.history.pushState({}, '', path);
    }
    const next = parseRoute(path);
    setActiveMode(next.mode);
    setSelectedStoryId(next.storyId);
    setOpsTab(next.opsTab);
    setServerPage(next.page || 1);
    if (next.mode === 'reader' && !next.storyId) {
      setFeedMode(next.feedMode || 'all');
    }
  }, []);

  useEffect(() => {
    const onPopState = () => {
      const next = parseRoute(window.location.pathname, window.location.search);
      setActiveMode(next.mode);
      setSelectedStoryId(next.storyId);
      setOpsTab(next.opsTab);
      setServerPage(next.page || 1);
      if (next.mode === 'reader' && !next.storyId) {
        setFeedMode(next.feedMode || 'all');
      }
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const mapFeed = (s) => ({
    id: s.id,
    name: s.name,
    source_type: s.source_type,
    url: s.url,
    status: s.is_blacklisted ? 'blacklisted' : s.is_active ? 'active' : 'paused',
    health: s.health || (s.is_blacklisted ? 'failing' : 'healthy'),
    last_fetch: s.last_watermark ? new Date(s.last_watermark).toLocaleString() : 'Never',
    last_watermark_iso: s.last_watermark || '',
    avg_latency_ms: s.avg_latency_ms || 0,
    items_24h: s.stage_counts?.staged_ok || 0,
    failures: s.stage_counts?.fetch_err || 0,
    rate_limit_rpm: s.rate_limit_rpm || 30,
    config: s.config || {},
    stage_counts: s.stage_counts || { fetch_ok: 0, fetch_err: 0, staged_ok: 0, extract_drop: 0, dup_drop: 0, playwright_fallback: 0, clustered: 0, llm_err: 0 },
    error_breakdown: s.error_breakdown || [],
    last_error: null,
    recent_events: [],
  });

  const applyUserPrefs = (prefs) => {
    if (!prefs) return;
    setFollowedTopics(prefs.followed_topics || []);
    setExcludedTopics(prefs.excluded_topics || []);
    setSuggestedMutedTopics(prefs.suggested_muted_topics || []);
    setDismissedMutedTopics(prefs.ui_preferences?.dismissed_muted_topics || []);
    if (prefs.home_country) {
      setHomeCountry(prefs.home_country);
      writeHomeCountryCookie(prefs.home_country);
    }
    if (prefs.page_size && VALID_PAGE_SIZES.includes(Number(prefs.page_size))) {
      const ps = Number(prefs.page_size);
      setPageSize(ps);
      writePageSizeCookie(ps);
    }
    const tps = Number(prefs.ui_preferences?.timeline_page_size);
    if (VALID_TIMELINE_PAGE_SIZES.includes(tps)) {
      setTimelinePageSize(tps);
      if (typeof window !== 'undefined') localStorage.setItem('sumsaar-timeline-page-size', String(tps));
    }
    if (prefs.default_sort) setSortOrder(prefs.default_sort);
    if (prefs.theme === 'light' || prefs.theme === 'dark') setTheme(prefs.theme);
  };

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        await api.health();
        if (!active) return;
        setApiConnected(true);
        const [articlesRes, authRes, cfgRes, topicsRes] = await Promise.all([
          api.getArticles({ page: initialRoute.page || 1, page_size: pageSize, wire_mode: wireMode }),
          api.authMe().catch(() => null),
          api.getConfig().catch(() => null),
          api.getTopics().catch(() => ({ results: [] })),
        ]);
        const [sourcesRes, rawRes] = authRes?.is_staff
          ? await Promise.all([
              api.getSources({ page_size: 100 }).catch(() => []),
              api.getRawArticles({ page_size: 50 }).catch(() => ({ results: [] })),
            ])
          : [[], { results: [] }];
        if (!active) return;
        if (Array.isArray(topicsRes?.results) && topicsRes.results.length > 0) {
          setServerTopics(topicsRes.results);
        }
        const cfgMap = Object.fromEntries((cfgRes?.configs || []).map((c) => [c.key, c.value]));
        if (cfgMap.TOP_N_TOPICS !== undefined) {
          setTopTopicsCount(Math.max(1, Number(cfgMap.TOP_N_TOPICS) || 12));
        }
        if (authRes?.authenticated) {
          setUser(authRes);
          api.getPreferences().then((prefs) => active && applyUserPrefs(prefs)).catch(() => {});
          api
            .getArticles({ bookmarked_only: 1, page_size: 50 })
            .then((bmRes) => {
              if (active) {
                const list = Array.isArray(bmRes) ? bmRes : bmRes?.results || [];
                setServerBookmarks(list.map(mapArticle));
              }
            })
            .catch(() => {});
        }
        const articlesList = Array.isArray(articlesRes) ? articlesRes : articlesRes?.results || [];
        setServerTotalCount(
          Array.isArray(articlesRes) ? articlesList.length : articlesRes?.count || articlesList.length
        );
        if (Array.isArray(articlesList)) {
          setStories(articlesList.map(mapArticle));
        }
        const sourcesList = Array.isArray(sourcesRes) ? sourcesRes : sourcesRes?.results || [];
        if (Array.isArray(sourcesList)) {
          setFeeds(sourcesList.map(mapFeed));
        }
        const rawList = Array.isArray(rawRes) ? rawRes : rawRes?.results || [];
        if (Array.isArray(rawList)) {
          setUnclustered(
            rawList.map((r) => ({
              id: r.id,
              raw_article_id: r.id,
              source_type: r.source_type || 'rss',
              outlet: r.url?.split('/')[2] || 'Source',
              title: r.title || r.url,
              url: r.url,
              published_at: new Date(r.fetched_at).toLocaleString(),
              fetched_at: new Date(r.fetched_at).toLocaleString(),
              l2_similarity: 0,
              ner_entities: [],
              cached_text: '',
            }))
          );
        }
      } catch {
        if (active) {
          setApiConnected(false);
          setAppError('Unable to connect to the SumSaar backend API.');
        }
      } finally {
        if (active) setInitialLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const q = searchQuery.trim();
    if (!apiConnected || !q) {
      setSearchResults(null);
      return;
    }
    let active = true;
    const timer = setTimeout(() => {
      api
        .searchArticles(q)
        .then((res) => {
          if (active && Array.isArray(res?.results)) {
            setSearchResults(res.results.map(mapArticle));
          }
        })
        .catch(() => {});
    }, 300);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [searchQuery, apiConnected]);

  useEffect(() => {
    if (!apiConnected) return;
    let active = true;
    setBriefLoading(true);
    api
      .getDailyBrief(homeCountry ? { country: homeCountry } : undefined)
      .then((res) => {
        if (active) setDailyBrief(res);
      })
      .catch(() => {})
      .finally(() => {
        if (active) setBriefLoading(false);
      });
    return () => {
      active = false;
    };
  }, [apiConnected, user, homeCountry, followedTopics, excludedTopics]);

  useEffect(() => {
    if (!apiConnected) return;
    if (
      selectedTopic === 'All' &&
      statusFilter === 'all' &&
      sortOrder === 'last_modified' &&
      wireMode === 'multi' &&
      feedMode !== 'following' &&
      excludedTopics.length === 0 &&
      !dateFrom &&
      !dateTo &&
      serverPage === 1
    ) {
      setTopicResults(null);
      return;
    }
    let active = true;
    const params = { sort: sortOrder, page: serverPage, page_size: pageSize };
    if (selectedTopic !== 'All') {
      params.topic = selectedTopic;
    }
    if (statusFilter !== 'all') {
      params.status = statusFilter;
    }
    if (wireMode !== 'all') {
      params.wire_mode = wireMode;
    }
    if (dateFrom) {
      params.date_from = dateFrom;
    }
    if (dateTo) {
      params.date_to = dateTo;
    }
    if (feedMode === 'following') {
      if (followedTopics.length > 0) {
        params.topics = followedTopics.join(',');
      }
      params.followed_only = '1';
    }
    api
      .getArticles(params)
      .then((res) => {
        if (!active) return;
        const list = Array.isArray(res) ? res : res?.results || [];
        setServerTotalCount(Array.isArray(res) ? list.length : res?.count || list.length);
        setTopicResults(list.map(mapArticle));
      })
      .catch(() => {
        if (active) {
          setTopicResults(null);
          setAppError('Failed to fetch filtered stories from server.');
        }
      });
    return () => {
      active = false;
    };
  }, [selectedTopic, statusFilter, sortOrder, wireMode, feedMode, followedTopics, excludedTopics, prefsVersion, dateFrom, dateTo, serverPage, pageSize, apiConnected]);

  const toggleTheme = () => {
    const next = theme === 'dark' ? 'light' : 'dark';
    setTheme(next);
    if (apiConnected && user?.authenticated) {
      api.savePreferences({ theme: next }).catch(() => setAppError('Failed to sync theme preference.'));
    }
  };

  const handleSortOrderChange = (nextSort) => {
    setSortOrder(nextSort);
    setServerPage(1);
    if (apiConnected && user?.authenticated) {
      api
        .savePreferences({ default_sort: nextSort })
        .catch(() => setAppError('Failed to sync sort preference.'));
    }
  };

  const updateStoryInState = useCallback((id, updater) => {
    setStories((prev) => prev.map((s) => (s.id === id ? updater(s) : s)));
    setTopicResults((prev) => (prev ? prev.map((s) => (s.id === id ? updater(s) : s)) : prev));
    setSearchResults((prev) => (prev ? prev.map((s) => (s.id === id ? updater(s) : s)) : prev));
    setFetchedStory((prev) => (prev && prev.id === id ? updater(prev) : prev));
  }, []);

  const isSignedIn = Boolean(user && (user.authenticated || user.username));
  const storiesRef = useRef([]);
  storiesRef.current = [...stories, ...(topicResults || []), ...(searchResults || [])];

  const handleSelectStory = useCallback(
    (story) => navigate(`/articles/${typeof story === 'object' ? story.id : story}`),
    [navigate]
  );

  const handleToggleLike = useCallback(
    (id) => {
      const prev = storiesRef.current.find((s) => s.id === id);
      updateStoryInState(id, (s) => {
        const nextLiked = !s.liked;
        return {
          ...s,
          liked: nextLiked,
          likes: nextLiked ? (s.likes || 0) + 1 : Math.max(0, (s.likes || 1) - 1),
          downvoted: nextLiked ? false : s.downvoted,
          downvotes:
            nextLiked && s.downvoted ? Math.max(0, (s.downvotes || 1) - 1) : s.downvotes || 0,
        };
      });
      if (apiConnected && isSignedIn) {
        api.interactArticle(id, 'like').catch(() => {
          if (prev) updateStoryInState(id, () => prev);
          setAppError('Failed to update like.');
        });
      }
    },
    [apiConnected, isSignedIn, updateStoryInState]
  );

  const handleToggleDownvote = useCallback(
    (id) => {
      const prev = storiesRef.current.find((s) => s.id === id);
      updateStoryInState(id, (s) => {
        const nextDown = !s.downvoted;
        return {
          ...s,
          downvoted: nextDown,
          downvotes: nextDown ? (s.downvotes || 0) + 1 : Math.max(0, (s.downvotes || 1) - 1),
          liked: nextDown ? false : s.liked,
          likes: nextDown && s.liked ? Math.max(0, (s.likes || 1) - 1) : s.likes || 0,
        };
      });
      if (apiConnected && isSignedIn) {
        api.interactArticle(id, 'downvote').catch(() => {
          if (prev) updateStoryInState(id, () => prev);
          setAppError('Failed to update downvote.');
        });
      }
    },
    [apiConnected, isSignedIn, updateStoryInState]
  );

  const handleToggleBookmark = useCallback(
    (id) => {
      updateStoryInState(id, (s) => ({ ...s, bookmarked: !s.bookmarked }));
      if (apiConnected && isSignedIn) {
        api.interactArticle(id, 'bookmark').catch(() => {
          updateStoryInState(id, (s) => ({ ...s, bookmarked: !s.bookmarked }));
          setAppError('Failed to update bookmark.');
        });
      }
    },
    [apiConnected, isSignedIn, updateStoryInState]
  );

  const handleToggleFollowStory = useCallback(
    (id) => {
      updateStoryInState(id, (s) => ({ ...s, following: !s.following }));
      if (apiConnected && isSignedIn) {
        api.interactArticle(id, 'follow').catch(() => {
          updateStoryInState(id, (s) => ({ ...s, following: !s.following }));
          setAppError('Failed to update story follow.');
        });
      }
    },
    [apiConnected, isSignedIn, updateStoryInState]
  );

  const handleToggleFeedStatus = (feedId, newStatus) => {
    setFeeds((prev) => prev.map((f) => (f.id === feedId ? { ...f, status: newStatus } : f)));
  };

  const handleTriggerFeedFetch = (feedId) => {
    setFeeds((prev) =>
      prev.map((f) => (f.id === feedId ? { ...f, last_fetch: 'Just now' } : f))
    );
  };

  const handleUpdateClusterStatus = (clusterId, newStatus) => {
    setStories((prev) =>
      prev.map((s) => (s.cluster_id === clusterId ? { ...s, status: newStatus } : s))
    );
  };

  const handleAddSource = async (newFeed) => {
    if (apiConnected) {
      const created = await api.createSource(newFeed);
      setFeeds((prev) => [mapFeed(created), ...prev]);
      return;
    }
    setFeeds((prev) => [
      {
        id: Date.now(),
        ...newFeed,
        status: 'active',
        health: 'healthy',
        last_fetch: 'Never',
        avg_latency_ms: 0,
        items_24h: 0,
        failures: 0,
        stage_counts: { fetch_ok: 0, fetch_err: 0, staged_ok: 0, extract_drop: 0, dup_drop: 0, playwright_fallback: 0, clustered: 0, llm_err: 0 },
        error_breakdown: [],
        last_error: null,
        recent_events: [],
      },
      ...prev,
    ]);
  };

  const handleEditSource = (feedId, updated) => {
    setFeeds((prev) => prev.map((f) => (f.id === feedId ? { ...f, ...updated } : f)));
  };

  const handleDeleteSource = (feedId) => {
    setFeeds((prev) => prev.filter((f) => f.id !== feedId));
  };

  const handleAddArticleToCluster = (clusterId, rawArticle) => {
    setStories((prev) =>
      prev.map((s) =>
        s.cluster_id === clusterId
          ? {
              ...s,
              sources: [
                ...s.sources,
                { ...rawArticle, id: s.sources.length + 1 },
              ],
            }
          : s
      )
    );
    setUnclustered((prev) => prev.filter((item) => item.raw_article_id !== rawArticle.raw_article_id));
  };

  const handleRemoveArticleFromCluster = (clusterId, rawArticleId) => {
    let removedItem = null;
    setStories((prev) =>
      prev.map((s) => {
        if (s.cluster_id !== clusterId) return s;
        const target = s.sources.find((src) => src.raw_article_id === rawArticleId);
        if (target) removedItem = target;
        return {
          ...s,
          sources: s.sources.filter((src) => src.raw_article_id !== rawArticleId),
        };
      })
    );
    if (removedItem) {
      setUnclustered((prev) => [removedItem, ...prev]);
    }
  };

  const liveTopics = Array.from(
    new Set([...serverTopics, ...stories.flatMap((s) => s.topics || [])].filter(Boolean))
  ).sort();
  const availableTopics = liveTopics.length > 0 ? liveTopics : ALL_TOPICS;

  const handlePageSizeChange = (nextSize) => {
    const validSize = VALID_PAGE_SIZES.includes(Number(nextSize)) ? Number(nextSize) : 8;
    setPageSize(validSize);
    writePageSizeCookie(validSize);
    if (apiConnected && user) {
      api.savePreferences({ page_size: validSize }).catch(() => {});
    }
  };

  const handleDismissSuggestedMute = (topic) => {
    const nextDismissed = Array.from(new Set([...dismissedMutedTopics, topic]));
    setDismissedMutedTopics(nextDismissed);
    setSuggestedMutedTopics((prev) =>
      prev.filter((item) => (typeof item === 'string' ? item : item.topic) !== topic)
    );
    if (apiConnected && isSignedIn) {
      api.savePreferences({ ui_preferences: { dismissed_muted_topics: nextDismissed } }).catch(() => {});
    }
  };

  const toggleTopicList = (topic, list, setList, otherList, setOtherList, isFollowAction) => {
    const prevList = list;
    const prevOther = otherList;
    const isRemoving = list.includes(topic);
    const nextList = isRemoving ? list.filter((t) => t !== topic) : [...list, topic];
    const nextOther =
      !isRemoving && otherList.includes(topic)
        ? otherList.filter((t) => t !== topic)
        : otherList;
    setList(nextList);
    if (nextOther !== otherList) setOtherList(nextOther);
    if (!isFollowAction && !isRemoving) {
      setSuggestedMutedTopics((prev) =>
        prev.filter((item) => (typeof item === 'string' ? item : item.topic) !== topic)
      );
    }
    if (feedMode === 'following') setServerPage(1);
    if (apiConnected && isSignedIn) {
      const payload = isFollowAction
        ? { followed_topics: nextList, excluded_topics: nextOther }
        : { excluded_topics: nextList, followed_topics: nextOther };
      if (!isFollowAction && isRemoving) {
        const nextDismissed = Array.from(new Set([...dismissedMutedTopics, topic]));
        setDismissedMutedTopics(nextDismissed);
        payload.ui_preferences = { dismissed_muted_topics: nextDismissed };
      }
      api
        .savePreferences(payload)
        .then(() => setPrefsVersion((v) => v + 1))
        .catch(() => {
          setList(prevList);
          setOtherList(prevOther);
          setAppError('Failed to save topic preferences.');
        });
    }
  };

  const allLoadedStories = [...(searchResults || []), ...(topicResults || []), ...stories];
  const baseStory = allLoadedStories.find((s) => s.id === selectedStoryId) || null;
  const selectedStory =
    fetchedStory && fetchedStory.id === selectedStoryId ? fetchedStory : baseStory;

  useEffect(() => {
    if (!apiConnected || !selectedStoryId) {
      setFetchedStory(null);
      return;
    }
    let active = true;
    api
      .getArticle(selectedStoryId)
      .then((art) => {
        if (active && art?.id) {
          setFetchedStory(mapArticle(art));
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [selectedStoryId, apiConnected]);
  const bookmarkedStories =
    serverBookmarks !== null
      ? serverBookmarks.filter((b) => {
          const loaded = allLoadedStories.find((s) => s.id === b.id);
          return loaded ? loaded.bookmarked : true;
        })
      : stories.filter((s) => s.bookmarked);

  const handleHomeCountryChange = (nextHc) => {
    const cleaned = (nextHc || '').toUpperCase();
    setHomeCountry(cleaned);
    writeHomeCountryCookie(cleaned);
    if (apiConnected && user) {
      api.updatePreferences({ home_country: cleaned }).catch(() => {});
    }
  };

  return (
    <div className="min-vh-100 d-flex flex-column">
      <NavbarBar
        activeMode={activeMode}
        setActiveMode={(mode) => {
          if (mode === 'ops') navigate(`/ops/${opsTab}`);
          else if (mode === 'profile') navigate('/profile');
          else if (mode === 'map') navigate('/map');
          else if (mode === 'brief') navigate('/brief');
          else navigate('/');
        }}
        theme={theme}
        toggleTheme={toggleTheme}
        searchQuery={searchQuery}
        setSearchQuery={setSearchQuery}
        onOpenPrefs={() => setShowPrefs(true)}
        bookmarkedCount={bookmarkedStories.length}
        apiConnected={apiConnected}
        user={user}
        onOpenLogin={() => setShowLogin(true)}
        onLogout={() => {
          api.authLogout().catch(() => {});
          setUser(null);
        }}
        onLogoClick={() => {
          setSelectedTopic('All');
          setSearchQuery('');
          setStatusFilter('all');
          setFeedMode('all');
          setWireMode('multi');
          setServerPage(1);
          setSortOrder('last_modified');
          setTopicResults(null);
          setSearchResults(null);
          navigate('/');
          window.scrollTo({ top: 0, behavior: 'smooth' });
          if (apiConnected) {
            api
              .getArticles({ page_size: pageSize })
              .then((res) => {
                const list = Array.isArray(res) ? res : res?.results || [];
                setStories(list.map(mapArticle));
                setServerTotalCount(Array.isArray(res) ? list.length : res?.count || list.length);
              })
              .catch(() => setAppError('Failed to refresh stories.'));
          }
        }}
      />

      <Container fluid="xl" className="py-4 flex-grow-1">
        {appError && (
          <Alert variant="danger" dismissible onClose={() => setAppError(null)} className="py-2 mb-3">
            {appError}
          </Alert>
        )}
        {initialLoading ? (
          <div className="d-flex justify-content-center align-items-center py-5">
            <Spinner animation="border" size="sm" className="me-2" />
            <span className="small sumsaar-muted">Loading SumSaar feed...</span>
          </div>
        ) : (
          <Suspense
            fallback={
              <div className="d-flex justify-content-center align-items-center py-5">
                <Spinner animation="border" size="sm" className="me-2" />
                <span className="small sumsaar-muted">Loading view...</span>
              </div>
            }
          >
            {activeMode === 'reader' ? (
          selectedStory ? (
            <ArticleDetail
              story={selectedStory}
              isAdmin={Boolean(user?.is_staff)}
              timelinePageSize={timelinePageSize}
              onTimelinePageSizeChange={(nextSize) => {
                const valid = VALID_TIMELINE_PAGE_SIZES.includes(Number(nextSize))
                  ? Number(nextSize)
                  : 10;
                setTimelinePageSize(valid);
                if (typeof window !== 'undefined') {
                  localStorage.setItem('sumsaar-timeline-page-size', String(valid));
                }
                if (apiConnected && user) {
                  api
                    .savePreferences({ ui_preferences: { timeline_page_size: valid } })
                    .catch(() => {});
                }
              }}
              onBack={() => navigate('/')}
              onToggleLike={handleToggleLike}
              onToggleDownvote={handleToggleDownvote}
              onToggleBookmark={handleToggleBookmark}
              onToggleFollowStory={handleToggleFollowStory}
              onSelectStory={(id) => navigate(`/articles/${id}`)}
            />
          ) : (
            <ReaderFeed
              isAdmin={Boolean(user?.is_staff)}
              stories={
                searchResults !== null
                  ? searchResults
                  : topicResults !== null
                  ? topicResults
                  : stories
              }
              availableTopics={availableTopics}
              topTopicsCount={topTopicsCount}
              selectedTopic={selectedTopic}
              setSelectedTopic={setSelectedTopic}
              statusFilter={statusFilter}
              setStatusFilter={(nextStatus) => {
                setStatusFilter(nextStatus);
                setServerPage(1);
              }}
              feedMode={feedMode}
              setFeedMode={(mode) => {
                setFeedMode(mode);
                navigate(mode === 'following' ? '/for-you' : '/');
              }}
              searchQuery={searchQuery}
              followedTopics={followedTopics}
              excludedTopics={excludedTopics}
              onToggleFollowTopic={(topic) =>
                toggleTopicList(
                  topic,
                  followedTopics,
                  setFollowedTopics,
                  excludedTopics,
                  setExcludedTopics,
                  true
                )
              }
              onToggleExcludeTopic={(topic) => {
                toggleTopicList(
                  topic,
                  excludedTopics,
                  setExcludedTopics,
                  followedTopics,
                  setFollowedTopics,
                  false
                );
                if (selectedTopic === topic) setSelectedTopic('All');
              }}
              onSelectStory={(s) => navigate(`/articles/${s.id}`)}
              onToggleLike={handleToggleLike}
              onToggleDownvote={handleToggleDownvote}
              onToggleBookmark={handleToggleBookmark}
              onToggleFollowStory={handleToggleFollowStory}
              pageSize={pageSize}
              setPageSize={handlePageSizeChange}
              sortOrder={sortOrder}
              setSortOrder={handleSortOrderChange}
              wireMode={wireMode}
              setWireMode={(w) => {
                setWireMode(w);
                setServerPage(1);
              }}
              dateFrom={dateFrom}
              setDateFrom={(d) => {
                setDateFrom(d);
                setServerPage(1);
              }}
              dateTo={dateTo}
              setDateTo={(d) => {
                setDateTo(d);
                setServerPage(1);
              }}
              serverPage={serverPage}
              serverTotalCount={searchResults !== null ? 0 : serverTotalCount}
              onServerPageChange={searchResults !== null ? undefined : handleServerPageChange}
              dailyBrief={dailyBrief}
              homeCountry={homeCountry}
              onHomeCountryChange={handleHomeCountryChange}
              onOpenFullBrief={() => navigate('/brief')}
              onSelectBriefArticle={(artId) => navigate(`/articles/${artId}`)}
            />
          )
        ) : activeMode === 'brief' ? (
          <DailyBriefPage
            brief={dailyBrief}
            loading={briefLoading}
            isAdmin={Boolean(user?.is_staff)}
            homeCountry={homeCountry}
            onHomeCountryChange={handleHomeCountryChange}
            onRefreshBrief={() => {
              api
                .refreshDailyBrief()
                .then(() => {
                  setAppError(null);
                  setTimeout(() => {
                    api.getDailyBrief().then(setDailyBrief).catch(() => {});
                  }, 1500);
                })
                .catch((err) => setAppError(err.message || 'Failed to regenerate Daily Brief'));
            }}
            onSelectArticleId={(artId) => navigate(`/articles/${artId}`)}
            onSelectTopic={(topic) => {
              setSelectedTopic(topic);
              setServerPage(1);
              navigate('/');
            }}
            onSelectCountry={(code) => navigate(`/map?countries=${code}`)}
            onBack={() => navigate('/')}
          />
        ) : activeMode === 'profile' ? (
          <ProfilePage
            user={user}
            apiConnected={apiConnected}
            followedTopics={followedTopics}
            excludedTopics={excludedTopics}
            suggestedMutedTopics={suggestedMutedTopics}
            onDismissSuggestedMute={handleDismissSuggestedMute}
            onToggleFollowTopic={(topic) =>
              toggleTopicList(
                topic,
                followedTopics,
                setFollowedTopics,
                excludedTopics,
                setExcludedTopics,
                true
              )
            }
            onToggleExcludeTopic={(topic) =>
              toggleTopicList(
                topic,
                excludedTopics,
                setExcludedTopics,
                followedTopics,
                setFollowedTopics,
                false
              )
            }
            pageSize={pageSize}
            onPageSizeChange={handlePageSizeChange}
            sortOrder={sortOrder}
            onSortOrderChange={handleSortOrderChange}
            theme={theme}
            onToggleTheme={toggleTheme}
            homeCountry={homeCountry}
            onHomeCountryChange={handleHomeCountryChange}
            bookmarkedStories={bookmarkedStories}
            onSelectStory={(b) => navigate(`/articles/${b.id}`)}
            onToggleBookmark={handleToggleBookmark}
            onOpenLogin={() => setShowLogin(true)}
            onLogout={() => {
              api.authLogout().catch(() => {});
              setUser(null);
            }}
            onBack={() => navigate('/')}
          />
        ) : activeMode === 'map' ? (
          <WorldMapExplorer
            api={api}
            apiConnected={apiConnected}
            isAdmin={Boolean(user?.is_staff)}
            onSelectStory={(story) => navigate(`/articles/${story.id}`)}
            onToggleLike={handleToggleLike}
            onToggleDownvote={handleToggleDownvote}
            onToggleBookmark={handleToggleBookmark}
            onToggleFollowStory={handleToggleFollowStory}
            onBack={() => navigate('/')}
          />
        ) : ['about', 'publishers', 'terms', 'privacy'].includes(activeMode) ? (
          <CompliancePage
            section={activeMode}
            onSelectSection={(sec) => navigate(`/${sec}`)}
            onBack={() => navigate('/')}
          />
        ) : !user?.is_staff ? (
          <Card className="sumsaar-surface rounded-3 p-4 text-center mx-auto" style={{ maxWidth: '480px' }}>
            <Card.Body>
              <i className="bi bi-shield-lock fs-2 d-block mb-2 sumsaar-muted" />
              <h5 className="fw-bold mb-2">Administrator Access Required</h5>
              <p className="small sumsaar-muted mb-3">
                The Operations Console is restricted to staff/admin accounts.
              </p>
              <div className="d-flex justify-content-center gap-2">
                <Button variant="primary" size="sm" onClick={() => setShowLogin(true)}>
                  Sign In as Admin
                </Button>
                <Button variant="outline-secondary" size="sm" onClick={() => navigate('/')}>
                  Back to Reader Feed
                </Button>
              </div>
            </Card.Body>
          </Card>
        ) : (
          <OpsConsole
            stories={stories}
            feeds={feeds}
            unclustered={unclustered}
            apiConnected={apiConnected}
            activeTab={opsTab}
            onSelectTab={(tab) => navigate(`/ops/${tab}`)}
            onToggleFeedStatus={(feedId, newStatus) => {
              handleToggleFeedStatus(feedId, newStatus);
              if (apiConnected) {
                api
                  .updateSource(feedId, {
                    is_active: newStatus === 'active',
                    is_blacklisted: newStatus === 'blacklisted',
                  })
                  .catch(() => setAppError('Failed to update source status.'));
              }
            }}
            onTriggerFeedFetch={(feedId) => {
              handleTriggerFeedFetch(feedId);
              if (apiConnected) {
                api.fetchSource(feedId).catch(() => setAppError('Failed to trigger source fetch.'));
              }
            }}
            onBulkSourceAction={(ids, action) => {
              if (action === 'fetch') {
                setFeeds((prev) =>
                  prev.map((f) => (ids.includes(f.id) ? { ...f, last_fetch: 'Just now' } : f))
                );
              } else if (action === 'pause') {
                setFeeds((prev) =>
                  prev.map((f) => (ids.includes(f.id) ? { ...f, status: 'paused' } : f))
                );
              }
              if (apiConnected) {
                api.bulkSourceAction(ids, action).catch(() => setAppError('Bulk source action failed.'));
              }
            }}
            onAddSource={(newFeed) =>
              handleAddSource(newFeed).catch(() => setAppError('Failed to add source.'))
            }
            onEditSource={(feedId, updated) => {
              handleEditSource(feedId, updated);
              if (apiConnected) {
                api.updateSource(feedId, updated).catch(() => setAppError('Failed to update source.'));
              }
            }}
            onDeleteSource={(feedId) => {
              handleDeleteSource(feedId);
              if (apiConnected) {
                api.deleteSource(feedId).catch(() => setAppError('Failed to delete source.'));
              }
            }}
            onUpdateClusterStatus={(clusterId, newStatus) => {
              handleUpdateClusterStatus(clusterId, newStatus);
              if (apiConnected) {
                api.clusterAction(clusterId, newStatus).catch(() => setAppError('Failed to update cluster status.'));
              }
            }}
            onAddArticleToCluster={(clusterId, rawArticle) => {
              handleAddArticleToCluster(clusterId, rawArticle);
              if (apiConnected) {
                api
                  .clusterItemOp(clusterId, rawArticle.raw_article_id, 'add')
                  .catch(() => setAppError('Failed to add article to cluster.'));
              }
            }}
            onRemoveArticleFromCluster={(clusterId, rawArticleId) => {
              handleRemoveArticleFromCluster(clusterId, rawArticleId);
              if (apiConnected) {
                api
                  .clusterItemOp(clusterId, rawArticleId, 'remove')
                  .catch(() => setAppError('Failed to remove article from cluster.'));
              }
            }}
            onSetClusterLeadImage={(clusterId, leadPayload) => {
              setStories((prev) =>
                prev.map((s) => (s.cluster_id === clusterId ? { ...s, lead_image: leadPayload } : s))
              );
            }}
            onRefreshStories={() => {
              if (!apiConnected) return;
              api
                .getArticles({ page_size: pageSize, sort: sortOrder })
                .then((res) => {
                  const list = Array.isArray(res) ? res : res?.results || [];
                  setStories(list.map(mapArticle));
                })
                .catch(() => setAppError('Failed to refresh stories.'));
            }}
            onTopTopicsChange={setTopTopicsCount}
          />
        )}
          </Suspense>
        )}
      </Container>

      <PreferencesModal
        show={showPrefs}
        onHide={() => setShowPrefs(false)}
        followedTopics={followedTopics}
        onToggleFollowTopic={(topic) =>
          toggleTopicList(
            topic,
            followedTopics,
            setFollowedTopics,
            excludedTopics,
            setExcludedTopics,
            true
          )
        }
        pageSize={pageSize}
        onPageSizeChange={handlePageSizeChange}
        sortOrder={sortOrder}
        onSortOrderChange={handleSortOrderChange}
        bookmarkedStories={bookmarkedStories}
        onOpenProfile={() => {
          setShowPrefs(false);
          navigate('/profile');
        }}
        onOpenStory={(id) => {
          navigate(`/articles/${id}`);
          setShowPrefs(false);
        }}
        onSave={() => {
          if (apiConnected && user?.authenticated) {
            api
              .savePreferences({
                followed_topics: followedTopics,
                excluded_topics: excludedTopics,
                default_sort: sortOrder,
                page_size: pageSize,
                theme,
              })
              .catch(() => setAppError('Failed to save preferences.'));
          }
          setShowPrefs(false);
        }}
      />

      <LoginModal
        show={showLogin}
        onHide={() => setShowLogin(false)}
        onLogin={async (username, password) => {
          const res = await api.authLogin(username, password);
          setUser({ authenticated: true, ...res });
          setShowLogin(false);
          api
            .getArticles({ page_size: pageSize, sort: sortOrder })
            .then((artRes) => {
              const list = Array.isArray(artRes) ? artRes : artRes?.results || [];
              setStories(list.map(mapArticle));
              setServerTotalCount(Array.isArray(artRes) ? list.length : artRes?.count || list.length);
            })
            .catch(() => {});
          api.getPreferences().then(applyUserPrefs).catch(() => {});
        }}
      />

      <SiteFooter onNavigate={navigate} />
    </div>
  );
}
