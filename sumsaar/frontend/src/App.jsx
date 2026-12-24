import { useEffect, useState } from 'react';
import { Badge, Button, Card, Container, Form, ListGroup, Modal } from 'react-bootstrap';
import { api } from './api/client';
import ArticleDetail from './components/ArticleDetail';
import NavbarBar from './components/NavbarBar';
import OpsConsole from './components/OpsConsole';
import ReaderFeed from './components/ReaderFeed';
import { ALL_TOPICS, MOCK_FEEDS, MOCK_STORIES, MOCK_UNCLUSTERED_ARTICLES } from './data/mockData';

function parseRoute(pathname) {
  const parts = pathname.replace(/^\/+|\/+$/g, '').split('/').filter(Boolean);
  if (parts[0] === 'articles' && parts[1]) {
    return { mode: 'reader', storyId: Number(parts[1]) || null, opsTab: 'overview' };
  }
  if (parts[0] === 'ops') {
    return { mode: 'ops', storyId: null, opsTab: parts[1] || 'overview' };
  }
  return { mode: 'reader', storyId: null, opsTab: 'overview' };
}

export default function App() {
  const initialRoute = parseRoute(typeof window !== 'undefined' ? window.location.pathname : '/');
  const [theme, setTheme] = useState(
    () => (typeof window !== 'undefined' && localStorage.getItem('sumsaar-theme')) || 'light'
  );
  const [activeMode, setActiveMode] = useState(initialRoute.mode);
  const [opsTab, setOpsTab] = useState(initialRoute.opsTab);
  const [stories, setStories] = useState(MOCK_STORIES);
  const [feeds, setFeeds] = useState(MOCK_FEEDS);
  const [unclustered, setUnclustered] = useState(MOCK_UNCLUSTERED_ARTICLES);
  const [selectedStoryId, setSelectedStoryId] = useState(initialRoute.storyId);

  const [selectedTopic, setSelectedTopic] = useState('All');
  const [statusFilter, setStatusFilter] = useState('all');
  const [feedMode, setFeedMode] = useState('all');
  const [searchQuery, setSearchQuery] = useState('');

  const [followedTopics, setFollowedTopics] = useState(['AI & Tech', 'Infrastructure']);
  const [excludedTopics, setExcludedTopics] = useState([]);
  const [showPrefs, setShowPrefs] = useState(false);
  const [topTopicsCount, setTopTopicsCount] = useState(12);
  const [apiConnected, setApiConnected] = useState(false);
  const [searchResults, setSearchResults] = useState(null);
  const [topicResults, setTopicResults] = useState(null);
  const [user, setUser] = useState(null);
  const [showLogin, setShowLogin] = useState(false);
  const [loginCreds, setLoginCreds] = useState({ username: '', password: '' });
  const [loginError, setLoginError] = useState('');

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    document.documentElement.setAttribute('data-bs-theme', theme);
    localStorage.setItem('sumsaar-theme', theme);
  }, [theme]);

  const navigate = (path) => {
    if (window.location.pathname !== path) {
      window.history.pushState({}, '', path);
    }
    const next = parseRoute(path);
    setActiveMode(next.mode);
    setSelectedStoryId(next.storyId);
    setOpsTab(next.opsTab);
  };

  useEffect(() => {
    const onPopState = () => {
      const next = parseRoute(window.location.pathname);
      setActiveMode(next.mode);
      setSelectedStoryId(next.storyId);
      setOpsTab(next.opsTab);
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const mapArticle = (a) => {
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
      read_time: '3 min read',
      likes: 0,
      bookmarked: false,
      following: false,
      rrf_score: a.rrf_score || 0,
      paragraphs: (a.content || '').split('\n\n').filter(Boolean),
      facts_timeline: a.facts_timeline || [],
      sources,
    };
  };

  const mapFeed = (s) => ({
    id: s.id,
    name: s.name,
    source_type: s.source_type,
    url: s.url,
    status: s.is_blacklisted ? 'blacklisted' : s.is_active ? 'active' : 'paused',
    health: s.health || (s.is_blacklisted ? 'failing' : 'healthy'),
    last_fetch: s.last_watermark ? new Date(s.last_watermark).toLocaleString() : 'Never',
    avg_latency_ms: s.avg_latency_ms || 0,
    items_24h: s.stage_counts?.staged_ok || 0,
    failures: s.stage_counts?.fetch_err || 0,
    rate_limit_rpm: s.rate_limit_rpm || 30,
    stage_counts: s.stage_counts || { fetch_ok: 0, fetch_err: 0, staged_ok: 0, extract_drop: 0, dup_drop: 0, playwright_fallback: 0, clustered: 0, llm_err: 0 },
    error_breakdown: s.error_breakdown || [],
    last_error: null,
    recent_events: [],
  });

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        await api.health();
        if (!active) return;
        setApiConnected(true);
        const [articlesRes, sourcesRes, rawRes, authRes, cfgRes] = await Promise.all([
          api.getArticles({ page_size: 50 }),
          api.getSources(),
          api.getRawArticles({ page_size: 50 }).catch(() => ({ results: [] })),
          api.authMe().catch(() => null),
          api.getConfig().catch(() => null),
        ]);
        if (!active) return;
        const cfgMap = Object.fromEntries((cfgRes?.configs || []).map((c) => [c.key, c.value]));
        if (cfgMap.TOP_N_TOPICS !== undefined) {
          setTopTopicsCount(Math.max(1, Number(cfgMap.TOP_N_TOPICS) || 12));
        }
        if (authRes?.authenticated) {
          setUser(authRes);
          api
            .getPreferences()
            .then((prefs) => {
              if (active && prefs) {
                setFollowedTopics(prefs.followed_topics || []);
                setExcludedTopics(prefs.excluded_topics || []);
              }
            })
            .catch(() => {});
        }
        const articlesList = Array.isArray(articlesRes) ? articlesRes : articlesRes?.results || [];
        if (Array.isArray(articlesList)) {
          setStories(articlesList.map(mapArticle));
        }
        if (Array.isArray(sourcesRes)) {
          setFeeds(sourcesRes.map(mapFeed));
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
        if (active) setApiConnected(false);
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
    if (!apiConnected || selectedTopic === 'All') {
      setTopicResults(null);
      return;
    }
    let active = true;
    api
      .getArticles({ topic: selectedTopic, page_size: 50 })
      .then((res) => {
        if (!active) return;
        const list = Array.isArray(res) ? res : res?.results || [];
        setTopicResults(list.map(mapArticle));
      })
      .catch(() => {
        if (active) setTopicResults(null);
      });
    return () => {
      active = false;
    };
  }, [selectedTopic, apiConnected]);

  const toggleTheme = () => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));

  const handleToggleLike = (id) => {
    setStories((prev) => prev.map((s) => (s.id === id ? { ...s, likes: s.likes + 1 } : s)));
    if (apiConnected && user?.authenticated) {
      api.interactArticle(id, 'like').catch(() => {});
    }
  };

  const handleToggleBookmark = (id) => {
    setStories((prev) =>
      prev.map((s) => (s.id === id ? { ...s, bookmarked: !s.bookmarked } : s))
    );
    if (apiConnected && user?.authenticated) {
      api.interactArticle(id, 'bookmark').catch(() => {});
    }
  };

  const handleToggleFollowStory = (id) => {
    setStories((prev) =>
      prev.map((s) => (s.id === id ? { ...s, following: !s.following } : s))
    );
  };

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
    new Set(stories.flatMap((s) => s.topics || []).filter(Boolean))
  ).sort();
  const availableTopics = liveTopics.length > 0 ? liveTopics : ALL_TOPICS;

  const toggleTopicList = (topic, list, setList, otherList, setOtherList) => {
    if (list.includes(topic)) {
      setList(list.filter((t) => t !== topic));
    } else {
      setList([...list, topic]);
      if (otherList.includes(topic)) {
        setOtherList(otherList.filter((t) => t !== topic));
      }
    }
  };

  const selectedStory = stories.find((s) => s.id === selectedStoryId) || null;
  const bookmarkedStories = stories.filter((s) => s.bookmarked);

  return (
    <div className="min-vh-100 d-flex flex-column">
      <NavbarBar
        activeMode={activeMode}
        setActiveMode={(mode) => {
          navigate(mode === 'ops' ? `/ops/${opsTab}` : '/');
        }}
        theme={theme}
        toggleTheme={toggleTheme}
        searchQuery={searchQuery}
        setSearchQuery={setSearchQuery}
        onOpenPrefs={() => setShowPrefs(true)}
        bookmarkedCount={bookmarkedStories.length}
        apiConnected={apiConnected}
        user={user}
        onOpenLogin={() => {
          setLoginError('');
          setShowLogin(true);
        }}
        onLogout={() => {
          api.authLogout().catch(() => {});
          setUser(null);
        }}
      />

      <Container fluid="xl" className="py-4 flex-grow-1">
        {activeMode === 'reader' ? (
          selectedStory ? (
            <ArticleDetail
              story={selectedStory}
              onBack={() => navigate('/')}
              onToggleLike={handleToggleLike}
              onToggleBookmark={handleToggleBookmark}
              onToggleFollowStory={handleToggleFollowStory}
            />
          ) : (
            <ReaderFeed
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
              setStatusFilter={setStatusFilter}
              feedMode={feedMode}
              setFeedMode={setFeedMode}
              searchQuery={searchQuery}
              followedTopics={followedTopics}
              excludedTopics={excludedTopics}
              onSelectStory={(s) => navigate(`/articles/${s.id}`)}
              onToggleLike={handleToggleLike}
              onToggleBookmark={handleToggleBookmark}
              onToggleFollowStory={handleToggleFollowStory}
            />
          )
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
                  .catch(() => {});
              }
            }}
            onTriggerFeedFetch={(feedId) => {
              handleTriggerFeedFetch(feedId);
              if (apiConnected) api.fetchSource(feedId).catch(() => {});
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
              if (apiConnected) api.bulkSourceAction(ids, action).catch(() => {});
            }}
            onAddSource={(newFeed) => handleAddSource(newFeed).catch(() => {})}
            onEditSource={(feedId, updated) => {
              handleEditSource(feedId, updated);
              if (apiConnected) api.updateSource(feedId, updated).catch(() => {});
            }}
            onDeleteSource={(feedId) => {
              handleDeleteSource(feedId);
              if (apiConnected) api.deleteSource(feedId).catch(() => {});
            }}
            onUpdateClusterStatus={(clusterId, newStatus) => {
              handleUpdateClusterStatus(clusterId, newStatus);
              if (apiConnected) api.clusterAction(clusterId, newStatus).catch(() => {});
            }}
            onAddArticleToCluster={(clusterId, rawArticle) => {
              handleAddArticleToCluster(clusterId, rawArticle);
              if (apiConnected) {
                api.clusterItemOp(clusterId, rawArticle.raw_article_id, 'add').catch(() => {});
              }
            }}
            onRemoveArticleFromCluster={(clusterId, rawArticleId) => {
              handleRemoveArticleFromCluster(clusterId, rawArticleId);
              if (apiConnected) {
                api.clusterItemOp(clusterId, rawArticleId, 'remove').catch(() => {});
              }
            }}
            onTopTopicsChange={setTopTopicsCount}
          />
        )}
      </Container>

      <Modal show={showPrefs} onHide={() => setShowPrefs(false)} centered>
        <Modal.Header closeButton>
          <Modal.Title className="h5 fw-bold">Reader Preferences & Saved</Modal.Title>
        </Modal.Header>
        <Modal.Body>
          <div className="mb-4">
            <div className="fw-semibold small mb-2">Followed Topics (For You)</div>
            <div className="d-flex flex-wrap gap-2">
              {availableTopics.map((topic) => (
                <Form.Check
                  key={`follow-${topic}`}
                  type="switch"
                  id={`follow-${topic}`}
                  label={topic}
                  checked={followedTopics.includes(topic)}
                  onChange={() =>
                    toggleTopicList(
                      topic,
                      followedTopics,
                      setFollowedTopics,
                      excludedTopics,
                      setExcludedTopics
                    )
                  }
                />
              ))}
            </div>
          </div>

          <div className="mb-4">
            <div className="fw-semibold small mb-2">Excluded Topics (Hidden from Feed)</div>
            <div className="d-flex flex-wrap gap-2">
              {availableTopics.map((topic) => (
                <Form.Check
                  key={`exclude-${topic}`}
                  type="switch"
                  id={`exclude-${topic}`}
                  label={topic}
                  checked={excludedTopics.includes(topic)}
                  onChange={() =>
                    toggleTopicList(
                      topic,
                      excludedTopics,
                      setExcludedTopics,
                      followedTopics,
                      setFollowedTopics
                    )
                  }
                />
              ))}
            </div>
          </div>

          <div>
            <div className="fw-semibold small mb-2">
              Bookmarked Stories ({bookmarkedStories.length})
            </div>
            {bookmarkedStories.length === 0 ? (
              <div className="small sumsaar-muted">No bookmarked stories yet.</div>
            ) : (
              <ListGroup variant="flush">
                {bookmarkedStories.map((b) => (
                  <ListGroup.Item
                    key={b.id}
                    className="px-0 py-2 bg-transparent d-flex justify-content-between align-items-center gap-2"
                    style={{ color: 'var(--text-color)', borderColor: 'var(--panel-border)' }}
                  >
                    <span
                      className="small sumsaar-clickable"
                      onClick={() => {
                        navigate(`/articles/${b.id}`);
                        setShowPrefs(false);
                      }}
                    >
                      {b.headline}
                    </span>
                    <Badge bg="secondary">{b.status}</Badge>
                  </ListGroup.Item>
                ))}
              </ListGroup>
            )}
          </div>
        </Modal.Body>
        <Modal.Footer>
          <Button
            variant="primary"
            size="sm"
            onClick={() => {
              if (apiConnected && user?.authenticated) {
                api
                  .savePreferences({
                    followed_topics: followedTopics,
                    excluded_topics: excludedTopics,
                  })
                  .catch(() => {});
              }
              setShowPrefs(false);
            }}
          >
            Done
          </Button>
        </Modal.Footer>
      </Modal>

      <Modal show={showLogin} onHide={() => setShowLogin(false)} centered>
        <Modal.Header closeButton>
          <Modal.Title className="h5 fw-bold">Sign In</Modal.Title>
        </Modal.Header>
        <Modal.Body>
          {loginError && <div className="text-danger small mb-2">{loginError}</div>}
          <Form className="d-flex flex-column gap-3">
            <Form.Group>
              <Form.Label className="small mb-1">Username</Form.Label>
              <Form.Control
                size="sm"
                className="sumsaar-input"
                value={loginCreds.username}
                onChange={(e) => setLoginCreds((c) => ({ ...c, username: e.target.value }))}
              />
            </Form.Group>
            <Form.Group>
              <Form.Label className="small mb-1">Password</Form.Label>
              <Form.Control
                size="sm"
                type="password"
                className="sumsaar-input"
                value={loginCreds.password}
                onChange={(e) => setLoginCreds((c) => ({ ...c, password: e.target.value }))}
              />
            </Form.Group>
          </Form>
        </Modal.Body>
        <Modal.Footer>
          <Button variant="outline-secondary" size="sm" onClick={() => setShowLogin(false)}>
            Cancel
          </Button>
          <Button
            variant="primary"
            size="sm"
            onClick={async () => {
              try {
                const res = await api.authLogin(loginCreds.username, loginCreds.password);
                setUser({ authenticated: true, ...res });
                setShowLogin(false);
              } catch {
                setLoginError('Invalid username or password.');
              }
            }}
          >
            Sign In
          </Button>
        </Modal.Footer>
      </Modal>
    </div>
  );
}
