import { useEffect, useState } from 'react';
import { Badge, Button, Container, Form, ListGroup, Modal } from 'react-bootstrap';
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
  const [apiConnected, setApiConnected] = useState(false);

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

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        await api.health();
        if (!active) return;
        setApiConnected(true);
        const [articlesRes, sourcesRes, rawRes] = await Promise.all([
          api.getArticles({ page_size: 50 }),
          api.getSources(),
          api.getRawArticles({ page_size: 50 }).catch(() => ({ results: [] })),
        ]);
        if (!active) return;
        const articlesList = Array.isArray(articlesRes) ? articlesRes : articlesRes?.results || [];
        if (Array.isArray(articlesList)) {
          setStories(
            articlesList.map((a) => ({
              id: a.id,
              cluster_id: a.cluster_id,
              headline: a.headline,
              summary: (a.content || '').slice(0, 180),
              topics: ['General'],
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
              sources: (a.sources || []).map((url, idx) => ({
                id: idx + 1,
                raw_article_id: idx + 1,
                source_type: 'rss',
                outlet: url.split('/')[2] || 'Source',
                title: url,
                url,
                published_at: '',
                fetched_at: '',
                l2_similarity: 0.85,
                ner_entities: [],
                cached_text: '',
              })),
            }))
          );
        }
        if (Array.isArray(sourcesRes)) {
          setFeeds(
            sourcesRes.map((s) => ({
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
            }))
          );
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

  const toggleTheme = () => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));

  const handleToggleLike = (id) => {
    setStories((prev) => prev.map((s) => (s.id === id ? { ...s, likes: s.likes + 1 } : s)));
  };

  const handleToggleBookmark = (id) => {
    setStories((prev) =>
      prev.map((s) => (s.id === id ? { ...s, bookmarked: !s.bookmarked } : s))
    );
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

  const handleAddSource = (newFeed) => {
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
              stories={stories}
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
            onAddSource={(newFeed) => {
              handleAddSource(newFeed);
              if (apiConnected) api.createSource(newFeed).catch(() => {});
            }}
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
              {ALL_TOPICS.map((topic) => (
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
              {ALL_TOPICS.map((topic) => (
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
          <Button variant="primary" size="sm" onClick={() => setShowPrefs(false)}>
            Done
          </Button>
        </Modal.Footer>
      </Modal>
    </div>
  );
}
