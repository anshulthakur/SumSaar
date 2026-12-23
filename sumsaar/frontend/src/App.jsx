import { useEffect, useState } from 'react';
import { Badge, Button, Container, Form, ListGroup, Modal } from 'react-bootstrap';
import ArticleDetail from './components/ArticleDetail';
import NavbarBar from './components/NavbarBar';
import OpsConsole from './components/OpsConsole';
import ReaderFeed from './components/ReaderFeed';
import { ALL_TOPICS, MOCK_FEEDS, MOCK_STORIES } from './data/mockData';

export default function App() {
  const [theme, setTheme] = useState('dark');
  const [activeMode, setActiveMode] = useState('reader');
  const [stories, setStories] = useState(MOCK_STORIES);
  const [feeds, setFeeds] = useState(MOCK_FEEDS);
  const [selectedStoryId, setSelectedStoryId] = useState(null);

  const [selectedTopic, setSelectedTopic] = useState('All');
  const [statusFilter, setStatusFilter] = useState('all');
  const [feedMode, setFeedMode] = useState('all');
  const [searchQuery, setSearchQuery] = useState('');

  const [followedTopics, setFollowedTopics] = useState(['AI & Tech', 'Infrastructure']);
  const [excludedTopics, setExcludedTopics] = useState([]);
  const [showPrefs, setShowPrefs] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    document.documentElement.setAttribute('data-bs-theme', theme);
  }, [theme]);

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
          setActiveMode(mode);
          setSelectedStoryId(null);
        }}
        theme={theme}
        toggleTheme={toggleTheme}
        searchQuery={searchQuery}
        setSearchQuery={setSearchQuery}
        onOpenPrefs={() => setShowPrefs(true)}
        bookmarkedCount={bookmarkedStories.length}
      />

      <Container fluid="xl" className="py-4 flex-grow-1">
        {activeMode === 'reader' ? (
          selectedStory ? (
            <ArticleDetail
              story={selectedStory}
              onBack={() => setSelectedStoryId(null)}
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
              onSelectStory={(s) => setSelectedStoryId(s.id)}
              onToggleLike={handleToggleLike}
              onToggleBookmark={handleToggleBookmark}
              onToggleFollowStory={handleToggleFollowStory}
            />
          )
        ) : (
          <OpsConsole
            stories={stories}
            feeds={feeds}
            onToggleFeedStatus={handleToggleFeedStatus}
            onTriggerFeedFetch={handleTriggerFeedFetch}
            onUpdateClusterStatus={handleUpdateClusterStatus}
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
                        setActiveMode('reader');
                        setSelectedStoryId(b.id);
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
