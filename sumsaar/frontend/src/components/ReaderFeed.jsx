import { useEffect, useState } from 'react';
import { Badge, Button, ButtonGroup, Card, Col, Form, Pagination, Row } from 'react-bootstrap';
import { ALL_TOPICS } from '../data/mockData';

export default function ReaderFeed({
  stories,
  availableTopics = ALL_TOPICS,
  topTopicsCount = 12,
  selectedTopic,
  setSelectedTopic,
  statusFilter,
  setStatusFilter,
  feedMode,
  setFeedMode,
  searchQuery,
  followedTopics,
  excludedTopics,
  onSelectStory,
  onToggleLike,
  onToggleBookmark,
  onToggleFollowStory,
}) {
  const [currentPage, setCurrentPage] = useState(1);
  const [pageSize, setPageSize] = useState(4);
  const [sortOrder, setSortOrder] = useState('last_modified');
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');
  const [topicSearch, setTopicSearch] = useState('');
  const [topicRankMode, setTopicRankMode] = useState('hot');

  const nowMs = Date.now();
  const topicStatsMap = new Map();
  availableTopics.forEach((t) => topicStatsMap.set(t, { topic: t, count: 0, latestTs: 0 }));
  stories.forEach((s) => {
    const ts = new Date(s.updated_iso || s.updated_at || 0).getTime() || 0;
    (s.topics || []).forEach((t) => {
      if (!t) return;
      const cur = topicStatsMap.get(t) || { topic: t, count: 0, latestTs: 0 };
      cur.count += 1;
      if (ts > cur.latestTs) cur.latestTs = ts;
      topicStatsMap.set(t, cur);
    });
  });

  const rankedTopics = Array.from(topicStatsMap.values())
    .sort((a, b) => {
      if (topicRankMode === 'latest') {
        return b.latestTs - a.latestTs || b.count - a.count || a.topic.localeCompare(b.topic);
      }
      if (topicRankMode === 'top') {
        return b.count - a.count || b.latestTs - a.latestTs || a.topic.localeCompare(b.topic);
      }
      // hot: balance frequency and recency
      const hoursA = Math.max(0, (nowMs - a.latestTs) / 3600000);
      const hoursB = Math.max(0, (nowMs - b.latestTs) / 3600000);
      const hotA = a.count / Math.pow(hoursA + 2, 0.5);
      const hotB = b.count / Math.pow(hoursB + 2, 0.5);
      return hotB - hotA || b.count - a.count || a.topic.localeCompare(b.topic);
    })
    .map((x) => x.topic);

  const topicQ = topicSearch.trim().toLowerCase();
  let visibleTopics = topicQ
    ? rankedTopics.filter((t) => t.toLowerCase().includes(topicQ)).slice(0, topTopicsCount)
    : rankedTopics.slice(0, topTopicsCount);
  if (selectedTopic !== 'All' && !visibleTopics.includes(selectedTopic)) {
    visibleTopics = [selectedTopic, ...visibleTopics];
  }

  const filtered = stories
    .filter((s) => {
      if (excludedTopics.some((t) => s.topics.includes(t))) return false;
      if (selectedTopic !== 'All' && !s.topics.includes(selectedTopic)) return false;
      if (statusFilter !== 'all' && s.status !== statusFilter) return false;
      if (feedMode === 'following' && !s.following && !s.topics.some((t) => followedTopics.includes(t))) {
        return false;
      }
      if (dateFrom && s.updated_iso && s.updated_iso.slice(0, 10) < dateFrom) return false;
      if (dateTo && s.updated_iso && s.updated_iso.slice(0, 10) > dateTo) return false;
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        const hay = `${s.headline} ${s.summary} ${s.topics.join(' ')}`.toLowerCase();
        return hay.includes(q);
      }
      return true;
    })
    .sort((a, b) => {
      if (sortOrder === 'last_modified') {
        return new Date(b.updated_iso || 0).getTime() - new Date(a.updated_iso || 0).getTime();
      }
      if (sortOrder === 'oldest') return (a.id || 0) - (b.id || 0);
      if (sortOrder === 'sources') return (b.sources?.length || 0) - (a.sources?.length || 0);
      return (b.id || 0) - (a.id || 0);
    });

  const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
  const safePage = Math.min(currentPage, totalPages);
  const startIdx = (safePage - 1) * pageSize;
  const paginated = filtered.slice(startIdx, startIdx + pageSize);

  useEffect(() => {
    setCurrentPage(1);
  }, [selectedTopic, statusFilter, feedMode, searchQuery, pageSize, sortOrder, dateFrom, dateTo]);

  return (
    <div>
      <Row className="align-items-center g-2 mb-3">
        <Col xs={12} md="auto">
          <ButtonGroup size="sm" className="w-100 w-md-auto">
            <Button
              variant={feedMode === 'all' ? 'primary' : 'outline-secondary'}
              onClick={() => setFeedMode('all')}
            >
              Top Stories
            </Button>
            <Button
              variant={feedMode === 'following' ? 'primary' : 'outline-secondary'}
              onClick={() => setFeedMode('following')}
            >
              For You
            </Button>
          </ButtonGroup>
        </Col>

        <Col xs={12} md="auto" className="ms-md-auto d-flex flex-wrap gap-2">
          <Form.Select
            size="sm"
            className="sumsaar-input"
            style={{ width: 'auto' }}
            value={sortOrder}
            onChange={(e) => setSortOrder(e.target.value)}
            aria-label="Sort stories"
          >
            <option value="last_modified">Last Modified</option>
            <option value="newest">Newest Added</option>
            <option value="oldest">Oldest First</option>
            <option value="sources">Most Sources</option>
          </Form.Select>
          <Form.Control
            size="sm"
            type="date"
            className="sumsaar-input"
            style={{ width: 'auto' }}
            value={dateFrom}
            onChange={(e) => setDateFrom(e.target.value)}
            title="From date"
          />
          <Form.Control
            size="sm"
            type="date"
            className="sumsaar-input"
            style={{ width: 'auto' }}
            value={dateTo}
            onChange={(e) => setDateTo(e.target.value)}
            title="To date"
          />
          <ButtonGroup size="sm">
            {['all', 'developing', 'settled'].map((st) => (
              <Button
                key={st}
                variant={statusFilter === st ? 'secondary' : 'outline-secondary'}
                onClick={() => setStatusFilter(st)}
                className="text-capitalize"
              >
                {st}
              </Button>
            ))}
          </ButtonGroup>
        </Col>
      </Row>

      <div className="d-flex flex-wrap align-items-center gap-2 mb-4">
        <Button
          size="sm"
          variant={selectedTopic === 'All' ? 'primary' : 'outline-secondary'}
          className="rounded-pill px-3"
          onClick={() => setSelectedTopic('All')}
        >
          All Topics
        </Button>
        {visibleTopics.map((topic) => (
          <Button
            key={topic}
            size="sm"
            variant={selectedTopic === topic ? 'primary' : 'outline-secondary'}
            className="rounded-pill px-3"
            onClick={() => setSelectedTopic(topic)}
          >
            {topic}
            {followedTopics.includes(topic) && <i className="bi bi-check2 ms-1" />}
          </Button>
        ))}
        {!topicQ && rankedTopics.length > visibleTopics.length && (
          <span className="small sumsaar-muted">
            +{rankedTopics.length - visibleTopics.length} more
          </span>
        )}
        <div className="d-flex align-items-center gap-1 ms-auto">
          <Form.Control
            size="sm"
            type="search"
            className="sumsaar-input"
            style={{ width: '155px' }}
            placeholder="Search topics..."
            aria-label="Search topics"
            value={topicSearch}
            onChange={(e) => setTopicSearch(e.target.value)}
          />
          <Form.Select
            size="sm"
            className="sumsaar-input"
            style={{ width: 'auto' }}
            aria-label="Topic ranking"
            value={topicRankMode}
            onChange={(e) => setTopicRankMode(e.target.value)}
          >
            <option value="hot">Hot</option>
            <option value="top">Top</option>
            <option value="latest">Latest</option>
          </Form.Select>
        </div>
      </div>

      {searchQuery.trim() && (
        <div className="sumsaar-subpanel rounded-3 p-2 px-3 mb-3 d-flex justify-content-between align-items-center small">
          <span>
            <i className="bi bi-stars me-1" style={{ color: 'var(--accent-color)' }} />
            Hybrid RRF results for <strong>"{searchQuery}"</strong> (BM25 + pgvector cosine)
          </span>
          <span className="sumsaar-muted">{filtered.length} matched</span>
        </div>
      )}

      {paginated.length === 0 ? (
        <Card className="sumsaar-surface text-center p-5">
          <Card.Body>
            <i className="bi bi-inbox fs-2 sumsaar-muted d-block mb-2" />
            <div className="fw-semibold">No stories match the current filters</div>
            <div className="small sumsaar-muted mt-1">
              Try clearing your search query or adjusting excluded topics in Preferences.
            </div>
          </Card.Body>
        </Card>
      ) : (
        <>
          <Row className="g-3">
            {paginated.map((story) => (
              <Col xs={12} lg={6} key={story.id}>
                <Card className="sumsaar-card h-100 rounded-3 overflow-hidden">
                  {story.lead_image && (
                    <div className="position-relative sumsaar-clickable" onClick={() => onSelectStory(story)}>
                      <img
                        src={story.lead_image.url}
                        alt={story.lead_image.caption}
                        className="w-100 d-block"
                        style={{ height: '180px', objectFit: 'cover' }}
                      />
                      {story.lead_image.is_representational && (
                        <Badge
                          bg="dark"
                          className="position-absolute bottom-0 end-0 m-2 opacity-75"
                          style={{ fontSize: '0.68rem' }}
                        >
                          Representational · {story.lead_image.credit}
                        </Badge>
                      )}
                    </div>
                  )}
                  <Card.Body className="d-flex flex-column">
                    <div className="d-flex justify-content-between align-items-center gap-2 mb-2">
                      <div className="d-flex flex-wrap gap-1">
                        <Badge
                          bg={story.status === 'developing' ? 'warning' : 'success'}
                          text={story.status === 'developing' ? 'dark' : undefined}
                          className="text-uppercase"
                          style={{ fontSize: '0.68rem' }}
                        >
                          {story.status}
                        </Badge>
                        {story.topics.map((t) => (
                          <Badge
                            key={t}
                            bg="secondary"
                            className="fw-normal"
                            style={{ fontSize: '0.7rem' }}
                          >
                            {t}
                          </Badge>
                        ))}
                      </div>
                      <span className="small sumsaar-muted text-nowrap">{story.updated_at}</span>
                    </div>

                    <Card.Title
                      className="h5 fw-bold sumsaar-clickable mb-2"
                      onClick={() => onSelectStory(story)}
                    >
                      {story.headline}
                    </Card.Title>

                    <Card.Text className="sumsaar-muted small flex-grow-1 mb-3">
                      {story.summary}
                    </Card.Text>

                    <div
                      className="d-flex flex-wrap justify-content-between align-items-center gap-2 pt-2 border-top"
                      style={{ borderColor: 'var(--panel-border)' }}
                    >
                      <div className="d-flex align-items-center gap-3 small sumsaar-muted">
                        <span>
                          <i className="bi bi-diagram-3 me-1" />
                          {story.sources.length} sources
                        </span>
                        <span>
                          <i className="bi bi-clock me-1" />
                          {story.read_time}
                        </span>
                        {searchQuery.trim() && (
                          <span>
                            RRF: <strong>{story.rrf_score}</strong>
                          </span>
                        )}
                      </div>

                      <div className="d-flex align-items-center gap-1">
                        <Button
                          variant="outline-secondary"
                          size="sm"
                          onClick={() => onToggleLike(story.id)}
                          title="Like story"
                        >
                          <i className="bi bi-hand-thumbs-up me-1" />
                          {story.likes}
                        </Button>
                        <Button
                          variant={story.bookmarked ? 'primary' : 'outline-secondary'}
                          size="sm"
                          onClick={() => onToggleBookmark(story.id)}
                          title="Bookmark"
                        >
                          <i className={story.bookmarked ? 'bi bi-bookmark-fill' : 'bi bi-bookmark'} />
                        </Button>
                        <Button
                          variant={story.following ? 'info' : 'outline-secondary'}
                          size="sm"
                          onClick={() => onToggleFollowStory(story.id)}
                          title="Follow developing story"
                        >
                          <i className={story.following ? 'bi bi-bell-fill' : 'bi bi-bell'} />
                        </Button>
                        <Button
                          variant="primary"
                          size="sm"
                          onClick={() => onSelectStory(story)}
                        >
                          Read
                        </Button>
                      </div>
                    </div>
                  </Card.Body>
                </Card>
              </Col>
            ))}
          </Row>

          <div className="d-flex flex-wrap justify-content-between align-items-center gap-3 mt-4">
            <div className="d-flex align-items-center gap-2 small sumsaar-muted">
              <span>
                Showing {startIdx + 1}–{Math.min(startIdx + pageSize, filtered.length)} of{' '}
                {filtered.length} stories
              </span>
              <Form.Select
                size="sm"
                className="sumsaar-input"
                style={{ width: 'auto' }}
                value={pageSize}
                onChange={(e) => setPageSize(Number(e.target.value))}
                aria-label="Stories per page"
              >
                <option value={4}>4 / page</option>
                <option value={8}>8 / page</option>
                <option value={12}>12 / page</option>
              </Form.Select>
            </div>

            <Pagination size="sm" className="mb-0">
              <Pagination.Prev
                disabled={safePage <= 1}
                onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
              />
              {Array.from({ length: totalPages }, (_, idx) => idx + 1).map((page) => (
                <Pagination.Item
                  key={page}
                  active={page === safePage}
                  onClick={() => setCurrentPage(page)}
                >
                  {page}
                </Pagination.Item>
              ))}
              <Pagination.Next
                disabled={safePage >= totalPages}
                onClick={() => setCurrentPage((p) => Math.min(totalPages, p + 1))}
              />
            </Pagination>
          </div>
        </>
      )}
    </div>
  );
}
