import { useEffect, useMemo, useState } from 'react';
import { Badge, Button, ButtonGroup, Card, Col, Form, Pagination, Row } from 'react-bootstrap';
import { ARTICLE_SORT_OPTIONS, REGION_OPTIONS, VALID_PAGE_SIZES } from '../constants/preferences';
import { ALL_TOPICS, storyMatchesTopic } from '../constants/topics';
import StoryCard from './StoryCard';
import StoryGrid from './StoryGrid';

export default function ReaderFeed({
  isAdmin = false,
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
  onToggleFollowTopic,
  onToggleExcludeTopic,
  onSelectStory,
  onToggleLike,
  onToggleDownvote,
  onToggleBookmark,
  onToggleFollowStory,
  pageSize: controlledPageSize,
  setPageSize: setControlledPageSize,
  sortOrder: controlledSortOrder,
  setSortOrder: setControlledSortOrder,
  wireMode: controlledWireMode,
  setWireMode: setControlledWireMode,
  dateFrom: controlledDateFrom,
  setDateFrom: setControlledDateFrom,
  dateTo: controlledDateTo,
  setDateTo: setControlledDateTo,
  serverPage = 1,
  serverTotalCount = 0,
  onServerPageChange,
  dailyBrief = null,
  homeCountry = '',
  onHomeCountryChange,
  onOpenFullBrief,
  onSelectBriefArticle,
}) {
  const [currentPage, setCurrentPage] = useState(1);
  const [localPageSize, setLocalPageSize] = useState(8);
  const pageSize = controlledPageSize ?? localPageSize;
  const setPageSize = setControlledPageSize ?? setLocalPageSize;
  const [localSortOrder, setLocalSortOrder] = useState('last_modified');
  const sortOrder = controlledSortOrder ?? localSortOrder;
  const setSortOrder = setControlledSortOrder ?? setLocalSortOrder;
  const [localWireMode, setLocalWireMode] = useState('all');
  const wireMode = controlledWireMode ?? localWireMode;
  const setWireMode = setControlledWireMode ?? setLocalWireMode;
  const [localDateFrom, setLocalDateFrom] = useState('');
  const dateFrom = controlledDateFrom ?? localDateFrom;
  const setDateFrom = setControlledDateFrom ?? setLocalDateFrom;
  const [localDateTo, setLocalDateTo] = useState('');
  const dateTo = controlledDateTo ?? localDateTo;
  const setDateTo = setControlledDateTo ?? setLocalDateTo;
  const [topicSearch, setTopicSearch] = useState('');
  const [topicRankMode, setTopicRankMode] = useState('hot');
  const [briefCollapsed, setBriefCollapsed] = useState(() => {
    if (typeof window === 'undefined') return false;
    return localStorage.getItem('sumsaar-brief-collapsed') === '1';
  });

  const toggleBriefCollapsed = () => {
    setBriefCollapsed((prev) => {
      const next = !prev;
      if (typeof window !== 'undefined') {
        localStorage.setItem('sumsaar-brief-collapsed', next ? '1' : '0');
      }
      return next;
    });
  };

  const rankedTopics = useMemo(() => {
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

    return Array.from(topicStatsMap.values())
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
  }, [stories, availableTopics, topicRankMode]);

  const topicQ = topicSearch.trim().toLowerCase();
  let visibleTopics = topicQ
    ? rankedTopics.filter((t) => t.toLowerCase().includes(topicQ)).slice(0, topTopicsCount)
    : rankedTopics.slice(0, topTopicsCount);
  if (selectedTopic !== 'All' && !visibleTopics.includes(selectedTopic)) {
    visibleTopics = [selectedTopic, ...visibleTopics];
  }

  const filtered = useMemo(
    () =>
      stories
        .filter((s) => {
          if (excludedTopics.some((t) => storyMatchesTopic(s, t))) return false;
          if (selectedTopic !== 'All' && !storyMatchesTopic(s, selectedTopic)) return false;
          if (statusFilter !== 'all' && s.status !== statusFilter) return false;
          if (wireMode === 'multi' && (s.sources?.length || 0) < 2) return false;
          if (wireMode === 'wires' && (s.sources?.length || 0) !== 1) return false;
          if (
            feedMode === 'following' &&
            !s.following &&
            !followedTopics.some((t) => storyMatchesTopic(s, t))
          ) {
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
        }),
    [
      stories,
      excludedTopics,
      selectedTopic,
      statusFilter,
      wireMode,
      feedMode,
      followedTopics,
      dateFrom,
      dateTo,
      searchQuery,
      sortOrder,
    ]
  );

  const isServerPaginated = Boolean(onServerPageChange && serverTotalCount > 0 && !searchQuery.trim());
  const totalCount = isServerPaginated ? serverTotalCount : filtered.length;
  const totalPages = Math.max(1, Math.ceil(totalCount / pageSize));
  const safePage = Math.min(isServerPaginated ? serverPage : currentPage, totalPages);
  const startIdx = (safePage - 1) * pageSize;
  const paginated = isServerPaginated ? filtered : filtered.slice(startIdx, startIdx + pageSize);
  const goToPage = (p) => {
    const clamped = Math.max(1, Math.min(totalPages, p));
    if (isServerPaginated) onServerPageChange(clamped);
    else setCurrentPage(clamped);
    if (typeof window !== 'undefined' && typeof window.scrollTo === 'function') {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  };

  const pageNumbers = (() => {
    if (totalPages <= 7) return Array.from({ length: totalPages }, (_, i) => i + 1);
    const set = new Set([1, totalPages, safePage - 1, safePage, safePage + 1]);
    return Array.from(set)
      .filter((p) => p >= 1 && p <= totalPages)
      .sort((a, b) => a - b);
  })();

  useEffect(() => {
    setCurrentPage(1);
  }, [selectedTopic, statusFilter, feedMode, wireMode, searchQuery, pageSize, sortOrder, dateFrom, dateTo]);

  const showTopicalSections =
    feedMode === 'following' && !searchQuery.trim() && selectedTopic === 'All';

  const followedPostStories = showTopicalSections
    ? filtered.filter((s) => s.following).slice(0, 4)
    : [];

  const topicalSections = showTopicalSections
    ? followedTopics.map((topic) => ({
        topic,
        items: filtered.filter((s) => storyMatchesTopic(s, topic)).slice(0, 4),
      }))
    : [];

  const renderStoryCard = (story) => (
    <StoryCard
      key={story.id}
      story={story}
      isAdmin={isAdmin}
      searchQuery={searchQuery}
      onSelectStory={onSelectStory}
      onToggleLike={onToggleLike}
      onToggleDownvote={onToggleDownvote}
      onToggleBookmark={onToggleBookmark}
      onToggleFollowStory={onToggleFollowStory}
    />
  );

  const briefItems =
    feedMode === 'following' && (dailyBrief?.personalized_highlights || []).length > 0
      ? dailyBrief.personalized_highlights.slice(0, 3)
      : null;
  const briefBullets = (dailyBrief?.overview_bullets || []).slice(0, 3);
  const showBriefBanner = Boolean(
    dailyBrief && (briefItems?.length || briefBullets.length) && !searchQuery.trim()
  );

  return (
    <div>
      {showBriefBanner && (
        <Card className="sumsaar-surface rounded-3 mb-3">
          <Card.Body className="py-2 px-3">
            <div className="d-flex flex-wrap justify-content-between align-items-center gap-2">
              <div className="d-flex align-items-center gap-2">
                <i className="bi bi-binoculars" />
                <span className="fw-bold small">
                  {feedMode === 'following'
                    ? "Today's Brief — For You & Your Region"
                    : dailyBrief.headline || "Today's Brief"}
                </span>
                {dailyBrief.user_country && (
                  <Badge bg="info" text="dark" className="fw-normal">
                    {dailyBrief.user_country}
                  </Badge>
                )}
              </div>
              <div className="d-flex flex-wrap align-items-center gap-2">
                {onHomeCountryChange && (
                  <Form.Select
                    size="sm"
                    className="sumsaar-input py-0"
                    style={{ width: 'auto', fontSize: '0.78rem' }}
                    value={homeCountry}
                    onChange={(e) => onHomeCountryChange(e.target.value)}
                    aria-label="Brief Region"
                  >
                    {REGION_OPTIONS.map((opt) => (
                      <option key={opt.value || 'global'} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </Form.Select>
                )}
                {onOpenFullBrief && (
                  <Button
                    size="sm"
                    variant="link"
                    className="p-0 text-decoration-none small"
                    onClick={onOpenFullBrief}
                  >
                    Open Full Brief →
                  </Button>
                )}
                <Button
                  size="sm"
                  variant="outline-secondary"
                  className="py-0 px-2"
                  onClick={toggleBriefCollapsed}
                  aria-expanded={!briefCollapsed}
                >
                  {briefCollapsed ? 'Show' : 'Hide'}
                </Button>
              </div>
            </div>
            {!briefCollapsed && (
              <div className="mt-2 pt-2 border-top" style={{ borderColor: 'var(--panel-border)' }}>
                {briefItems ? (
                  <Row className="g-2">
                    {briefItems.map((it) => (
                      <Col key={it.article_id} xs={12} md={4}>
                        <div
                          className="sumsaar-subpanel rounded-2 p-2 h-100 sumsaar-clickable"
                          onClick={() => onSelectBriefArticle?.(it.article_id)}
                        >
                          <div className="d-flex flex-wrap gap-1 mb-1">
                            {(it.relevance_reasons || []).slice(0, 2).map((r) => (
                              <Badge key={r} bg="primary" className="fw-normal" style={{ fontSize: '0.65rem' }}>
                                {r}
                              </Badge>
                            ))}
                            <Badge bg="secondary" className="fw-normal ms-auto" style={{ fontSize: '0.65rem' }}>
                              {it.sources_count} src
                            </Badge>
                          </div>
                          <div className="small fw-semibold">{it.headline}</div>
                        </div>
                      </Col>
                    ))}
                  </Row>
                ) : (
                  <ul className="mb-0 ps-3 small d-flex flex-column gap-1">
                    {briefBullets.map((b, idx) => (
                      <li key={idx}>{b.text}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </Card.Body>
        </Card>
      )}
      <Row className="align-items-center g-2 mb-3">
        <Col xs={12} md="auto" className="d-flex flex-wrap gap-2">
          <ButtonGroup size="sm">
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
          <ButtonGroup size="sm" aria-label="Wire mode filter">
            <Button
              variant={wireMode === 'all' ? 'secondary' : 'outline-secondary'}
              onClick={() => setWireMode('all')}
            >
              All
            </Button>
            <Button
              variant={wireMode === 'multi' ? 'secondary' : 'outline-secondary'}
              onClick={() => setWireMode('multi')}
            >
              Developing (2+)
            </Button>
            <Button
              variant={wireMode === 'wires' ? 'secondary' : 'outline-secondary'}
              onClick={() => setWireMode('wires')}
            >
              Fresh Wires (1)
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
        {selectedTopic !== 'All' && onToggleFollowTopic && (
          <div className="d-flex align-items-center gap-1">
            <Button
              size="sm"
              variant={followedTopics.includes(selectedTopic) ? 'success' : 'outline-success'}
              className="rounded-pill px-2"
              onClick={() => onToggleFollowTopic(selectedTopic)}
            >
              <i
                className={`bi ${
                  followedTopics.includes(selectedTopic) ? 'bi-check2' : 'bi-plus'
                } me-1`}
              />
              {followedTopics.includes(selectedTopic)
                ? `Following ${selectedTopic}`
                : `Follow ${selectedTopic}`}
            </Button>
            {onToggleExcludeTopic && (
              <Button
                size="sm"
                variant={excludedTopics.includes(selectedTopic) ? 'danger' : 'outline-secondary'}
                className="rounded-pill px-2"
                onClick={() => onToggleExcludeTopic(selectedTopic)}
                title={`Mute ${selectedTopic}`}
              >
                <i className="bi bi-eye-slash" />
              </Button>
            )}
          </div>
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
            {isAdmin ? (
              <>
                Hybrid RRF results for <strong>&quot;{searchQuery}&quot;</strong> (BM25 + pgvector cosine)
              </>
            ) : (
              <>
                Search results for <strong>&quot;{searchQuery}&quot;</strong>
              </>
            )}
          </span>
          <span className="sumsaar-muted">{filtered.length} matched</span>
        </div>
      )}

      {showTopicalSections ? (
        <div className="d-flex flex-column gap-4">
          {followedPostStories.length > 0 && (
            <section>
              <div className="d-flex justify-content-between align-items-center mb-2">
                <h3 className="h5 fw-bold mb-0">
                  <i className="bi bi-bell-fill me-2 text-info" />
                  Followed Developing Stories
                </h3>
                <Badge bg="secondary">{followedPostStories.length}</Badge>
              </div>
              <Row className="g-3">{followedPostStories.map(renderStoryCard)}</Row>
            </section>
          )}

          {topicalSections.length === 0 && followedPostStories.length === 0 ? (
            <Card className="sumsaar-surface text-center p-4">
              <Card.Body>
                <div className="fw-semibold">No followed topics or stories yet</div>
                <div className="small sumsaar-muted mt-1">
                  Follow any topic from the topic bar above or in your Profile page.
                </div>
              </Card.Body>
            </Card>
          ) : (
            topicalSections.map((sec) => (
              <section key={sec.topic}>
                <div className="d-flex justify-content-between align-items-center mb-2">
                  <h3 className="h5 fw-bold mb-0">
                    <i className="bi bi-bookmark-star me-2 text-primary" />
                    {sec.topic}
                  </h3>
                  <Button
                    size="sm"
                    variant="outline-primary"
                    onClick={() => {
                      setFeedMode('all');
                      setSelectedTopic(sec.topic);
                    }}
                  >
                    View all {sec.topic} →
                  </Button>
                </div>
                {sec.items.length === 0 ? (
                  <div className="sumsaar-subpanel rounded-3 p-3 small sumsaar-muted">
                    No stories currently tagged with &ldquo;{sec.topic}&rdquo;.
                  </div>
                ) : (
                  <Row className="g-3">{sec.items.map(renderStoryCard)}</Row>
                )}
              </section>
            ))
          )}
        </div>
      ) : paginated.length === 0 ? (
        <StoryGrid
          stories={[]}
          emptyTitle="No stories match the current filters"
          emptySubtitle="Try clearing your search query or adjusting followed/excluded topics in Profile."
        />
      ) : (
        <>
          <StoryGrid
            stories={paginated}
            isAdmin={isAdmin}
            searchQuery={searchQuery}
            onSelectStory={onSelectStory}
            onToggleLike={onToggleLike}
            onToggleDownvote={onToggleDownvote}
            onToggleBookmark={onToggleBookmark}
            onToggleFollowStory={onToggleFollowStory}
          />

          <div className="d-flex flex-wrap justify-content-between align-items-center gap-3 mt-4">
            <div className="d-flex align-items-center gap-2 small sumsaar-muted">
              <span>
                Showing {startIdx + 1}–{Math.min(startIdx + paginated.length, totalCount)} of{' '}
                {totalCount} stories
              </span>
              <Form.Select
                size="sm"
                className="sumsaar-input"
                style={{ width: 'auto' }}
                value={pageSize}
                onChange={(e) => {
                  setPageSize(Number(e.target.value));
                  if (onServerPageChange) onServerPageChange(1);
                }}
                aria-label="Stories per page"
              >
                {VALID_PAGE_SIZES.map((sz) => (
                  <option key={sz} value={sz}>
                    {sz} / page
                  </option>
                ))}
              </Form.Select>
            </div>

            <div className="d-flex flex-wrap align-items-center gap-2">
              <Pagination size="sm" className="mb-0">
                <Pagination.Prev
                  disabled={safePage <= 1}
                  onClick={() => goToPage(safePage - 1)}
                />
                {pageNumbers.map((page, idx) => (
                  <Pagination.Item
                    key={page}
                    active={page === safePage}
                    onClick={() => goToPage(page)}
                  >
                    {idx > 0 && page - pageNumbers[idx - 1] > 1 ? `… ${page}` : page}
                  </Pagination.Item>
                ))}
                <Pagination.Next
                  disabled={safePage >= totalPages}
                  onClick={() => goToPage(safePage + 1)}
                />
              </Pagination>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
