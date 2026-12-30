import { Fragment, useState } from 'react';
import { Badge, Button, Card, Col, Form, ListGroup, Modal, Pagination, Row, Tab, Tabs } from 'react-bootstrap';
import { api } from '../api/client';
import CachedSourceModal from './CachedSourceModal';
import { trackEvent } from '../utils/analytics';

function renderInlineWithCitations(text, onCitationClick, allowFormatting = true) {
  const pattern = allowFormatting
    ? /(\[\d+\]|\*\*[^*]+\*\*|\*[^*]+\*)/g
    : /(\[\d+\])/g;
  const parts = String(text || '').split(pattern);
  return parts.map((part, idx) => {
    const citMatch = part.match(/^\[(\d+)\]$/);
    if (citMatch) {
      const sourceIdx = Number(citMatch[1]);
      return (
        <button
          key={idx}
          type="button"
          className="sumsaar-citation border-0"
          onClick={() => onCitationClick(sourceIdx)}
          title={`Open cached source [${sourceIdx}]`}
        >
          [{sourceIdx}]
        </button>
      );
    }
    if (allowFormatting && part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return (
        <strong key={idx}>
          {renderInlineWithCitations(part.slice(2, -2), onCitationClick, false)}
        </strong>
      );
    }
    if (allowFormatting && part.startsWith('*') && part.endsWith('*') && part.length > 2) {
      return (
        <em key={idx}>
          {renderInlineWithCitations(part.slice(1, -1), onCitationClick, false)}
        </em>
      );
    }
    return <Fragment key={idx}>{part}</Fragment>;
  });
}

function renderArticleBlock(block, idx, onCitationClick, onFlagBlock, isFlagged = false) {
  const trimmed = String(block || '').trim();
  const headingMatch = trimmed.match(/^(#{1,6})\s+(.+)$/);
  if (headingMatch) {
    const level = headingMatch[1].length;
    const text = headingMatch[2].trim();
    const Tag = level <= 2 ? 'h3' : level === 3 ? 'h4' : 'h5';
    const cls = level <= 2 ? 'h4 fw-bold mt-4 mb-2' : level === 3 ? 'h5 fw-bold mt-3 mb-2' : 'h6 fw-bold mt-3 mb-2';
    return (
      <Tag key={idx} className={cls}>
        {renderInlineWithCitations(text, onCitationClick)}
      </Tag>
    );
  }

  const lines = trimmed.split('\n').map((l) => l.trim()).filter(Boolean);
  let contentNode = null;
  if (lines.length > 0 && lines.every((l) => /^[-*]\s+/.test(l))) {
    contentNode = (
      <ul className="mb-0 ps-4 flex-grow-1">
        {lines.map((l, i) => (
          <li key={i} className="mb-1">
            {renderInlineWithCitations(l.replace(/^[-*]\s+/, ''), onCitationClick)}
          </li>
        ))}
      </ul>
    );
  } else if (lines.length > 0 && lines.every((l) => /^\d+\.\s+/.test(l))) {
    contentNode = (
      <ol className="mb-0 ps-4 flex-grow-1">
        {lines.map((l, i) => (
          <li key={i} className="mb-1">
            {renderInlineWithCitations(l.replace(/^\d+\.\s+/, ''), onCitationClick)}
          </li>
        ))}
      </ol>
    );
  } else {
    contentNode = (
      <p className="mb-0 flex-grow-1">
        {renderInlineWithCitations(trimmed, onCitationClick)}
      </p>
    );
  }

  return (
    <div key={idx} className="d-flex align-items-start gap-2 mb-3">
      {contentNode}
      {onFlagBlock && (
        <Button
          size="sm"
          variant={isFlagged ? 'warning' : 'link'}
          className={`p-1 flex-shrink-0 ${isFlagged ? '' : 'sumsaar-muted'}`}
          style={{ fontSize: '0.75rem' }}
          onClick={() => onFlagBlock({ target_type: 'summary', target_index: idx, target_excerpt: trimmed })}
          aria-label={`Flag summary section ${idx + 1} as inaccurate`}
          title={isFlagged ? 'Flagged as inaccurate' : 'Flag section as inaccurate'}
          disabled={isFlagged}
        >
          <i className={`bi ${isFlagged ? 'bi-flag-fill' : 'bi-flag'}`} />
        </Button>
      )}
    </div>
  );
}

function TimelineList({ items, sources, onCitationClick, onFlagFact, flaggedKeys, offset = 0 }) {
  if (!items || items.length === 0) {
    return <div className="small sumsaar-muted py-2">No timeline events extracted yet.</div>;
  }
  return (
    <ListGroup variant="flush">
      {items.map((fact, idx) => {
        const factIdx = offset + idx;
        const isFlagged = Boolean(flaggedKeys?.has(`timeline:${factIdx}`));
        const matchedSrc = (sources || []).find(
          (s) => s.url === fact.source || s.outlet === fact.source
        );
        return (
          <ListGroup.Item
            key={idx}
            className="px-0 py-2 bg-transparent"
            style={{ color: 'var(--text-color)', borderColor: 'var(--panel-border)' }}
          >
            <div className="d-flex justify-content-between align-items-start gap-2">
              <span className="fw-semibold small">{fact.entity}</span>
              <div className="d-flex align-items-center gap-1">
                {!String(fact.timestamp || '').trim() && (
                  <Badge bg="secondary" style={{ fontSize: '0.62rem' }}>
                    Context
                  </Badge>
                )}
                {fact.conflict_resolved && (
                  <Badge bg="info" text="dark" style={{ fontSize: '0.65rem' }}>
                    Updated
                  </Badge>
                )}
                {onFlagFact && (
                  <Button
                    size="sm"
                    variant={isFlagged ? 'warning' : 'link'}
                    className={`p-0 px-1 ${isFlagged ? '' : 'sumsaar-muted'}`}
                    style={{ fontSize: '0.72rem' }}
                    onClick={() =>
                      onFlagFact({
                        target_type: 'timeline',
                        target_index: factIdx,
                        target_excerpt: `${fact.entity || ''}: ${fact.value || ''}`.trim(),
                      })
                    }
                    aria-label={`Flag timeline item ${factIdx + 1} as inaccurate`}
                    title={isFlagged ? 'Flagged as inaccurate' : 'Flag timeline item as inaccurate'}
                    disabled={isFlagged}
                  >
                    <i className={`bi ${isFlagged ? 'bi-flag-fill' : 'bi-flag'}`} />
                  </Button>
                )}
              </div>
            </div>
            <div className="mt-1">{fact.value}</div>
            <div className="small sumsaar-muted mt-1 d-flex flex-wrap align-items-center gap-1">
              {matchedSrc ? (
                <button
                  type="button"
                  className="btn btn-link btn-sm p-0 align-baseline"
                  onClick={() => onCitationClick(matchedSrc.id)}
                  title={`Jump to source [${matchedSrc.id}]`}
                >
                  [{matchedSrc.id}] {matchedSrc.outlet}
                </button>
              ) : (
                <span>{fact.source || '—'}</span>
              )}
              {fact.timestamp ? <span>· {fact.timestamp}</span> : null}
            </div>
          </ListGroup.Item>
        );
      })}
    </ListGroup>
  );
}

export default function ArticleDetail({
  story,
  onBack,
  onToggleLike,
  onToggleDownvote,
  onToggleBookmark,
  onToggleFollowStory,
  onSelectStory,
  isAdmin = false,
  timelinePageSize,
  onTimelinePageSizeChange,
  onFlagInaccuracy,
}) {
  const [highlightedSourceId, setHighlightedSourceId] = useState(null);
  const [mainTab, setMainTab] = useState('briefing');
  const [activeTab, setActiveTab] = useState('timeline');
  const [showUndatedContext, setShowUndatedContext] = useState(true);
  const [cachedSource, setCachedSource] = useState(null);
  const [flagDraft, setFlagDraft] = useState(null);
  const [flagReason, setFlagReason] = useState('');
  const [flagSubmitting, setFlagSubmitting] = useState(false);
  const [flaggedKeys, setFlaggedKeys] = useState(() => new Set());
  const [localTimelinePageSize, setLocalTimelinePageSize] = useState(10);
  const [mainTimelinePage, setMainTimelinePage] = useState(1);
  const [sidebarPage, setSidebarPage] = useState({ timeline: 1, sources: 1, media: 1 });
  const SIDEBAR_PAGE_SIZE = 5;
  const effectiveTimelinePageSize = timelinePageSize || localTimelinePageSize;

  const handleTimelineSizeChange = (val) => {
    const next = Number(val) || 10;
    setLocalTimelinePageSize(next);
    setMainTimelinePage(1);
    setSidebarPage((p) => ({ ...p, timeline: 1 }));
    onTimelinePageSizeChange?.(next);
  };

  const getPageSize = (tabKey) =>
    tabKey === 'timeline' ? effectiveTimelinePageSize : SIDEBAR_PAGE_SIZE;

  const handleCitationClick = (sourceId) => {
    setHighlightedSourceId(sourceId);
    setActiveTab('sources');
    const idx = story.sources.findIndex((s) => s.id === sourceId);
    if (idx >= 0) {
      setSidebarPage((p) => ({ ...p, sources: Math.floor(idx / SIDEBAR_PAGE_SIZE) + 1 }));
    }
    if (typeof document !== 'undefined') {
      setTimeout(() => {
        const el = document.getElementById(`source-ref-${sourceId}`);
        if (el && typeof el.scrollIntoView === 'function') {
          el.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }
      }, 60);
    }
  };

  const handleOpenFlagModal = (draft) => {
    setFlagDraft(draft);
    setFlagReason('');
  };

  const handleSubmitFlag = async (e) => {
    e.preventDefault();
    if (!flagDraft) return;
    setFlagSubmitting(true);
    const payload = { ...flagDraft, reason: flagReason.trim() };
    try {
      if (onFlagInaccuracy) {
        await onFlagInaccuracy(story.id, payload);
      } else {
        await api.flagArticleInaccuracy(story.id, payload);
      }
      setFlaggedKeys((prev) => {
        const next = new Set(prev);
        next.add(`${flagDraft.target_type}:${flagDraft.target_index}`);
        return next;
      });
      setFlagDraft(null);
      setFlagReason('');
    } catch {
      setFlagDraft(null);
    } finally {
      setFlagSubmitting(false);
    }
  };

  const renderSidebarPagination = (tabKey, totalItems) => {
    const totalPages = Math.max(1, Math.ceil(totalItems / getPageSize(tabKey)));
    if (totalPages <= 1) return null;
    const current = Math.min(sidebarPage[tabKey] || 1, totalPages);
    return (
      <div className="d-flex justify-content-between align-items-center mt-2 pt-2 border-top" style={{ borderColor: 'var(--panel-border)' }}>
        <span className="small sumsaar-muted">
          Page {current}/{totalPages}
        </span>
        <Pagination size="sm" className="mb-0">
          <Pagination.Prev
            disabled={current <= 1}
            onClick={() => setSidebarPage((p) => ({ ...p, [tabKey]: Math.max(1, current - 1) }))}
          />
          <Pagination.Next
            disabled={current >= totalPages}
            onClick={() => setSidebarPage((p) => ({ ...p, [tabKey]: Math.min(totalPages, current + 1) }))}
          />
        </Pagination>
      </div>
    );
  };

  const allFacts = story.facts_timeline || [];
  const datedFacts = allFacts.filter((f) => String(f.timestamp || '').trim());
  const datedFactsCount = datedFacts.length;
  const undatedFactsCount = allFacts.length - datedFactsCount;
  const visibleFacts = showUndatedContext ? allFacts : datedFacts;

  const mainTotalPages = Math.max(1, Math.ceil(visibleFacts.length / effectiveTimelinePageSize));
  const safeMainPage = Math.min(mainTimelinePage, mainTotalPages);
  const mainTimelineSlice = visibleFacts.slice(
    (safeMainPage - 1) * effectiveTimelinePageSize,
    safeMainPage * effectiveTimelinePageSize
  );

  const sidebarTimelineSlice = datedFacts.slice(
    ((sidebarPage.timeline || 1) - 1) * effectiveTimelinePageSize,
    (sidebarPage.timeline || 1) * effectiveTimelinePageSize
  );
  const sourcesSlice = (story.sources || []).slice(
    ((sidebarPage.sources || 1) - 1) * SIDEBAR_PAGE_SIZE,
    (sidebarPage.sources || 1) * SIDEBAR_PAGE_SIZE
  );
  const mediaSources = (story.sources || []).filter((s) => s.image);
  const mediaSlice = mediaSources.slice(
    ((sidebarPage.media || 1) - 1) * SIDEBAR_PAGE_SIZE,
    (sidebarPage.media || 1) * SIDEBAR_PAGE_SIZE
  );

  return (
    <div>
      <div className="mb-3">
        <Button variant="outline-secondary" size="sm" onClick={onBack}>
          <i className="bi bi-arrow-left me-1" />
          Back to Feed
        </Button>
      </div>

      <Row className="g-4">
        <Col xs={12} lg={8}>
          <Card className="sumsaar-surface rounded-3 p-2 p-md-4">
            <Card.Body>
              <div className="d-flex flex-wrap align-items-center gap-2 mb-3">
                <Badge
                  bg={story.status === 'developing' ? 'warning' : 'success'}
                  text={story.status === 'developing' ? 'dark' : undefined}
                  className="text-uppercase"
                >
                  {story.status}
                </Badge>
                {story.topics.map((t) => (
                  <Badge key={t} bg="secondary" className="fw-normal">
                    {t}
                  </Badge>
                ))}
                <span className="small sumsaar-muted ms-auto">
                  {isAdmin ? `Cluster #${story.cluster_id} · ` : ''}Updated {story.updated_at}
                </span>
              </div>

              <h1 className="h2 fw-bold mb-3">{story.headline}</h1>

              {story.lead_image && (
                <figure className="mb-4">
                  <div className="position-relative rounded-3 overflow-hidden">
                    <img
                      src={story.lead_image.url}
                      alt={story.lead_image.caption}
                      className="w-100 d-block"
                      style={{ maxHeight: '360px', objectFit: 'cover' }}
                    />
                    {story.lead_image.is_representational && (
                      <Badge
                        bg="dark"
                        className="position-absolute top-0 end-0 m-2 opacity-75"
                      >
                        Representational Image
                      </Badge>
                    )}
                  </div>
                  <figcaption className="small sumsaar-muted mt-2">
                    {story.lead_image.caption} — Credit: {story.lead_image.credit}
                  </figcaption>
                </figure>
              )}

              <div className="d-flex flex-wrap gap-2 mb-4 pb-3 border-bottom" style={{ borderColor: 'var(--panel-border)' }}>
                <Button
                  variant={story.liked ? 'primary' : 'outline-secondary'}
                  size="sm"
                  onClick={() => onToggleLike(story.id)}
                >
                  <i className={story.liked ? 'bi bi-hand-thumbs-up-fill me-1' : 'bi bi-hand-thumbs-up me-1'} />
                  Like ({story.likes})
                </Button>
                <Button
                  variant={story.downvoted ? 'danger' : 'outline-secondary'}
                  size="sm"
                  onClick={() => onToggleDownvote?.(story.id)}
                  aria-label="Downvote story"
                >
                  <i className={story.downvoted ? 'bi bi-hand-thumbs-down-fill me-1' : 'bi bi-hand-thumbs-down me-1'} />
                  Downvote ({story.downvotes || 0})
                </Button>
                <Button
                  variant={story.bookmarked ? 'primary' : 'outline-secondary'}
                  size="sm"
                  onClick={() => onToggleBookmark(story.id)}
                >
                  <i className={story.bookmarked ? 'bi bi-bookmark-fill me-1' : 'bi bi-bookmark me-1'} />
                  {story.bookmarked ? 'Saved' : 'Bookmark'}
                </Button>
                <Button
                  variant={story.following ? 'info' : 'outline-secondary'}
                  size="sm"
                  onClick={() => onToggleFollowStory(story.id)}
                >
                  <i className={story.following ? 'bi bi-bell-fill me-1' : 'bi bi-bell me-1'} />
                  {story.following ? 'Following Story' : 'Follow Updates'}
                </Button>
              </div>

              <Tabs
                activeKey={mainTab}
                onSelect={(k) => setMainTab(k || 'briefing')}
                className="mb-3"
              >
                <Tab eventKey="briefing" title="Briefing">
                  {story.tldr && (
                    <div
                      className="rounded-3 p-3 mb-3 border"
                      style={{
                        backgroundColor: 'var(--bg-color)',
                        borderColor: 'var(--panel-border)',
                        color: 'var(--text-color)',
                      }}
                    >
                      <div className="small fw-bold text-uppercase sumsaar-muted mb-1">TL;DR</div>
                      <div className="small mb-0">{story.tldr}</div>
                    </div>
                  )}

                  <div className="sumsaar-article-body">
                    {story.paragraphs.map((p, idx) =>
                      renderArticleBlock(
                        p,
                        idx,
                        handleCitationClick,
                        handleOpenFlagModal,
                        flaggedKeys.has(`summary:${idx}`)
                      )
                    )}
                  </div>

                  <div
                    className="mt-4 pt-3 border-top small sumsaar-muted"
                    style={{ borderColor: 'var(--panel-border)' }}
                  >
                    <i className="bi bi-robot me-1" />
                    AI-synthesized briefing from linked primary sources; verify critical details with the
                    linked sources in the sidebar.
                  </div>
                </Tab>

                <Tab eventKey="timeline" title={`Timeline (${allFacts.length})`}>
                  <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
                    <span className="small sumsaar-muted">
                      {datedFactsCount} dated · {undatedFactsCount} context
                    </span>
                    <div className="d-flex align-items-center gap-2">
                      {undatedFactsCount > 0 && (
                        <Button
                          size="sm"
                          variant={showUndatedContext ? 'outline-secondary' : 'outline-primary'}
                          onClick={() => {
                            setShowUndatedContext((v) => !v);
                            setMainTimelinePage(1);
                          }}
                        >
                          {showUndatedContext
                            ? 'Hide context'
                            : `Show context (+${undatedFactsCount})`}
                        </Button>
                      )}
                      <Form.Select
                        size="sm"
                        aria-label="Timeline items per page"
                        className="sumsaar-input"
                        style={{ width: 'auto' }}
                        value={effectiveTimelinePageSize}
                        onChange={(e) => handleTimelineSizeChange(e.target.value)}
                      >
                        {[5, 10, 20, 50].map((sz) => (
                          <option key={sz} value={sz}>
                            {sz} / page
                          </option>
                        ))}
                      </Form.Select>
                    </div>
                  </div>

                  <TimelineList
                    items={mainTimelineSlice}
                    sources={story.sources}
                    onCitationClick={handleCitationClick}
                    onFlagFact={handleOpenFlagModal}
                    flaggedKeys={flaggedKeys}
                    offset={(safeMainPage - 1) * effectiveTimelinePageSize}
                  />

                  {mainTotalPages > 1 && (
                    <div
                      className="d-flex justify-content-between align-items-center mt-3 pt-2 border-top"
                      style={{ borderColor: 'var(--panel-border)' }}
                    >
                      <span className="small sumsaar-muted">
                        Page {safeMainPage}/{mainTotalPages}
                      </span>
                      <Pagination size="sm" className="mb-0">
                        <Pagination.Prev
                          disabled={safeMainPage <= 1}
                          onClick={() => setMainTimelinePage((p) => Math.max(1, p - 1))}
                        />
                        <Pagination.Next
                          disabled={safeMainPage >= mainTotalPages}
                          onClick={() =>
                            setMainTimelinePage((p) => Math.min(mainTotalPages, p + 1))
                          }
                        />
                      </Pagination>
                    </div>
                  )}
                </Tab>
              </Tabs>
            </Card.Body>
          </Card>

          {Array.isArray(story.related_stories) && story.related_stories.length > 0 && (
            <Card className="sumsaar-surface rounded-3 mt-3">
              <Card.Body>
                <Card.Title className="h6 fw-bold mb-2">
                  <i className="bi bi-link-45deg me-1" />
                  Possibly Related Developing Stories
                </Card.Title>
                <ListGroup variant="flush">
                  {story.related_stories.map((rel) => (
                    <ListGroup.Item
                      key={rel.id}
                      action
                      onClick={() => onSelectStory?.(rel.id)}
                      className="px-2 py-2 bg-transparent d-flex justify-content-between align-items-center gap-2"
                      style={{ color: 'var(--text-color)', borderColor: 'var(--panel-border)' }}
                    >
                      <div className="small fw-semibold">{rel.headline}</div>
                      <div className="d-flex align-items-center gap-1 flex-shrink-0">
                        <Badge bg="secondary">{rel.source_count} src</Badge>
                        {isAdmin && (
                          <Badge bg="info" text="dark">
                            {Math.round((rel.similarity || 0) * 100)}%
                          </Badge>
                        )}
                      </div>
                    </ListGroup.Item>
                  ))}
                </ListGroup>
              </Card.Body>
            </Card>
          )}
        </Col>

        <Col xs={12} lg={4}>
          <Card className="sumsaar-surface rounded-3">
            <Card.Body>
              <Tabs
                activeKey={activeTab}
                onSelect={(k) => setActiveTab(k || 'timeline')}
                className="mb-3 flex-nowrap"
                style={{ fontSize: '0.84rem' }}
              >
                <Tab eventKey="timeline" title={`Timeline (${datedFacts.length})`}>
                  <TimelineList
                    items={sidebarTimelineSlice}
                    sources={story.sources}
                    onCitationClick={handleCitationClick}
                  />
                  {renderSidebarPagination('timeline', datedFacts.length)}
                </Tab>

                <Tab eventKey="sources" title={`Sources (${story.sources.length})`}>
                  <ListGroup variant="flush">
                    {sourcesSlice.map((src) => (
                      <ListGroup.Item
                        key={src.id}
                        id={`source-ref-${src.id}`}
                        className="px-2 py-2 rounded-2 mb-2"
                        style={{
                          backgroundColor:
                            highlightedSourceId === src.id ? 'var(--accent-soft)' : 'transparent',
                          color: 'var(--text-color)',
                          borderColor:
                            highlightedSourceId === src.id ? 'var(--accent-color)' : 'var(--panel-border)',
                          borderWidth: '1px',
                          borderStyle: 'solid',
                        }}
                      >
                        <div className="d-flex justify-content-between align-items-center small">
                          <div className="d-flex align-items-center gap-1">
                            <strong>
                              [{src.id}] {src.outlet}
                            </strong>
                            <Badge bg="secondary" className="text-uppercase" style={{ fontSize: '0.62rem' }}>
                              {src.source_type || 'rss'}
                            </Badge>
                          </div>
                          {isAdmin && <Badge bg="secondary">L2: {src.l2_similarity}</Badge>}
                        </div>
                        <div className="small mt-1">{src.title}</div>
                        <div className="small sumsaar-muted mt-1">{src.published_at}</div>
                        <div className="d-flex flex-wrap gap-2 mt-2">
                          {isAdmin && (
                            <Button
                              size="sm"
                              variant="outline-primary"
                              onClick={() => setCachedSource(src)}
                            >
                              <i className="bi bi-file-text me-1" />
                              Cached Entry
                            </Button>
                          )}
                          <Button
                            as="a"
                            href={src.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            size="sm"
                            variant={isAdmin ? 'outline-secondary' : 'outline-primary'}
                            onClick={() =>
                              trackEvent('outbound_publisher_click', {
                                cluster_id: story.cluster_id,
                                outlet: src.outlet || 'unknown',
                              })
                            }
                          >
                            {isAdmin ? 'Original' : `Read at ${src.outlet || 'Publisher'}`}{' '}
                            <i className="bi bi-box-arrow-up-right ms-1" />
                          </Button>
                        </div>
                      </ListGroup.Item>
                    ))}
                  </ListGroup>
                  {renderSidebarPagination('sources', story.sources.length)}
                </Tab>

                <Tab eventKey="media" title={`Media (${mediaSources.length})`}>
                  {mediaSources.length === 0 ? (
                    <div className="small sumsaar-muted py-2">No source images extracted for this story.</div>
                  ) : (
                    <>
                      <div className="d-flex flex-column gap-3">
                        {mediaSlice.map((s) => (
                          <div
                            key={`media-${s.id}`}
                            className="rounded-2 overflow-hidden"
                            style={{ border: '1px solid var(--panel-border)' }}
                          >
                            <img
                              src={s.image.url}
                              alt={s.image.caption}
                              className="w-100 d-block"
                              style={{ height: '130px', objectFit: 'cover' }}
                            />
                            <div className="p-2 small">
                              <div className="d-flex justify-content-between align-items-center mb-1">
                                <strong>{s.outlet}</strong>
                                {s.image.is_representational && (
                                  <Badge bg="warning" text="dark" style={{ fontSize: '0.65rem' }}>
                                    Representational
                                  </Badge>
                                )}
                              </div>
                              <div className="sumsaar-muted">{s.image.caption}</div>
                            </div>
                          </div>
                        ))}
                      </div>
                      {renderSidebarPagination('media', mediaSources.length)}
                    </>
                  )}
                </Tab>
              </Tabs>
            </Card.Body>
          </Card>
        </Col>
      </Row>

      <CachedSourceModal
        source={cachedSource}
        show={Boolean(cachedSource)}
        onHide={() => setCachedSource(null)}
        isAdmin={isAdmin}
      />

      <Modal show={Boolean(flagDraft)} onHide={() => setFlagDraft(null)} centered contentClassName="sumsaar-modal">
        <Form onSubmit={handleSubmitFlag}>
          <Modal.Header closeButton>
            <Modal.Title className="h6 fw-bold">Flag Potential Inaccuracy</Modal.Title>
          </Modal.Header>
          <Modal.Body className="d-flex flex-column gap-2">
            <div className="small sumsaar-muted">
              Target: <strong>{flagDraft?.target_type === 'timeline' ? 'Timeline Item' : 'Summary Section'}</strong>
            </div>
            {flagDraft?.target_excerpt && (
              <div className="sumsaar-subpanel rounded-2 p-2 small">
                {flagDraft.target_excerpt.slice(0, 220)}
                {flagDraft.target_excerpt.length > 220 ? '…' : ''}
              </div>
            )}
            <Form.Group>
              <Form.Label className="small mb-1">Reason / What seems inaccurate? (optional)</Form.Label>
              <Form.Control
                size="sm"
                className="sumsaar-input"
                placeholder="e.g., Wrong date, misattributed quote, outdated figure"
                value={flagReason}
                onChange={(e) => setFlagReason(e.target.value)}
              />
            </Form.Group>
          </Modal.Body>
          <Modal.Footer>
            <Button size="sm" variant="outline-secondary" onClick={() => setFlagDraft(null)}>
              Cancel
            </Button>
            <Button size="sm" variant="warning" type="submit" disabled={flagSubmitting}>
              {flagSubmitting ? 'Submitting...' : 'Submit Flag'}
            </Button>
          </Modal.Footer>
        </Form>
      </Modal>
    </div>
  );
}
