import { useState } from 'react';
import { Alert, Badge, Button, Card, Col, Form, InputGroup, ListGroup, Modal, Row, Spinner, Table } from 'react-bootstrap';
import { formatDuration, formatFullTimestamp, formatRelativeTime } from '../../utils/formatters';
import { ListFilterBar, ListPaginationBar } from '../ListToolbar';

function resolveHints(cfg = {}) {
  let contentMode = cfg?.content_mode;
  if (!contentMode) {
    if (cfg?.feed_type === 'title') contentMode = 'blurb';
    else if (cfg?.feed_type === 'story') contentMode = 'full';
    else contentMode = 'auto';
  }
  const renderMode = cfg?.render_mode || 'auto';
  return { contentMode, renderMode };
}

export default function OpsSourcesTab({
  feeds,
  apiConnected = false,
  api = null,
  onOpenInspector,
  onTriggerFeedFetch,
  onBulkAction,
  onToggleFeedStatus,
  onAddSource,
  onEditSource,
  onDeleteSource,
  setConfirmAction,
  notify,
}) {
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);
  const [selectedIds, setSelectedIds] = useState([]);
  const [showModal, setShowModal] = useState(false);
  const [editingId, setEditingId] = useState(null);
  const [discovering, setDiscovering] = useState(false);
  const [discoveryResult, setDiscoveryResult] = useState(null);
  const [formState, setFormState] = useState({
    name: '',
    source_type: 'rss',
    url: '',
    rate_limit_rpm: 30,
    content_mode: 'blurb',
    render_mode: 'auto',
  });

  const PAGE_SIZE = 10;
  const q = search.trim().toLowerCase();
  const filtered = feeds.filter(
    (f) =>
      !q ||
      f.name.toLowerCase().includes(q) ||
      f.url.toLowerCase().includes(q) ||
      (f.source_type || '').toLowerCase().includes(q)
  );
  const paged = filtered.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);

  const toggleSelect = (id) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  const allPageSelected = paged.length > 0 && paged.every((f) => selectedIds.includes(f.id));
  const toggleSelectAllPage = () => {
    const pageIds = paged.map((f) => f.id);
    if (allPageSelected) {
      setSelectedIds((prev) => prev.filter((id) => !pageIds.includes(id)));
    } else {
      setSelectedIds((prev) => Array.from(new Set([...prev, ...pageIds])));
    }
  };

  return (
    <>
      <Card className="sumsaar-surface rounded-3">
        <Card.Body>
          <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
            <div className="small sumsaar-muted">
              DB-backed `DataSource` registry with per-source rate limits
            </div>
            <div className="d-flex flex-wrap gap-2">
              {selectedIds.length > 0 && (
                <>
                  <Button
                    size="sm"
                    variant="outline-primary"
                    onClick={() => {
                      onBulkAction?.(selectedIds, 'fetch');
                      setSelectedIds([]);
                    }}
                  >
                    Fetch Selected ({selectedIds.length})
                  </Button>
                  <Button
                    size="sm"
                    variant="outline-warning"
                    onClick={() =>
                      setConfirmAction({
                        title: 'Pause Selected Sources',
                        message: `Pause ingestion for ${selectedIds.length} selected source(s)?`,
                        variant: 'warning',
                        confirmLabel: 'Pause Selected',
                        onConfirm: () => {
                          onBulkAction?.(selectedIds, 'pause');
                          setSelectedIds([]);
                        },
                      })
                    }
                  >
                    Pause Selected ({selectedIds.length})
                  </Button>
                </>
              )}
              <Button
                size="sm"
                variant="primary"
                onClick={() => {
                  setEditingId(null);
                  setDiscoveryResult(null);
                  setFormState({
                    name: '',
                    source_type: 'rss',
                    url: '',
                    rate_limit_rpm: 30,
                    content_mode: 'blurb',
                    render_mode: 'auto',
                  });
                  setShowModal(true);
                }}
              >
                <i className="bi bi-plus-lg me-1" />
                Add Source
              </Button>
            </div>
          </div>

          <ListFilterBar
            search={search}
            onSearchChange={(val) => {
              setSearch(val);
              setPage(1);
            }}
            searchPlaceholder="Search sources by name, URL, or type..."
          />

          <Table responsive hover className="align-middle mb-0">
            <thead>
              <tr>
                <th style={{ width: '32px' }}>
                  <Form.Check
                    type="checkbox"
                    checked={allPageSelected}
                    onChange={toggleSelectAllPage}
                    aria-label="Select all sources on page"
                  />
                </th>
                <th>Feed</th>
                <th>Type</th>
                <th>Health</th>
                <th>24h Funnel</th>
                <th>Errors / Drops</th>
                <th>Latency</th>
                <th className="text-end">Controls</th>
              </tr>
            </thead>
            <tbody>
              {paged.map((feed) => (
                <tr key={feed.id}>
                  <td>
                    <Form.Check
                      type="checkbox"
                      checked={selectedIds.includes(feed.id)}
                      onChange={() => toggleSelect(feed.id)}
                      aria-label={`Select ${feed.name}`}
                    />
                  </td>
                  <td>
                    <div
                      className="fw-semibold sumsaar-clickable"
                      style={{ color: 'var(--accent-color)' }}
                      onClick={() => onOpenInspector(feed, 'items')}
                    >
                      {feed.name}
                    </div>
                    <div
                      className="small sumsaar-muted"
                      title={formatFullTimestamp(feed.last_watermark_iso)}
                    >
                      {feed.status} · {feed.last_watermark_iso ? formatRelativeTime(feed.last_watermark_iso, 'Never') : feed.last_fetch}
                    </div>
                  </td>
                  <td>
                    <div className="d-flex flex-wrap gap-1">
                      <Badge bg="secondary" className="text-uppercase">
                        {feed.source_type || 'rss'}
                      </Badge>
                      {(() => {
                        const { contentMode, renderMode } = resolveHints(feed.config);
                        return (
                          <>
                            <Badge bg="info" text="dark">
                              {contentMode}
                            </Badge>
                            {renderMode !== 'auto' && (
                              <Badge bg="warning" text="dark" className="text-uppercase">
                                {renderMode}
                              </Badge>
                            )}
                          </>
                        );
                      })()}
                    </div>
                  </td>
                  <td>
                    <Badge
                      bg={
                        feed.health === 'healthy'
                          ? 'success'
                          : feed.health === 'degraded'
                          ? 'warning'
                          : 'danger'
                      }
                      text={feed.health === 'degraded' ? 'dark' : undefined}
                    >
                      {feed.health}
                    </Badge>
                  </td>
                  <td className="small font-monospace">
                    {feed.stage_counts.fetch_ok} → {feed.stage_counts.staged_ok} →{' '}
                    {feed.stage_counts.clustered}
                  </td>
                  <td className="small">
                    {feed.error_breakdown.length === 0 ? (
                      <span className="sumsaar-muted">None</span>
                    ) : (
                      <div className="d-flex flex-wrap gap-1">
                        {feed.error_breakdown.map((err, i) => (
                          <Badge key={i} bg="secondary" className="fw-normal">
                            {err}
                          </Badge>
                        ))}
                      </div>
                    )}
                  </td>
                  <td className="small text-nowrap">
                    {formatDuration(feed.avg_latency_ms)}
                  </td>
                  <td className="text-end">
                    <div className="d-inline-flex gap-1">
                      <Button
                        size="sm"
                        variant="outline-info"
                        onClick={() => onOpenInspector(feed, 'items')}
                      >
                        Explore
                      </Button>
                      <Button
                        size="sm"
                        variant="outline-primary"
                        disabled={feed.status === 'blacklisted'}
                        onClick={() => {
                          onTriggerFeedFetch(feed.id);
                          notify(`Queued ingestion fetch for ${feed.name}`);
                        }}
                      >
                        Fetch
                      </Button>
                      <Button
                        size="sm"
                        variant="outline-secondary"
                        onClick={() => {
                          if (feed.status === 'active') {
                            setConfirmAction({
                              title: 'Pause DataSource',
                              message: `Pause ingestion for "${feed.name}"?`,
                              variant: 'warning',
                              confirmLabel: 'Pause',
                              onConfirm: () => onToggleFeedStatus(feed.id, 'paused'),
                            });
                          } else {
                            onToggleFeedStatus(feed.id, 'active');
                          }
                        }}
                      >
                        {feed.status === 'active' ? 'Pause' : 'Resume'}
                      </Button>
                      <Button
                        size="sm"
                        variant="outline-secondary"
                        onClick={() => {
                          const { contentMode, renderMode } = resolveHints(feed.config);
                          setEditingId(feed.id);
                          setDiscoveryResult(null);
                          setFormState({
                            name: feed.name,
                            source_type: feed.source_type || 'rss',
                            url: feed.url,
                            rate_limit_rpm: feed.rate_limit_rpm || 30,
                            content_mode: contentMode,
                            render_mode: renderMode,
                          });
                          setShowModal(true);
                        }}
                      >
                        Edit
                      </Button>
                      <Button
                        size="sm"
                        variant="outline-danger"
                        onClick={() => {
                          if (feed.status === 'blacklisted') {
                            onToggleFeedStatus(feed.id, 'active');
                          } else {
                            setConfirmAction({
                              title: 'Blacklist DataSource',
                              message: `Blacklist "${feed.name}"? Ingestion for this source will stop until unbanned.`,
                              confirmLabel: 'Blacklist',
                              onConfirm: () => {
                                onToggleFeedStatus(feed.id, 'blacklisted');
                                notify(`Blacklisted "${feed.name}"`);
                              },
                            });
                          }
                        }}
                      >
                        {feed.status === 'blacklisted' ? 'Unban' : 'Blacklist'}
                      </Button>
                      <Button
                        size="sm"
                        variant="danger"
                        onClick={() =>
                          setConfirmAction({
                            title: 'Delete DataSource',
                            message: `Permanently delete "${feed.name}" (${feed.url})? This cannot be undone.`,
                            confirmLabel: 'Delete',
                            onConfirm: () => {
                              onDeleteSource?.(feed.id);
                              notify(`Deleted DataSource "${feed.name}"`);
                            },
                          })
                        }
                      >
                        <i className="bi bi-trash" />
                      </Button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </Table>

          <ListPaginationBar
            page={page}
            totalCount={filtered.length}
            pageSize={PAGE_SIZE}
            onPageChange={setPage}
          />
        </Card.Body>
      </Card>

      <Modal
        show={showModal}
        onHide={() => {
          setShowModal(false);
          setEditingId(null);
        }}
        centered
      >
        <Modal.Header closeButton>
          <Modal.Title className="h5 fw-bold">
            {editingId ? 'Edit DataSource' : 'Add DataSource'}
          </Modal.Title>
        </Modal.Header>
        <Modal.Body>
          <Form className="d-flex flex-column gap-3">
            <Form.Group>
              <Form.Label className="small mb-1">Name</Form.Label>
              <Form.Control
                size="sm"
                className="sumsaar-input"
                placeholder="e.g. Reuters Tech RSS"
                value={formState.name}
                onChange={(e) => setFormState((s) => ({ ...s, name: e.target.value }))}
              />
            </Form.Group>
            <Row className="g-2">
              <Col xs={6}>
                <Form.Group>
                  <Form.Label className="small mb-1">Source Type</Form.Label>
                  <Form.Select
                    size="sm"
                    className="sumsaar-input"
                    value={formState.source_type}
                    onChange={(e) => setFormState((s) => ({ ...s, source_type: e.target.value }))}
                  >
                    <option value="rss">RSS</option>
                    <option value="reddit">Reddit</option>
                    <option value="twitter">Twitter</option>
                    <option value="web">Web</option>
                  </Form.Select>
                </Form.Group>
              </Col>
              <Col xs={6}>
                <Form.Group>
                  <Form.Label className="small mb-1">Rate Limit (RPM)</Form.Label>
                  <Form.Control
                    size="sm"
                    type="number"
                    className="sumsaar-input"
                    value={formState.rate_limit_rpm}
                    onChange={(e) =>
                      setFormState((s) => ({ ...s, rate_limit_rpm: Number(e.target.value) }))
                    }
                  />
                </Form.Group>
              </Col>
            </Row>
            <Form.Group>
              <Form.Label className="small mb-1">Feed / Source URL</Form.Label>
              <InputGroup size="sm">
                <Form.Control
                  className="sumsaar-input"
                  placeholder="https://..."
                  value={formState.url}
                  onChange={(e) => setFormState((s) => ({ ...s, url: e.target.value }))}
                />
                {apiConnected && api?.discoverSource && (
                  <Button
                    variant="outline-primary"
                    disabled={discovering || !formState.url.trim()}
                    onClick={() => {
                      setDiscovering(true);
                      setDiscoveryResult(null);
                      api
                        .discoverSource(formState.url.trim())
                        .then((res) => {
                          setDiscoveryResult(res);
                          if (res?.suggested_name && !formState.name.trim()) {
                            setFormState((s) => ({ ...s, name: res.suggested_name }));
                          }
                        })
                        .catch(() =>
                          setDiscoveryResult({
                            status: 'unreachable',
                            detail: 'Discovery request failed.',
                            discovered_feeds: [],
                          })
                        )
                        .finally(() => setDiscovering(false));
                    }}
                  >
                    {discovering ? (
                      <>
                        <Spinner animation="border" size="sm" className="me-1" />
                        Probing...
                      </>
                    ) : (
                      'Discover'
                    )}
                  </Button>
                )}
              </InputGroup>
            </Form.Group>

            {discoveryResult && (
              <div className="sumsaar-subpanel rounded-2 p-2">
                <div className="small fw-semibold mb-1">{discoveryResult.detail}</div>
                {discoveryResult.status === 'feeds_found' &&
                  (discoveryResult.discovered_feeds || []).length > 0 && (
                    <ListGroup variant="flush">
                      {discoveryResult.discovered_feeds.map((df) => (
                        <ListGroup.Item
                          key={df.url}
                          className="px-0 py-1 bg-transparent d-flex justify-content-between align-items-center gap-2"
                          style={{ color: 'var(--text-color)', borderColor: 'var(--panel-border)' }}
                        >
                          <div className="small text-truncate">
                            <strong>{df.title}</strong>{' '}
                            <span className="sumsaar-muted">
                              ({df.type.toUpperCase()} · {df.entry_count} items · {df.suggested_content_mode})
                            </span>
                            <div className="sumsaar-muted text-truncate" style={{ fontSize: '0.72rem' }}>
                              {df.url}
                            </div>
                          </div>
                          <Button
                            size="sm"
                            variant="outline-success"
                            onClick={() =>
                              setFormState((s) => ({
                                ...s,
                                name: s.name.trim() || df.title,
                                url: df.url,
                                source_type: 'rss',
                                content_mode: df.suggested_content_mode || 'blurb',
                                render_mode: discoveryResult.recommended_render_mode || 'auto',
                              }))
                            }
                          >
                            Use
                          </Button>
                        </ListGroup.Item>
                      ))}
                    </ListGroup>
                  )}
                {discoveryResult.status === 'web_only' && (
                  <div className="d-flex justify-content-between align-items-center gap-2 mt-1">
                    <span className="small sumsaar-muted">
                      Use direct Web scraping ({discoveryResult.recommended_render_mode?.toUpperCase()})?
                    </span>
                    <Button
                      size="sm"
                      variant="outline-primary"
                      onClick={() =>
                        setFormState((s) => ({
                          ...s,
                          source_type: 'web',
                          content_mode: 'blurb',
                          render_mode: discoveryResult.recommended_render_mode || 'auto',
                        }))
                      }
                    >
                      Use Web Mode
                    </Button>
                  </div>
                )}
                {discoveryResult.status === 'unreachable' && (
                  <Alert variant="warning" className="py-1 px-2 mb-0 mt-1 small">
                    Could not auto-discover feeds for this URL.
                  </Alert>
                )}
              </div>
            )}
            <Row className="g-2">
              <Col xs={6}>
                <Form.Group>
                  <Form.Label className="small mb-1">Feed Content</Form.Label>
                  <Form.Select
                    size="sm"
                    className="sumsaar-input"
                    aria-label="Feed Content Mode"
                    value={formState.content_mode}
                    onChange={(e) =>
                      setFormState((s) => ({ ...s, content_mode: e.target.value }))
                    }
                  >
                    <option value="blurb">Blurb / Title only (fetch link)</option>
                    <option value="full">Full article in RSS</option>
                    <option value="auto">Auto (≥250 chars heuristic)</option>
                  </Form.Select>
                </Form.Group>
              </Col>
              <Col xs={6}>
                <Form.Group>
                  <Form.Label className="small mb-1">Page Rendering</Form.Label>
                  <Form.Select
                    size="sm"
                    className="sumsaar-input"
                    aria-label="Page Rendering Mode"
                    value={formState.render_mode}
                    onChange={(e) =>
                      setFormState((s) => ({ ...s, render_mode: e.target.value }))
                    }
                  >
                    <option value="auto">Auto (SSR then Playwright)</option>
                    <option value="ssr">SSR / Static HTML only</option>
                    <option value="js">JS / SPA (Playwright direct)</option>
                  </Form.Select>
                </Form.Group>
              </Col>
            </Row>
          </Form>
        </Modal.Body>
        <Modal.Footer>
          <Button variant="outline-secondary" size="sm" onClick={() => setShowModal(false)}>
            Cancel
          </Button>
          <Button
            variant="primary"
            size="sm"
            disabled={!formState.name.trim() || !formState.url.trim()}
            onClick={() => {
              const existingFeed = editingId ? feeds.find((f) => f.id === editingId) : null;
              const payload = {
                name: formState.name,
                source_type: formState.source_type,
                url: formState.url,
                rate_limit_rpm: formState.rate_limit_rpm,
                config: {
                  ...(existingFeed?.config || {}),
                  content_mode: formState.content_mode,
                  render_mode: formState.render_mode,
                },
              };
              if (editingId) {
                onEditSource?.(editingId, payload);
                notify(`Updated DataSource "${formState.name}"`);
              } else {
                onAddSource?.(payload);
                notify(`Added DataSource "${formState.name}"`);
              }
              setFormState({
                name: '',
                source_type: 'rss',
                url: '',
                rate_limit_rpm: 30,
                content_mode: 'blurb',
                render_mode: 'auto',
              });
              setEditingId(null);
              setShowModal(false);
            }}
          >
            {editingId ? 'Update Source' : 'Save Source'}
          </Button>
        </Modal.Footer>
      </Modal>
    </>
  );
}
