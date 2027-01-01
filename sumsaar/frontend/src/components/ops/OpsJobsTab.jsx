import { useState } from 'react';
import { Badge, Button, Card, Col, Form, Table } from 'react-bootstrap';
import { formatDuration, formatFullTimestamp, formatRelativeTime } from '../../utils/formatters';
import { ListFilterBar, ListPaginationBar } from '../ListToolbar';

export { formatDuration };

function formatEventAction(ev) {
  const stage = (ev.stage || '').toLowerCase();
  const detail = ev.detail || '';
  if (stage === 'llm') {
    if (detail.includes('StoryUpdater')) return 'LLM · StoryUpdater';
    if (detail.includes('Summarizer')) return 'LLM · Summarizer';
    if (detail.includes('FactExtractor')) return 'LLM · FactExtractor';
    return 'LLM';
  }
  if (stage === 'extract_facts') return 'LLM · Extract Facts';
  if (stage === 'reconcile') return 'LLM · Reconcile';
  if (stage === 'tldr') return 'LLM · TL;DR';
  if (stage === 'daily_brief') return 'LLM · Daily Brief';
  if (stage === 'dedup') return 'Dedup / Noise Gate';
  return stage ? stage.charAt(0).toUpperCase() + stage.slice(1) : '—';
}

function renderDetailWithLinks(detail, { onOpenCluster, onInspectRawArticle }) {
  if (!detail) return '—';
  const parts = String(detail).split(/(RawArticle #\d+|Cluster #\d+|Article #\d+)/g);
  return parts.map((part, idx) => {
    const rawMatch = part.match(/^RawArticle #(\d+)$/);
    if (rawMatch) {
      const rawId = Number(rawMatch[1]);
      return (
        <button
          key={idx}
          type="button"
          className="btn btn-link btn-sm p-0 align-baseline fw-semibold"
          onClick={() => onInspectRawArticle?.(rawId)}
          title={`Inspect cached RawArticle #${rawId}`}
        >
          {part}
        </button>
      );
    }
    const clusterMatch = part.match(/^Cluster #(\d+)$/);
    if (clusterMatch) {
      const clusterId = Number(clusterMatch[1]);
      return (
        <button
          key={idx}
          type="button"
          className="btn btn-link btn-sm p-0 align-baseline fw-semibold"
          onClick={() => onOpenCluster?.(clusterId)}
          title={`Open Cluster #${clusterId} in Workbench`}
        >
          {part}
        </button>
      );
    }
    const artMatch = part.match(/^Article #(\d+)$/);
    if (artMatch) {
      const artId = Number(artMatch[1]);
      return (
        <a
          key={idx}
          href={`/articles/${artId}`}
          target="_blank"
          rel="noopener noreferrer"
          className="fw-semibold"
          title={`Open Article #${artId} in Reader`}
        >
          {part}
        </a>
      );
    }
    return <span key={idx}>{part}</span>;
  });
}

export default function OpsJobsTab({
  liveEvents,
  eventsTotal,
  eventsQuery,
  setEventsQuery,
  onOpenCluster,
  onInspectRawArticle,
  onRescueRawArticle,
  onRetryEvents,
  setConfirmAction,
}) {
  const [selectedIds, setSelectedIds] = useState([]);
  const [queuePriority, setQueuePriority] = useState('immediate');
  const rows = (liveEvents || []).map((ev) => ({
    id: ev.id,
    feed_id: ev.feed_id || '—',
    action: formatEventAction(ev),
    status: ev.outcome === 'ok' ? 'completed' : ev.outcome === 'dropped' ? 'dropped' : 'failed',
    duration: formatDuration(ev.duration_ms),
    created_at: formatRelativeTime(ev.created_at, '—'),
    created_iso: formatFullTimestamp(ev.created_at),
    error_code: ev.error_code || '',
    detail: ev.detail || ev.error_code || '—',
    rawId: (() => {
      const m = String(ev.detail || '').match(/RawArticle #(\d+)/);
      return m ? Number(m[1]) : null;
    })(),
  }));

  const retryableVisibleIds = rows.filter((r) => r.rawId !== null).map((r) => r.id);
  const allVisibleSelected =
    retryableVisibleIds.length > 0 && retryableVisibleIds.every((id) => selectedIds.includes(id));

  const toggleSelect = (id) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  const toggleSelectAll = () => {
    if (allVisibleSelected) {
      setSelectedIds((prev) => prev.filter((id) => !retryableVisibleIds.includes(id)));
    } else {
      setSelectedIds((prev) => Array.from(new Set([...prev, ...retryableVisibleIds])));
    }
  };

  const noiseAuditActive = eventsQuery.q === 'noise_filtered';

  return (
    <Card className="sumsaar-surface rounded-3">
      <Card.Body>
        <ListFilterBar
          search={eventsQuery.q}
          onSearchChange={(q) => setEventsQuery((p) => ({ ...p, q, page: 1 }))}
          searchPlaceholder="Search #id, feed, stage, status, or detail..."
          sort={eventsQuery.sort}
          onSortChange={(sort) => setEventsQuery((p) => ({ ...p, sort, page: 1 }))}
          dateFrom={eventsQuery.dateFrom}
          onDateFromChange={(dateFrom) => setEventsQuery((p) => ({ ...p, dateFrom, page: 1 }))}
          dateTo={eventsQuery.dateTo}
          onDateToChange={(dateTo) => setEventsQuery((p) => ({ ...p, dateTo, page: 1 }))}
          extraFilters={
            <Col xs="auto" className="d-flex align-items-center gap-2">
              <Form.Select
                size="sm"
                className="sumsaar-input"
                style={{ width: 'auto' }}
                value={eventsQuery.stage || 'all'}
                onChange={(e) => setEventsQuery((p) => ({ ...p, stage: e.target.value, page: 1 }))}
                aria-label="Filter by stage"
              >
                <option value="all">All Stages</option>
                <option value="dedup">Dedup / Noise Gate</option>
                <option value="llm">LLM (Synthesis)</option>
                <option value="extract_facts">Extract Facts</option>
                <option value="reconcile">Reconcile Timeline</option>
                <option value="tldr">TL;DR</option>
                <option value="daily_brief">Daily Brief</option>
                <option value="fetch">Fetch</option>
                <option value="extract">Extract</option>
                <option value="cluster">Cluster</option>
                <option value="archive">Archive</option>
              </Form.Select>
              <Form.Select
                size="sm"
                className="sumsaar-input"
                style={{ width: 'auto' }}
                value={eventsQuery.outcome || 'all'}
                onChange={(e) => setEventsQuery((p) => ({ ...p, outcome: e.target.value, page: 1 }))}
                aria-label="Filter by outcome"
              >
                <option value="all">All Outcomes</option>
                <option value="error">Failed (Error)</option>
                <option value="dropped">Dropped</option>
                <option value="ok">Completed</option>
              </Form.Select>
              <Button
                size="sm"
                variant={noiseAuditActive ? 'warning' : 'outline-secondary'}
                onClick={() =>
                  setEventsQuery((p) => ({
                    ...p,
                    stage: noiseAuditActive ? 'all' : 'dedup',
                    q: noiseAuditActive ? '' : 'noise_filtered',
                    page: 1,
                  }))
                }
                title="Audit articles dropped by the proactive noise gate"
              >
                Noise Gate Drops
              </Button>
              <Form.Select
                size="sm"
                className="sumsaar-input"
                style={{ width: 'auto' }}
                value={queuePriority}
                onChange={(e) => setQueuePriority(e.target.value)}
                aria-label="Queue priority"
                title="Choose Immediate (front of queue) or Normal (shared background queue)"
              >
                <option value="immediate">Queue: Immediate</option>
                <option value="normal">Queue: Normal</option>
              </Form.Select>
              {onRetryEvents && selectedIds.length > 0 && (
                <Button
                  size="sm"
                  variant="primary"
                  onClick={() => {
                    onRetryEvents({ event_ids: selectedIds, priority: queuePriority });
                    setSelectedIds([]);
                  }}
                >
                  Retry Selected ({selectedIds.length})
                </Button>
              )}
              {onRetryEvents && (
                <Button
                  size="sm"
                  variant="outline-warning"
                  onClick={() => {
                    const run = (priority = queuePriority) =>
                      onRetryEvents({ mode: 'unsynthesized_48h', priority });
                    if (setConfirmAction) {
                      setConfirmAction({
                        title: 'Retry Unsynthesized Articles (48h)',
                        message:
                          'Re-queue all unsynthesized non-dropped RawArticles from the last 48 hours onto the llm queue?',
                        variant: 'warning',
                        confirmLabel: 'Queue Retries',
                        showPriorityToggle: true,
                        defaultPriority: 'normal',
                        onConfirm: run,
                      });
                    } else {
                      run(queuePriority);
                    }
                  }}
                >
                  Retry Unsynthesized (48h)
                </Button>
              )}
            </Col>
          }
        />
        <Table responsive hover className="align-middle mb-0">
          <thead>
            <tr>
              {onRetryEvents && (
                <th style={{ width: '28px' }}>
                  <Form.Check
                    type="checkbox"
                    aria-label="Select all retryable events"
                    checked={allVisibleSelected}
                    disabled={retryableVisibleIds.length === 0}
                    onChange={toggleSelectAll}
                  />
                </th>
              )}
              <th>Event</th>
              <th>Timestamp</th>
              <th>Action</th>
              <th>Status</th>
              <th>Duration</th>
              <th>Detail</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((job) => (
              <tr key={job.id}>
                {onRetryEvents && (
                  <td>
                    <Form.Check
                      type="checkbox"
                      aria-label={`Select event ${job.id}`}
                      checked={selectedIds.includes(job.id)}
                      disabled={job.rawId === null}
                      onChange={() => toggleSelect(job.id)}
                    />
                  </td>
                )}
                <td className="small font-monospace">
                  #{job.id} · feed:{job.feed_id}
                </td>
                <td className="small text-nowrap" title={job.created_iso}>
                  {job.created_at}
                </td>
                <td className="small fw-semibold">{job.action}</td>
                <td>
                  <Badge
                    bg={
                      job.status === 'completed'
                        ? 'success'
                        : job.status === 'dropped'
                        ? 'warning'
                        : job.status === 'running'
                        ? 'primary'
                        : 'danger'
                    }
                    text={job.status === 'dropped' ? 'dark' : undefined}
                  >
                    {job.status}
                  </Badge>
                </td>
                <td className="small text-nowrap">{job.duration}</td>
                <td className="small">
                  {renderDetailWithLinks(job.detail, { onOpenCluster, onInspectRawArticle })}
                  {onRescueRawArticle &&
                    job.error_code === 'noise_filtered' &&
                    job.rawId !== null && (
                      <Button
                        size="sm"
                        variant="outline-primary"
                        className="ms-2 py-0 px-2"
                        style={{ fontSize: '0.72rem' }}
                        onClick={() => onRescueRawArticle(job.rawId, queuePriority)}
                        title="False positive? Reprocess bypassing the noise gate"
                      >
                        Rescue
                      </Button>
                    )}
                  {onRetryEvents &&
                    job.status === 'failed' &&
                    job.rawId !== null && (
                      <Button
                        size="sm"
                        variant="outline-primary"
                        className="ms-2 py-0 px-2"
                        style={{ fontSize: '0.72rem' }}
                        onClick={() =>
                          onRetryEvents({ event_ids: [job.id], priority: queuePriority })
                        }
                        title={`Retry RawArticle #${job.rawId}`}
                      >
                        Retry
                      </Button>
                    )}
                </td>
              </tr>
            ))}
          </tbody>
        </Table>
        <ListPaginationBar
          page={eventsQuery.page}
          totalCount={eventsTotal || 0}
          pageSize={15}
          onPageChange={(page) => setEventsQuery((p) => ({ ...p, page }))}
        />
      </Card.Body>
    </Card>
  );
}
