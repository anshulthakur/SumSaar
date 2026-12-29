import { Badge, Card, Form, Table } from 'react-bootstrap';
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
}) {
  const rows = (liveEvents || []).map((ev) => ({
    id: ev.id,
    feed_id: ev.feed_id || '—',
    action: formatEventAction(ev),
    status: ev.outcome === 'ok' ? 'completed' : ev.outcome === 'dropped' ? 'dropped' : 'failed',
    duration: formatDuration(ev.duration_ms),
    created_at: formatRelativeTime(ev.created_at, '—'),
    created_iso: formatFullTimestamp(ev.created_at),
    detail: ev.detail || ev.error_code || '—',
  }));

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
            <Form.Select
              size="sm"
              className="sumsaar-input"
              style={{ width: 'auto' }}
              value={eventsQuery.stage || 'all'}
              onChange={(e) => setEventsQuery((p) => ({ ...p, stage: e.target.value, page: 1 }))}
              aria-label="Filter by stage"
            >
              <option value="all">All Stages</option>
              <option value="llm">LLM (Synthesis)</option>
              <option value="extract_facts">Extract Facts</option>
              <option value="reconcile">Reconcile Timeline</option>
              <option value="tldr">TL;DR</option>
              <option value="fetch">Fetch</option>
              <option value="extract">Extract</option>
              <option value="cluster">Cluster</option>
              <option value="archive">Archive</option>
            </Form.Select>
          }
        />
        <Table responsive hover className="align-middle mb-0">
          <thead>
            <tr>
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
