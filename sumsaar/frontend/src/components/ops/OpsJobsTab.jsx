import { Badge, Card, Table } from 'react-bootstrap';
import { MOCK_LLM_JOBS } from '../../data/mockData';
import { ListFilterBar, ListPaginationBar } from '../ListToolbar';

export default function OpsJobsTab({
  liveEvents,
  eventsTotal,
  eventsQuery,
  setEventsQuery,
}) {
  const rows = liveEvents
    ? liveEvents.map((ev) => ({
        id: ev.id,
        raw_id: ev.feed_id || '—',
        action: ev.stage,
        status: ev.outcome === 'ok' ? 'completed' : 'failed',
        duration: ev.duration_ms ? `${ev.duration_ms}ms` : '—',
        detail: ev.detail || ev.error_code || '—',
      }))
    : MOCK_LLM_JOBS;

  return (
    <Card className="sumsaar-surface rounded-3">
      <Card.Body>
        <ListFilterBar
          search={eventsQuery.q}
          onSearchChange={(q) => setEventsQuery((p) => ({ ...p, q, page: 1 }))}
          searchPlaceholder="Search event detail..."
          sort={eventsQuery.sort}
          onSortChange={(sort) => setEventsQuery((p) => ({ ...p, sort, page: 1 }))}
          dateFrom={eventsQuery.dateFrom}
          onDateFromChange={(dateFrom) => setEventsQuery((p) => ({ ...p, dateFrom, page: 1 }))}
          dateTo={eventsQuery.dateTo}
          onDateToChange={(dateTo) => setEventsQuery((p) => ({ ...p, dateTo, page: 1 }))}
        />
        <Table responsive hover className="align-middle mb-0">
          <thead>
            <tr>
              <th>Event</th>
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
                  #{job.id} · raw:{job.raw_id}
                </td>
                <td className="small fw-semibold">{job.action}</td>
                <td>
                  <Badge
                    bg={
                      job.status === 'completed'
                        ? 'success'
                        : job.status === 'running'
                        ? 'primary'
                        : 'danger'
                    }
                  >
                    {job.status}
                  </Badge>
                </td>
                <td className="small">{job.duration}</td>
                <td className="small">{job.detail}</td>
              </tr>
            ))}
          </tbody>
        </Table>
        <ListPaginationBar
          page={eventsQuery.page}
          totalCount={liveEvents ? eventsTotal : MOCK_LLM_JOBS.length}
          pageSize={15}
          onPageChange={(page) => setEventsQuery((p) => ({ ...p, page }))}
        />
      </Card.Body>
    </Card>
  );
}
