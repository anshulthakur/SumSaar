import { Alert, Badge, Button, Col, Modal, Row, Tab, Table, Tabs } from 'react-bootstrap';
import { formatFullTimestamp, formatRelativeTime } from '../../utils/formatters';
import { ListFilterBar, ListPaginationBar } from '../ListToolbar';

export default function SourceInspectorModal({
  feed,
  onHide,
  inspectTab,
  setInspectTab,
  sourceArticles,
  sourceArticlesTotal,
  srcQuery,
  setSrcQuery,
  api,
  onSelectCachedSource,
}) {
  if (!feed) return null;

  return (
    <Modal show={Boolean(feed)} onHide={onHide} size="lg" centered>
      <Modal.Header closeButton>
        <Modal.Title className="h5 fw-bold">Source Telemetry: {feed.name}</Modal.Title>
      </Modal.Header>
      <Modal.Body>
        <div className="d-flex flex-wrap gap-2 mb-3">
          <Badge bg="secondary" className="text-uppercase">
            {feed.source_type}
          </Badge>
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
          <span className="small sumsaar-muted ms-auto">{feed.url}</span>
        </div>

        {feed.last_error && (
          <Alert variant="warning" className="py-2 small">
            <strong>Last Error:</strong> {feed.last_error}
          </Alert>
        )}

        <Row className="g-2 mb-3 text-center">
          {[
            ['Fetch OK', feed.stage_counts.fetch_ok],
            ['Fetch Err', feed.stage_counts.fetch_err],
            ['Staged OK', feed.stage_counts.staged_ok],
            ['Extract Drop', feed.stage_counts.extract_drop],
            ['Playwright', feed.stage_counts.playwright_fallback],
            ['Clustered', feed.stage_counts.clustered],
          ].map(([label, val]) => (
            <Col xs={4} sm={2} key={label}>
              <div className="sumsaar-subpanel rounded-2 p-2">
                <div className="small sumsaar-muted" style={{ fontSize: '0.7rem' }}>
                  {label}
                </div>
                <div className="fw-bold">{val}</div>
              </div>
            </Col>
          ))}
        </Row>

        <Tabs
          activeKey={inspectTab}
          onSelect={(k) => setInspectTab(k || 'items')}
          className="mb-3"
        >
          <Tab eventKey="items" title={`Fetched Data (${sourceArticlesTotal})`}>
            <ListFilterBar
              search={srcQuery.q}
              onSearchChange={(q) => setSrcQuery((p) => ({ ...p, q, page: 1 }))}
              searchPlaceholder="Filter by title or URL..."
              sort={srcQuery.sort}
              onSortChange={(sort) => setSrcQuery((p) => ({ ...p, sort, page: 1 }))}
              dateFrom={srcQuery.dateFrom}
              onDateFromChange={(dateFrom) => setSrcQuery((p) => ({ ...p, dateFrom, page: 1 }))}
              dateTo={srcQuery.dateTo}
              onDateToChange={(dateTo) => setSrcQuery((p) => ({ ...p, dateTo, page: 1 }))}
            />
            {sourceArticles.length === 0 ? (
              <div className="small sumsaar-muted py-2">
                No fetched RawArticles recorded for this source yet.
              </div>
            ) : (
              <Table size="sm" responsive hover className="align-middle mb-0">
                <thead>
                  <tr>
                    <th>Title</th>
                    <th>Fetched</th>
                    <th className="text-end">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {sourceArticles.map((art) => (
                    <tr key={art.id}>
                      <td className="small fw-semibold">
                        #{art.id} · {art.title || art.url}
                        {art.is_archived && (
                          <Badge bg="secondary" className="ms-2">
                            Archived
                          </Badge>
                        )}
                      </td>
                      <td className="small sumsaar-muted text-nowrap" title={formatFullTimestamp(art.fetched_at)}>
                        {formatRelativeTime(art.fetched_at, '—')}
                      </td>
                      <td className="text-end">
                        <div className="d-inline-flex gap-1">
                          <Button
                            size="sm"
                            variant="outline-primary"
                            onClick={() => {
                              api
                                .getRawArticle(art.id)
                                .then((full) => {
                                  onSelectCachedSource({
                                    id: art.id,
                                    raw_article_id: art.id,
                                    source_type: full.source_type,
                                    outlet: feed.name,
                                    title: full.source_data?.title || art.title,
                                    url: full.url,
                                    published_at: full.source_data?.date || '',
                                    fetched_at: new Date(full.fetched_at).toLocaleString(),
                                    l2_similarity: '—',
                                    ner_entities: [],
                                    cached_text: full.content || '',
                                  });
                                })
                                .catch(() => {});
                            }}
                          >
                            View Cached
                          </Button>
                          <Button
                            as="a"
                            href={art.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            size="sm"
                            variant="outline-secondary"
                          >
                            Original <i className="bi bi-box-arrow-up-right" />
                          </Button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </Table>
            )}
            <ListPaginationBar
              page={srcQuery.page}
              totalCount={sourceArticlesTotal}
              pageSize={10}
              onPageChange={(page) => setSrcQuery((p) => ({ ...p, page }))}
            />
          </Tab>

          <Tab eventKey="logs" title={`Pipeline Logs (${feed.recent_events.length})`}>
            {feed.recent_events.length === 0 ? (
              <div className="small sumsaar-muted py-2">No recent events recorded.</div>
            ) : (
              <Table size="sm" responsive className="mb-0">
                <thead>
                  <tr>
                    <th>When</th>
                    <th>Stage</th>
                    <th>Outcome</th>
                    <th>Detail</th>
                  </tr>
                </thead>
                <tbody>
                  {feed.recent_events.map((ev, idx) => (
                    <tr key={idx}>
                      <td className="small sumsaar-muted text-nowrap" title={ev.ts}>
                        {formatRelativeTime(ev.ts, ev.ts)}
                      </td>
                      <td className="small font-monospace">{ev.stage}</td>
                      <td>
                        <Badge
                          bg={
                            ev.outcome === 'ok'
                              ? 'success'
                              : ev.outcome === 'dropped'
                              ? 'warning'
                              : 'danger'
                          }
                          text={ev.outcome === 'dropped' ? 'dark' : undefined}
                        >
                          {ev.outcome}
                        </Badge>
                      </td>
                      <td className="small">{ev.detail}</td>
                    </tr>
                  ))}
                </tbody>
              </Table>
            )}
          </Tab>
        </Tabs>
      </Modal.Body>
      <Modal.Footer>
        <Button variant="outline-secondary" size="sm" onClick={onHide}>
          Close
        </Button>
      </Modal.Footer>
    </Modal>
  );
}
