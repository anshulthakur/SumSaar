import { Badge, Button, ButtonGroup, Card, Col, Row, Table } from 'react-bootstrap';

const UMAMI_DASHBOARD_URL = import.meta.env.VITE_UMAMI_DASHBOARD_URL || 'http://localhost:3010';

export default function OpsAnalyticsTab({
  liveKeywords,
  liveFeedback,
  analyticsTimeframe,
  setAnalyticsTimeframe,
  setConfirmAction,
  onPruneCluster,
}) {
  const rows = (liveKeywords || []).map((row) => ({
    keyword: `${row.entity_type}: ${row.entity}`,
    count: row.count,
    trend: 'live',
  }));
  const downvotedTopics = liveFeedback?.topics || [];
  const downvotedClusters = liveFeedback?.clusters || [];

  return (
    <div className="d-flex flex-column gap-3">
      <div className="d-flex flex-wrap justify-content-between align-items-center gap-2">
        <span className="small sumsaar-muted">
          Track downvoted topics &amp; clusters to prune noisy feeds and tune ingestion.
        </span>
        <div className="d-flex align-items-center gap-2">
          <a
            href={UMAMI_DASHBOARD_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="btn btn-outline-secondary btn-sm"
          >
            <i className="bi bi-graph-up me-1" />
            Umami Web Analytics
          </a>
          <ButtonGroup size="sm" aria-label="Analytics timeframe">
            {['24h', '7d', '30d', '90d'].map((tf) => (
              <Button
                key={tf}
                variant={analyticsTimeframe === tf ? 'primary' : 'outline-secondary'}
                onClick={() => setAnalyticsTimeframe(tf)}
              >
                {tf}
              </Button>
            ))}
          </ButtonGroup>
        </div>
      </div>

      <Row className="g-3">
        <Col lg={5}>
          <Card className="sumsaar-surface rounded-3 h-100">
            <Card.Body>
              <Card.Title className="h6 fw-bold mb-3">
                Most Downvoted Topics ({analyticsTimeframe})
              </Card.Title>
              <Table responsive hover size="sm" className="mb-0">
                <thead>
                  <tr>
                    <th>Topic</th>
                    <th>Downvotes</th>
                    <th>Likes</th>
                    <th>Ratio</th>
                    <th title="Downvoted clusters / total active clusters in window">Clusters</th>
                    <th title="Bayesian-smoothed corpus-weighted score">Score</th>
                  </tr>
                </thead>
                <tbody>
                  {downvotedTopics.length === 0 ? (
                    <tr>
                      <td colSpan={6} className="text-center sumsaar-muted py-3">
                        No downvoted topics in this window.
                      </td>
                    </tr>
                  ) : (
                    downvotedTopics.map((row) => (
                      <tr key={row.topic}>
                        <td className="fw-semibold">{row.topic}</td>
                        <td>
                          <Badge bg="danger">{row.downvotes}</Badge>
                        </td>
                        <td>{row.likes}</td>
                        <td>{Math.round((row.downvote_ratio || 0) * 100)}%</td>
                        <td>
                          {row.clusters}/{row.total_clusters ?? row.clusters}
                        </td>
                        <td>
                          <Badge bg="secondary">{row.score ?? row.downvote_ratio ?? 0}</Badge>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </Table>
            </Card.Body>
          </Card>
        </Col>

        <Col lg={7}>
          <Card className="sumsaar-surface rounded-3 h-100">
            <Card.Body>
              <Card.Title className="h6 fw-bold mb-3">
                Most Downvoted Clusters ({analyticsTimeframe})
              </Card.Title>
              <Table responsive hover size="sm" className="mb-0">
                <thead>
                  <tr>
                    <th>Cluster</th>
                    <th>Story &amp; Topics</th>
                    <th>Sources</th>
                    <th>Downvotes</th>
                    <th>Likes</th>
                    {onPruneCluster && <th className="text-end">Action</th>}
                  </tr>
                </thead>
                <tbody>
                  {downvotedClusters.length === 0 ? (
                    <tr>
                      <td colSpan={onPruneCluster ? 6 : 5} className="text-center sumsaar-muted py-3">
                        No downvoted clusters in this window.
                      </td>
                    </tr>
                  ) : (
                    downvotedClusters.map((c) => (
                      <tr key={c.cluster_id}>
                        <td className="text-nowrap">
                          <span className="fw-semibold">#{c.cluster_id}</span>
                          <div>
                            <Badge bg="secondary" className="fw-normal">
                              {c.status}
                            </Badge>
                          </div>
                        </td>
                        <td>
                          <div className="fw-semibold">{c.headline}</div>
                          <div className="d-flex flex-wrap gap-1 mt-1">
                            {(c.topics || []).map((t) => (
                              <Badge key={t} bg="secondary" className="fw-normal">
                                {t}
                              </Badge>
                            ))}
                          </div>
                        </td>
                        <td className="small sumsaar-muted">
                          {(c.sources || []).join(', ') || '—'}
                        </td>
                        <td>
                          <Badge bg="danger">{c.downvotes}</Badge>
                        </td>
                        <td>{c.likes}</td>
                        {onPruneCluster && (
                          <td className="text-end text-nowrap">
                            <Button
                              size="sm"
                              variant="outline-danger"
                              onClick={() => {
                                if (setConfirmAction) {
                                  setConfirmAction({
                                    title: 'Prune Cluster as Noise',
                                    message: `Mark Cluster #${c.cluster_id} ("${c.headline}") as rejected/noise and hide it from public feeds?`,
                                    variant: 'danger',
                                    confirmLabel: 'Prune Noise',
                                    onConfirm: () => onPruneCluster(c.cluster_id),
                                  });
                                } else {
                                  onPruneCluster(c.cluster_id);
                                }
                              }}
                            >
                              Prune
                            </Button>
                          </td>
                        )}
                      </tr>
                    ))
                  )}
                </tbody>
              </Table>
            </Card.Body>
          </Card>
        </Col>
      </Row>

      <Card className="sumsaar-surface rounded-3">
        <Card.Body>
          <Card.Title className="h6 fw-bold mb-3">
            Top Entities &amp; Topics (Last {analyticsTimeframe})
          </Card.Title>
          <Table responsive hover className="mb-0">
            <thead>
              <tr>
                <th>Keyword / Entity</th>
                <th>Mentions</th>
                <th>Trend ({analyticsTimeframe})</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.keyword}>
                  <td className="fw-semibold">{row.keyword}</td>
                  <td>{row.count}</td>
                  <td>
                    <Badge bg={row.trend.startsWith('-') ? 'secondary' : 'success'}>
                      {row.trend}
                    </Badge>
                  </td>
                </tr>
              ))}
            </tbody>
          </Table>
        </Card.Body>
      </Card>
    </div>
  );
}
