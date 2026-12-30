import { Badge, Button, Card, Col, ProgressBar, Row, Table } from 'react-bootstrap';
import { formatDuration } from '../../utils/formatters';

export default function OpsOverviewTab({ liveOverview, beatConfigs = [], knobs = null }) {
  const hw = liveOverview?.hardware_and_models;
  const llmProbe = hw?.llm;
  const vramUsed = llmProbe ? llmProbe.vram_used_gb : 0;
  const ramUsed = llmProbe?.ram_used_gb;
  const gpuSplitPercent =
    llmProbe && llmProbe.compute_mode === 'gpu' && ramUsed > 0
      ? Math.min(100, Math.round((vramUsed / ramUsed) * 100))
      : null;
  const queues = liveOverview?.queues || [];
  const scheduleRows = beatConfigs.map((b) => ({
    task: b.task,
    interval: b.cron,
    queue: b.queue,
    enabled: Boolean(b.enabled),
  }));

  const latencies = liveOverview?.stage_latencies_24h || {};
  const stageRows = [
    'fetch',
    'extract',
    'dedup',
    'cluster',
    'extract_facts',
    'reconcile',
    'llm',
    'tldr',
    'daily_brief',
    'archive',
  ].map((stageName) => {
    const rows = (liveOverview?.stage_breakdown_24h || []).filter(
      (r) => r.stage === stageName
    );
    const ok = rows
      .filter((r) => r.outcome === 'ok')
      .reduce((acc, r) => acc + r.total, 0);
    const errors = rows
      .filter((r) => r.outcome !== 'ok')
      .reduce((acc, r) => acc + r.total, 0);
    const lat = latencies[stageName] || {};
    return {
      stage: stageName.toUpperCase(),
      ok,
      errors,
      samples: lat.samples || 0,
      avg_ms: lat.avg_ms || 0,
      p95_ms: lat.p95_ms || 0,
      max_ms: lat.max_ms || 0,
      note: rows.length === 0 ? 'No events in last 24h' : `${lat.samples || 0} timed runs`,
    };
  });
  const bottleneckStage = stageRows.reduce(
    (best, cur) => ((cur.p95_ms || cur.avg_ms) > (best?.p95_ms || best?.avg_ms || 0) ? cur : best),
    null
  );

  return (
    <>
      <Row className="g-3 mb-3">
        <Col xs={6} md>
          <Card className="sumsaar-surface rounded-3 h-100">
            <Card.Body>
              <div className="small sumsaar-muted">Raw Staged</div>
              <div className="h4 fw-bold mt-1 mb-0">
                {liveOverview?.raw_articles ?? 0}
              </div>
            </Card.Body>
          </Card>
        </Col>
        <Col xs={6} md>
          <Card className="sumsaar-surface rounded-3 h-100">
            <Card.Body>
              <div className="small sumsaar-muted">Developing Clusters</div>
              <div className="h4 fw-bold mt-1 mb-0">
                {liveOverview?.clusters_by_status?.developing ?? 0}
              </div>
            </Card.Body>
          </Card>
        </Col>
        <Col xs={6} md>
          <Card className="sumsaar-surface rounded-3 h-100">
            <Card.Body>
              <div className="small sumsaar-muted">Settled Clusters</div>
              <div className="h4 fw-bold mt-1 mb-0">
                {liveOverview?.clusters_by_status?.settled ?? 0}
              </div>
            </Card.Body>
          </Card>
        </Col>
        <Col xs={6} md>
          <Card className="sumsaar-surface rounded-3 h-100">
            <Card.Body>
              <div className="small sumsaar-muted">Synthesized Articles</div>
              <div className="h4 fw-bold mt-1 mb-0">
                {liveOverview?.synthesized_articles ?? 0}
              </div>
            </Card.Body>
          </Card>
        </Col>
        <Col xs={12} md>
          <Card className="sumsaar-surface rounded-3 h-100">
            <Card.Body>
              <div className="small sumsaar-muted">Noise Gate (24h)</div>
              <div className="h4 fw-bold mt-1 mb-0">
                {liveOverview?.noise_filtered_24h ?? 0}
              </div>
              <div className="small sumsaar-muted mt-1">
                Pruned: {liveOverview?.clusters_by_status?.rejected ?? 0}
              </div>
            </Card.Body>
          </Card>
        </Col>
      </Row>

      <Row className="g-3">
        <Col xs={12} lg={6}>
          <Card className="sumsaar-surface rounded-3 h-100">
            <Card.Body>
              <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
                <Card.Title className="h6 fw-bold mb-0">Celery Queues & Workers</Card.Title>
                <div className="d-flex gap-2">
                  <Button
                    as="a"
                    href={`http://${typeof window !== 'undefined' ? window.location.hostname : 'localhost'}:5555`}
                    target="_blank"
                    rel="noopener noreferrer"
                    size="sm"
                    variant="outline-primary"
                  >
                    <i className="bi bi-flower1 me-1" />
                    Flower
                  </Button>
                  <Button
                    as="a"
                    href={`http://${typeof window !== 'undefined' ? window.location.hostname : 'localhost'}:6006`}
                    target="_blank"
                    rel="noopener noreferrer"
                    size="sm"
                    variant="outline-info"
                  >
                    <i className="bi bi-activity me-1" />
                    Phoenix Traces
                  </Button>
                </div>
              </div>
              <Table responsive hover size="sm" className="mb-3">
                <thead>
                  <tr>
                    <th>Queue</th>
                    <th>Concurrency</th>
                    <th>Active</th>
                    <th>Pending</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {queues.map((q) => (
                    <tr key={q.name}>
                      <td className="fw-semibold">{q.name}</td>
                      <td>{q.concurrency}</td>
                      <td>{q.active}</td>
                      <td>{q.pending}</td>
                      <td>
                        <Badge bg={q.worker_status === 'offline' ? 'secondary' : 'success'}>
                          {q.worker_status}
                        </Badge>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </Table>

              <Card.Title className="h6 fw-bold mb-2">Celery Beat Schedule</Card.Title>
              <Table responsive hover size="sm" className="mb-0">
                <thead>
                  <tr>
                    <th>Task</th>
                    <th>Cron</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {scheduleRows.map((b) => (
                    <tr key={b.task}>
                      <td className="small font-monospace">{b.task}</td>
                      <td className="small font-monospace">{b.interval}</td>
                      <td>
                        <Badge bg={b.enabled ? 'success' : 'secondary'}>
                          {b.enabled ? 'Enabled' : 'Paused'}
                        </Badge>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </Table>
            </Card.Body>
          </Card>
        </Col>

        <Col xs={12} lg={6}>
          <Card className="sumsaar-surface rounded-3 h-100">
            <Card.Body>
              <Card.Title className="h6 fw-bold mb-3 d-flex justify-content-between align-items-center">
                <span>Hardware & Model Allocation</span>
                {llmProbe && (
                  <Badge
                    bg={
                      llmProbe.compute_mode === 'gpu'
                        ? 'success'
                        : llmProbe.compute_mode === 'cpu'
                        ? 'info'
                        : 'secondary'
                    }
                    className="text-uppercase"
                  >
                    {llmProbe.compute_mode}
                  </Badge>
                )}
              </Card.Title>
              <div className="mb-3">
                {llmProbe?.compute_mode === 'gpu' && gpuSplitPercent !== null ? (
                  <>
                    <div className="d-flex justify-content-between small mb-1">
                      <span>Remote LLM Memory Split (VRAM / Total)</span>
                      <strong>
                        {vramUsed} GB VRAM / {ramUsed} GB total
                      </strong>
                    </div>
                    <ProgressBar now={gpuSplitPercent} label={`${gpuSplitPercent}% GPU`} />
                  </>
                ) : llmProbe?.compute_mode === 'cpu' ? (
                  <div className="small">
                    <strong>LLM Memory (CPU / RAM):</strong> {ramUsed ?? 0} GB (no GPU VRAM used)
                  </div>
                ) : llmProbe?.compute_mode === 'idle' ? (
                  <div className="small sumsaar-muted">
                    Ollama online — no model currently loaded in memory.
                  </div>
                ) : (
                  <div className="small sumsaar-muted">
                    Non-GPU or remote OpenAI-compatible host — VRAM telemetry not exposed.
                  </div>
                )}
              </div>
              <div className="sumsaar-subpanel rounded-3 p-3 small">
                <div className="mb-1">
                  <strong>LLM Endpoint:</strong> {knobs?.openaiBaseUrl || '—'}
                </div>
                <div className="mb-1">
                  <strong>Model:</strong> {knobs?.summaryLlm || '—'} (reasoning:{' '}
                  {knobs?.reasoningLevel || 'off'}, num_ctx:{' '}
                  {knobs?.numCtx || 8192})
                </div>
                <div className="mb-1">
                  <strong>Embeddings:</strong> {hw?.embedder || '—'} (
                  {hw?.embedder_device || 'cpu'})
                </div>
                <div>
                  <strong>L3 Gate:</strong> {hw?.reranker || '—'}
                </div>
              </div>
            </Card.Body>
          </Card>
        </Col>
      </Row>

      <Row className="g-3 mt-1">
        <Col xs={12}>
          <Card className="sumsaar-surface rounded-3">
            <Card.Body>
              <Card.Title className="h6 fw-bold mb-3">
                24h Pipeline Stage Health & Latency Bottlenecks
              </Card.Title>
              <Table responsive hover size="sm" className="align-middle mb-0">
                <thead>
                  <tr>
                    <th>Stage</th>
                    <th>Succeeded</th>
                    <th>Errors / Drops</th>
                    <th>Avg</th>
                    <th>P95</th>
                    <th>Max</th>
                    <th>Notes</th>
                  </tr>
                </thead>
                <tbody>
                  {stageRows.map((row) => {
                    const isBottleneck =
                      bottleneckStage &&
                      bottleneckStage.stage === row.stage &&
                      (row.p95_ms || row.avg_ms) > 0;
                    return (
                      <tr key={row.stage}>
                        <td className="fw-semibold small">
                          {row.stage}
                          {isBottleneck && (
                            <Badge bg="warning" text="dark" className="ms-2">
                              Bottleneck
                            </Badge>
                          )}
                        </td>
                        <td>
                          <Badge bg="success">{row.ok}</Badge>
                        </td>
                        <td>
                          <Badge
                            bg={row.errors > 10 ? 'warning' : 'secondary'}
                            text={row.errors > 10 ? 'dark' : undefined}
                          >
                            {row.errors}
                          </Badge>
                        </td>
                        <td className="small text-nowrap">{formatDuration(row.avg_ms)}</td>
                        <td className="small text-nowrap fw-semibold">{formatDuration(row.p95_ms)}</td>
                        <td className="small text-nowrap">{formatDuration(row.max_ms)}</td>
                        <td className="small sumsaar-muted">{row.note}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </Table>
            </Card.Body>
          </Card>
        </Col>
      </Row>
    </>
  );
}
