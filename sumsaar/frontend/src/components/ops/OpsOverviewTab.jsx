import { Badge, Card, Col, ProgressBar, Row, Table } from 'react-bootstrap';

export default function OpsOverviewTab({ liveOverview, stats, beatConfigs = [], knobs = null }) {
  const hw = liveOverview?.hardware_and_models;
  const llmProbe = hw?.llm;
  const vramUsed = llmProbe ? llmProbe.vram_used_gb : stats.llm_backend.vram_used_gb;
  const ramUsed = llmProbe?.ram_used_gb;
  const gpuSplitPercent =
    llmProbe && llmProbe.compute_mode === 'gpu' && ramUsed > 0
      ? Math.min(100, Math.round((vramUsed / ramUsed) * 100))
      : !llmProbe
      ? Math.min(100, Math.round((vramUsed / stats.llm_backend.vram_total_gb) * 100))
      : null;
  const queues = liveOverview?.queues || stats.queues;
  const scheduleRows =
    beatConfigs.length > 0
      ? beatConfigs.map((b) => ({
          task: b.task,
          interval: b.cron,
          queue: b.queue,
          enabled: Boolean(b.enabled),
        }))
      : stats.beat_schedule.map((b) => ({
          task: b.task,
          interval: b.interval,
          queue: '—',
          enabled: true,
        }));

  const stageRows = liveOverview
    ? ['fetch', 'extract', 'cluster', 'llm'].map((stageName) => {
        const rows = (liveOverview.stage_breakdown_24h || []).filter(
          (r) => r.stage === stageName
        );
        const ok = rows
          .filter((r) => r.outcome === 'ok')
          .reduce((acc, r) => acc + r.total, 0);
        const errors = rows
          .filter((r) => r.outcome !== 'ok')
          .reduce((acc, r) => acc + r.total, 0);
        return {
          stage: stageName.toUpperCase(),
          ok,
          errors,
          note: rows.length === 0 ? 'No events in last 24h' : 'Live from PipelineEvent',
        };
      })
    : stats.stage_errors_24h;

  return (
    <>
      <Row className="g-3 mb-3">
        <Col xs={6} md={3}>
          <Card className="sumsaar-surface rounded-3 h-100">
            <Card.Body>
              <div className="small sumsaar-muted">Raw Staged</div>
              <div className="h4 fw-bold mt-1 mb-0">
                {liveOverview ? liveOverview.raw_articles : stats.raw_staged_24h}
              </div>
            </Card.Body>
          </Card>
        </Col>
        <Col xs={6} md={3}>
          <Card className="sumsaar-surface rounded-3 h-100">
            <Card.Body>
              <div className="small sumsaar-muted">Developing Clusters</div>
              <div className="h4 fw-bold mt-1 mb-0">
                {liveOverview
                  ? liveOverview.clusters_by_status?.developing || 0
                  : stats.clusters_developing}
              </div>
            </Card.Body>
          </Card>
        </Col>
        <Col xs={6} md={3}>
          <Card className="sumsaar-surface rounded-3 h-100">
            <Card.Body>
              <div className="small sumsaar-muted">Settled Clusters</div>
              <div className="h4 fw-bold mt-1 mb-0">
                {liveOverview
                  ? liveOverview.clusters_by_status?.settled || 0
                  : stats.clusters_settled}
              </div>
            </Card.Body>
          </Card>
        </Col>
        <Col xs={6} md={3}>
          <Card className="sumsaar-surface rounded-3 h-100">
            <Card.Body>
              <div className="small sumsaar-muted">Synthesized Articles</div>
              <div className="h4 fw-bold mt-1 mb-0">
                {liveOverview ? liveOverview.synthesized_articles : stats.synthesized_24h}
              </div>
            </Card.Body>
          </Card>
        </Col>
      </Row>

      <Row className="g-3">
        <Col xs={12} lg={6}>
          <Card className="sumsaar-surface rounded-3 h-100">
            <Card.Body>
              <Card.Title className="h6 fw-bold mb-3">Celery Queues & Workers</Card.Title>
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
                ) : !llmProbe && gpuSplitPercent !== null ? (
                  <>
                    <div className="d-flex justify-content-between small mb-1">
                      <span>VRAM Budget</span>
                      <strong>
                        {vramUsed} / {stats.llm_backend.vram_total_gb} GB
                      </strong>
                    </div>
                    <ProgressBar now={gpuSplitPercent} label={`${gpuSplitPercent}%`} />
                  </>
                ) : (
                  <div className="small sumsaar-muted">
                    Non-GPU or remote OpenAI-compatible host — VRAM telemetry not exposed.
                  </div>
                )}
              </div>
              <div className="sumsaar-subpanel rounded-3 p-3 small">
                <div className="mb-1">
                  <strong>LLM Endpoint:</strong> {knobs?.openaiBaseUrl || stats.llm_backend.endpoint}
                </div>
                <div className="mb-1">
                  <strong>Model:</strong> {knobs?.summaryLlm || stats.llm_backend.model} (reasoning:{' '}
                  {knobs?.reasoningLevel || stats.llm_backend.reasoning}, num_ctx:{' '}
                  {knobs?.numCtx || stats.llm_backend.num_ctx})
                </div>
                <div className="mb-1">
                  <strong>Embeddings:</strong> {hw?.embedder || stats.llm_backend.embedder} (
                  {hw?.embedder_device || 'cpu'})
                </div>
                <div>
                  <strong>L3 Gate:</strong> {hw?.reranker || stats.llm_backend.reranker}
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
                24h Pipeline Stage Health & Error Counters
              </Card.Title>
              <Table responsive hover size="sm" className="align-middle mb-0">
                <thead>
                  <tr>
                    <th>Stage</th>
                    <th>Succeeded</th>
                    <th>Errors / Drops</th>
                    <th>Breakdown</th>
                  </tr>
                </thead>
                <tbody>
                  {stageRows.map((row) => (
                    <tr key={row.stage}>
                      <td className="fw-semibold small">{row.stage}</td>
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
                      <td className="small sumsaar-muted">{row.note}</td>
                    </tr>
                  ))}
                </tbody>
              </Table>
            </Card.Body>
          </Card>
        </Col>
      </Row>
    </>
  );
}
