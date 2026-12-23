import { useEffect, useState } from 'react';
import {
  Alert,
  Badge,
  Button,
  ButtonGroup,
  Card,
  Col,
  Form,
  Modal,
  Pagination,
  ProgressBar,
  Row,
  Tab,
  Table,
  Tabs,
} from 'react-bootstrap';
import { api } from '../api/client';
import {
  MOCK_KEYWORD_ANALYTICS,
  MOCK_LLM_JOBS,
  MOCK_PIPELINE_STATS,
} from '../data/mockData';
import CachedSourceModal from './CachedSourceModal';
import ClusterGraph from './ClusterGraph';
import CronScheduleModal from './CronScheduleModal';
import { ListFilterBar, ListPaginationBar } from './ListToolbar';

export default function OpsConsole({
  stories,
  feeds,
  unclustered = [],
  apiConnected = false,
  activeTab = 'overview',
  onSelectTab,
  onToggleFeedStatus,
  onTriggerFeedFetch,
  onAddSource,
  onEditSource,
  onDeleteSource,
  onUpdateClusterStatus,
  onAddArticleToCluster,
  onRemoveArticleFromCluster,
}) {
  const [selectedClusterId, setSelectedClusterId] = useState(stories[0]?.cluster_id || null);
  const [actionBanner, setActionBanner] = useState(null);
  const [cachedSource, setCachedSource] = useState(null);
  const [editingSchedule, setEditingSchedule] = useState(null);
  const [inspectingFeed, setInspectingFeed] = useState(null);
  const [inspectTab, setInspectTab] = useState('items');
  const [sourceArticles, setSourceArticles] = useState([]);
  const [sourceArticlesTotal, setSourceArticlesTotal] = useState(0);
  const [srcQuery, setSrcQuery] = useState({ page: 1, sort: 'newest', dateFrom: '', dateTo: '', q: '' });
  const [eventsTotal, setEventsTotal] = useState(0);
  const [eventsQuery, setEventsQuery] = useState({ page: 1, sort: 'newest', dateFrom: '', dateTo: '', q: '' });
  const [workbenchView, setWorkbenchView] = useState('graph');
  const [clusterSearch, setClusterSearch] = useState('');
  const [clusterPage, setClusterPage] = useState(1);
  const CLUSTERS_PER_PAGE = 6;
  const [analyticsTimeframe, setAnalyticsTimeframe] = useState('24h');
  const [showAddSource, setShowAddSource] = useState(false);
  const [editingSourceId, setEditingSourceId] = useState(null);
  const [newSource, setNewSource] = useState({ name: '', source_type: 'rss', url: '', rate_limit_rpm: 30 });
  const [showAddToCluster, setShowAddToCluster] = useState(false);
  const [confirmAction, setConfirmAction] = useState(null);

  const [liveOverview, setLiveOverview] = useState(null);
  const [liveEvents, setLiveEvents] = useState(null);
  const [liveKeywords, setLiveKeywords] = useState(null);

  const [beatConfigs, setBeatConfigs] = useState([
    { id: 'fetch', task: 'fetch_articles_task', queue: 'ingestion', cron: '*/15 * * * *', enabled: false, desc: 'Poll active DB DataSources' },
    { id: 'resynth', task: 'resynthesize_developing_clusters', queue: 'llm', cron: '0 */6 * * *', enabled: false, desc: 'Full re-synthesis of developing stories' },
    { id: 'archive', task: 'archive_expired_raw_articles', queue: 'ingestion', cron: '0 2 * * *', enabled: false, desc: 'Cold-archive RawArticles past N-day window' },
  ]);

  const [knobs, setKnobs] = useState({
    similarityThreshold: 0.80,
    searchWindowHours: 48,
    retentionDays: 7,
    openaiBaseUrl: MOCK_PIPELINE_STATS.llm_backend.endpoint,
    summaryLlm: MOCK_PIPELINE_STATS.llm_backend.model,
    reasoningLevel: 'off',
    numCtx: 8192,
  });

  useEffect(() => {
    if (!apiConnected) return;
    let active = true;
    const loadOps = async () => {
      try {
        const [ov, ev, cfg] = await Promise.all([
          api.getPipelineOverview(),
          api.getEvents(),
          api.getConfig(),
        ]);
        if (!active) return;
        setLiveOverview(ov);
        const evList = Array.isArray(ev) ? ev : ev?.results || [];
        setLiveEvents(evList);
        setEventsTotal(Array.isArray(ev) ? ev.length : ev?.count || evList.length);
        if (Array.isArray(cfg?.schedules) && cfg.schedules.length > 0) {
          setBeatConfigs(
            cfg.schedules.map((s) => ({
              id: s.id,
              task: s.task,
              queue: s.queue,
              cron: s.cron,
              enabled: s.enabled,
              desc: s.name,
            }))
          );
        }
        const retCfg = (cfg?.configs || []).find((c) => c.key === 'RAW_ARTICLE_RETENTION_DAYS');
        if (retCfg) {
          setKnobs((k) => ({ ...k, retentionDays: Number(retCfg.value) || 7 }));
        }
      } catch {
        // Keep last state on transient error
      }
    };
    loadOps();
    const timer = setInterval(loadOps, 15000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [apiConnected]);

  useEffect(() => {
    if (!apiConnected) return;
    api
      .getKeywordAnalytics(analyticsTimeframe)
      .then((res) => setLiveKeywords(res?.results || []))
      .catch(() => {});
  }, [apiConnected, analyticsTimeframe]);

  const [roleEndpoints, setRoleEndpoints] = useState([
    { role: 'FactExtractor', override: false, baseUrl: MOCK_PIPELINE_STATS.llm_backend.endpoint, model: 'qwen3.5:4b', reasoning: 'off' },
    { role: 'Summarizer', override: false, baseUrl: MOCK_PIPELINE_STATS.llm_backend.endpoint, model: 'qwen3.5:4b', reasoning: 'low' },
    { role: 'StoryUpdater', override: false, baseUrl: MOCK_PIPELINE_STATS.llm_backend.endpoint, model: 'qwen3.5:4b', reasoning: 'low' },
  ]);

  const selectedStory = stories.find((s) => s.cluster_id === selectedClusterId) || stories[0];
  const stats = MOCK_PIPELINE_STATS;
  const vramPercent = Math.round((stats.llm_backend.vram_used_gb / stats.llm_backend.vram_total_gb) * 100);

  const notify = (msg) => {
    setActionBanner(msg);
    setTimeout(() => setActionBanner(null), 3500);
  };

  useEffect(() => {
    if (!apiConnected) return;
    api
      .getEvents({
        page: eventsQuery.page,
        page_size: 15,
        sort: eventsQuery.sort,
        date_from: eventsQuery.dateFrom,
        date_to: eventsQuery.dateTo,
        q: eventsQuery.q,
      })
      .then((ev) => {
        const list = Array.isArray(ev) ? ev : ev?.results || [];
        setLiveEvents(list);
        setEventsTotal(Array.isArray(ev) ? ev.length : ev?.count || list.length);
      })
      .catch(() => {});
  }, [apiConnected, eventsQuery]);

  const loadSourceModalData = (feed, queryParams) => {
    if (!apiConnected || !feed) return;
    Promise.all([
      api.getSourceEvents(feed.id, { page_size: 20 }),
      api.getSourceArticles(feed.id, {
        page: queryParams.page,
        page_size: 10,
        sort: queryParams.sort,
        date_from: queryParams.dateFrom,
        date_to: queryParams.dateTo,
        q: queryParams.q,
      }),
    ])
      .then(([events, articles]) => {
        const evList = Array.isArray(events) ? events : events?.results || [];
        const artList = Array.isArray(articles) ? articles : articles?.results || [];
        setInspectingFeed((prev) =>
          prev && prev.id === feed.id
            ? {
                ...prev,
                recent_events: evList.map((ev) => ({
                  ts: new Date(ev.created_at).toLocaleString(),
                  stage: ev.stage,
                  outcome: ev.outcome,
                  detail: ev.detail || ev.error_code || '—',
                })),
              }
            : prev
        );
        setSourceArticles(artList);
        setSourceArticlesTotal(Array.isArray(articles) ? artList.length : articles?.count || artList.length);
      })
      .catch(() => {});
  };

  useEffect(() => {
    if (inspectingFeed) {
      loadSourceModalData(inspectingFeed, srcQuery);
    }
  }, [srcQuery]);

  const openSourceInspector = (feed, defaultTab = 'items') => {
    const initialQ = { page: 1, sort: 'newest', dateFrom: '', dateTo: '', q: '' };
    setInspectTab(defaultTab);
    setSourceArticles([]);
    setSourceArticlesTotal(0);
    setSrcQuery(initialQ);
    setInspectingFeed(feed);
    loadSourceModalData(feed, initialQ);
  };

  return (
    <div>
      <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
        <div>
          <h2 className="h4 fw-bold mb-0">Operations Console</h2>
          <div className="small sumsaar-muted">
            Staff-only pipeline telemetry, source management & cluster ground-truthing
          </div>
        </div>
        <Badge bg={apiConnected ? 'success' : 'secondary'} className="px-3 py-2">
          <i className="bi bi-activity me-1" />
          {apiConnected ? 'Live DRF API Connected' : 'Mock Data Mode'}
        </Badge>
      </div>

      {actionBanner && (
        <Alert variant="info" dismissible onClose={() => setActionBanner(null)} className="py-2">
          {actionBanner}
        </Alert>
      )}

      <Tabs activeKey={activeTab} onSelect={(k) => onSelectTab?.(k || 'overview')} className="mb-3">
        <Tab eventKey="overview" title="Pipeline Overview">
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
                      {stats.queues.map((q) => (
                        <tr key={q.name}>
                          <td className="fw-semibold">{q.name}</td>
                          <td>{q.concurrency}</td>
                          <td>{q.active}</td>
                          <td>{q.pending}</td>
                          <td>
                            <Badge bg="success">{q.worker_status}</Badge>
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
                        <th>Interval</th>
                        <th>Next Run</th>
                      </tr>
                    </thead>
                    <tbody>
                      {stats.beat_schedule.map((b) => (
                        <tr key={b.task}>
                          <td className="small font-monospace">{b.task}</td>
                          <td className="small">{b.interval}</td>
                          <td className="small sumsaar-muted">{b.next_run}</td>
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
                  <Card.Title className="h6 fw-bold mb-3">Hardware & Model Allocation</Card.Title>
                  <div className="mb-3">
                    <div className="d-flex justify-content-between small mb-1">
                      <span>8 GB VRAM Budget (LLM-only)</span>
                      <strong>
                        {stats.llm_backend.vram_used_gb} / {stats.llm_backend.vram_total_gb} GB
                      </strong>
                    </div>
                    <ProgressBar now={vramPercent} label={`${vramPercent}%`} />
                  </div>
                  <div className="sumsaar-subpanel rounded-3 p-3 small">
                    <div className="mb-1">
                      <strong>LLM Endpoint:</strong> {stats.llm_backend.endpoint}
                    </div>
                    <div className="mb-1">
                      <strong>Model:</strong> {stats.llm_backend.model} (reasoning: {stats.llm_backend.reasoning}, num_ctx: {stats.llm_backend.num_ctx})
                    </div>
                    <div className="mb-1">
                      <strong>Embeddings:</strong> {stats.llm_backend.embedder}
                    </div>
                    <div>
                      <strong>L3 Gate:</strong> {stats.llm_backend.reranker}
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
                      {(liveOverview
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
                        : stats.stage_errors_24h
                      ).map((row) => (
                        <tr key={row.stage}>
                          <td className="fw-semibold small">{row.stage}</td>
                          <td>
                            <Badge bg="success">{row.ok}</Badge>
                          </td>
                          <td>
                            <Badge bg={row.errors > 10 ? 'warning' : 'secondary'} text={row.errors > 10 ? 'dark' : undefined}>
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
        </Tab>

        <Tab eventKey="feeds" title={`Sources (${feeds.length})`}>
          <Card className="sumsaar-surface rounded-3">
            <Card.Body>
              <div className="d-flex justify-content-between align-items-center mb-3">
                <div className="small sumsaar-muted">
                  DB-backed `DataSource` registry with per-source rate limits
                </div>
                <Button
                  size="sm"
                  variant="primary"
                  onClick={() => {
                    setEditingSourceId(null);
                    setNewSource({ name: '', source_type: 'rss', url: '', rate_limit_rpm: 30 });
                    setShowAddSource(true);
                  }}
                >
                  <i className="bi bi-plus-lg me-1" />
                  Add Source
                </Button>
              </div>
              <Table responsive hover className="align-middle mb-0">
                <thead>
                  <tr>
                    <th>Feed</th>
                    <th>Type</th>
                    <th>Health</th>
                    <th>24h Funnel (Fetch → Stage → Cluster)</th>
                    <th>Errors / Drops</th>
                    <th>Latency</th>
                    <th className="text-end">Controls</th>
                  </tr>
                </thead>
                <tbody>
                  {feeds.map((feed) => (
                    <tr key={feed.id}>
                      <td>
                        <div
                          className="fw-semibold sumsaar-clickable"
                          style={{ color: 'var(--accent-color)' }}
                          onClick={() => openSourceInspector(feed, 'items')}
                        >
                          {feed.name}
                        </div>
                        <div className="small sumsaar-muted">
                          {feed.status} · {feed.last_fetch}
                        </div>
                      </td>
                      <td>
                        <Badge bg="secondary" className="text-uppercase">
                          {feed.source_type || 'rss'}
                        </Badge>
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
                        {feed.stage_counts.fetch_ok} → {feed.stage_counts.staged_ok} → {feed.stage_counts.clustered}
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
                      <td className="small">{feed.avg_latency_ms ? `${feed.avg_latency_ms} ms` : '—'}</td>
                      <td className="text-end">
                        <div className="d-inline-flex gap-1">
                          <Button
                            size="sm"
                            variant="outline-info"
                            onClick={() => openSourceInspector(feed, 'items')}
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
                            onClick={() =>
                              onToggleFeedStatus(
                                feed.id,
                                feed.status === 'active' ? 'paused' : 'active'
                              )
                            }
                          >
                            {feed.status === 'active' ? 'Pause' : 'Resume'}
                          </Button>
                          <Button
                            size="sm"
                            variant="outline-secondary"
                            onClick={() => {
                              setEditingSourceId(feed.id);
                              setNewSource({
                                name: feed.name,
                                source_type: feed.source_type || 'rss',
                                url: feed.url,
                                rate_limit_rpm: feed.rate_limit_rpm || 30,
                              });
                              setShowAddSource(true);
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
                page={eventsQuery.page}
                totalCount={liveEvents ? eventsTotal : MOCK_LLM_JOBS.length}
                pageSize={15}
                onPageChange={(page) => setEventsQuery((p) => ({ ...p, page }))}
              />
            </Card.Body>
          </Card>
        </Tab>

        <Tab eventKey="workbench" title="Cluster Workbench">
          <div className="d-flex justify-content-end mb-2">
            <ButtonGroup size="sm">
              <Button
                variant={workbenchView === 'graph' ? 'primary' : 'outline-secondary'}
                onClick={() => setWorkbenchView('graph')}
              >
                <i className="bi bi-diagram-3 me-1" />
                Graph + Inspector
              </Button>
              <Button
                variant={workbenchView === 'list' ? 'primary' : 'outline-secondary'}
                onClick={() => setWorkbenchView('list')}
              >
                <i className="bi bi-list-ul me-1" />
                List + Inspector
              </Button>
            </ButtonGroup>
          </div>

          {workbenchView === 'graph' && (
            <ClusterGraph
              stories={stories}
              selectedClusterId={selectedClusterId}
              onSelectCluster={setSelectedClusterId}
            />
          )}

          <Row className="g-3">
            <Col xs={12} lg={4}>
              <Card className="sumsaar-surface rounded-3">
                <Card.Body>
                  {(() => {
                    const q = clusterSearch.trim().toLowerCase();
                    const filteredClusters = stories.filter((s) => {
                      if (!q) return true;
                      useEffect(() => {
    if (!apiConnected) return;
    api
      .getEvents({
        page: eventsQuery.page,
        page_size: 15,
        sort: eventsQuery.sort,
        date_from: eventsQuery.dateFrom,
        date_to: eventsQuery.dateTo,
        q: eventsQuery.q,
      })
      .then((ev) => {
        const list = Array.isArray(ev) ? ev : ev?.results || [];
        setLiveEvents(list);
        setEventsTotal(Array.isArray(ev) ? ev.length : ev?.count || list.length);
      })
      .catch(() => {});
  }, [apiConnected, eventsQuery]);

  const loadSourceModalData = (feed, queryParams) => {
    if (!apiConnected || !feed) return;
    Promise.all([
      api.getSourceEvents(feed.id, { page_size: 20 }),
      api.getSourceArticles(feed.id, {
        page: queryParams.page,
        page_size: 10,
        sort: queryParams.sort,
        date_from: queryParams.dateFrom,
        date_to: queryParams.dateTo,
        q: queryParams.q,
      }),
    ])
      .then(([events, articles]) => {
        const evList = Array.isArray(events) ? events : events?.results || [];
        const artList = Array.isArray(articles) ? articles : articles?.results || [];
        setInspectingFeed((prev) =>
          prev && prev.id === feed.id
            ? {
                ...prev,
                recent_events: evList.map((ev) => ({
                  ts: new Date(ev.created_at).toLocaleString(),
                  stage: ev.stage,
                  outcome: ev.outcome,
                  detail: ev.detail || ev.error_code || '—',
                })),
              }
            : prev
        );
        setSourceArticles(artList);
        setSourceArticlesTotal(Array.isArray(articles) ? artList.length : articles?.count || artList.length);
      })
      .catch(() => {});
  };

  useEffect(() => {
    if (inspectingFeed) {
      loadSourceModalData(inspectingFeed, srcQuery);
    }
  }, [srcQuery]);

  const openSourceInspector = (feed, defaultTab = 'items') => {
    const initialQ = { page: 1, sort: 'newest', dateFrom: '', dateTo: '', q: '' };
    setInspectTab(defaultTab);
    setSourceArticles([]);
    setSourceArticlesTotal(0);
    setSrcQuery(initialQ);
    setInspectingFeed(feed);
    loadSourceModalData(feed, initialQ);
  };

  return (
                        String(s.cluster_id).includes(q) ||
                        (s.headline || '').toLowerCase().includes(q)
                      );
                    });
                    const totalClusterPages = Math.max(
                      1,
                      Math.ceil(filteredClusters.length / CLUSTERS_PER_PAGE)
                    );
                    const safeClusterPage = Math.min(clusterPage, totalClusterPages);
                    const pagedClusters = filteredClusters.slice(
                      (safeClusterPage - 1) * CLUSTERS_PER_PAGE,
                      safeClusterPage * CLUSTERS_PER_PAGE
                    );

                    useEffect(() => {
    if (!apiConnected) return;
    api
      .getEvents({
        page: eventsQuery.page,
        page_size: 15,
        sort: eventsQuery.sort,
        date_from: eventsQuery.dateFrom,
        date_to: eventsQuery.dateTo,
        q: eventsQuery.q,
      })
      .then((ev) => {
        const list = Array.isArray(ev) ? ev : ev?.results || [];
        setLiveEvents(list);
        setEventsTotal(Array.isArray(ev) ? ev.length : ev?.count || list.length);
      })
      .catch(() => {});
  }, [apiConnected, eventsQuery]);

  const loadSourceModalData = (feed, queryParams) => {
    if (!apiConnected || !feed) return;
    Promise.all([
      api.getSourceEvents(feed.id, { page_size: 20 }),
      api.getSourceArticles(feed.id, {
        page: queryParams.page,
        page_size: 10,
        sort: queryParams.sort,
        date_from: queryParams.dateFrom,
        date_to: queryParams.dateTo,
        q: queryParams.q,
      }),
    ])
      .then(([events, articles]) => {
        const evList = Array.isArray(events) ? events : events?.results || [];
        const artList = Array.isArray(articles) ? articles : articles?.results || [];
        setInspectingFeed((prev) =>
          prev && prev.id === feed.id
            ? {
                ...prev,
                recent_events: evList.map((ev) => ({
                  ts: new Date(ev.created_at).toLocaleString(),
                  stage: ev.stage,
                  outcome: ev.outcome,
                  detail: ev.detail || ev.error_code || '—',
                })),
              }
            : prev
        );
        setSourceArticles(artList);
        setSourceArticlesTotal(Array.isArray(articles) ? artList.length : articles?.count || artList.length);
      })
      .catch(() => {});
  };

  useEffect(() => {
    if (inspectingFeed) {
      loadSourceModalData(inspectingFeed, srcQuery);
    }
  }, [srcQuery]);

  const openSourceInspector = (feed, defaultTab = 'items') => {
    const initialQ = { page: 1, sort: 'newest', dateFrom: '', dateTo: '', q: '' };
    setInspectTab(defaultTab);
    setSourceArticles([]);
    setSourceArticlesTotal(0);
    setSrcQuery(initialQ);
    setInspectingFeed(feed);
    loadSourceModalData(feed, initialQ);
  };

  return (
                      <>
                        <div className="d-flex justify-content-between align-items-center mb-2">
                          <Card.Title className="h6 fw-bold mb-0">
                            Story Clusters ({filteredClusters.length})
                          </Card.Title>
                        </div>
                        <Form.Control
                          size="sm"
                          type="search"
                          className="sumsaar-input mb-2"
                          placeholder="Search cluster # or headline..."
                          value={clusterSearch}
                          onChange={(e) => {
                            setClusterSearch(e.target.value);
                            setClusterPage(1);
                          }}
                        />
                        <div className="d-flex flex-column gap-2">
                          {pagedClusters.map((s) => (
                            <div
                              key={s.cluster_id}
                              className="p-2 rounded-2 sumsaar-clickable"
                              onClick={() => setSelectedClusterId(s.cluster_id)}
                              style={{
                                backgroundColor:
                                  selectedStory?.cluster_id === s.cluster_id
                                    ? 'var(--accent-soft)'
                                    : 'var(--bg-black-color)',
                                border: '1px solid var(--panel-border)',
                              }}
                            >
                              <div className="d-flex justify-content-between small mb-1">
                                <strong>Cluster #{s.cluster_id}</strong>
                                <Badge
                                  bg={s.status === 'developing' ? 'warning' : 'success'}
                                  text={s.status === 'developing' ? 'dark' : undefined}
                                >
                                  {s.status}
                                </Badge>
                              </div>
                              <div className="small fw-semibold">{s.headline}</div>
                            </div>
                          ))}
                        </div>
                        {totalClusterPages > 1 && (
                          <div className="d-flex justify-content-between align-items-center mt-3">
                            <span className="small sumsaar-muted">
                              Page {safeClusterPage}/{totalClusterPages}
                            </span>
                            <Pagination size="sm" className="mb-0">
                              <Pagination.Prev
                                disabled={safeClusterPage <= 1}
                                onClick={() => setClusterPage((p) => Math.max(1, p - 1))}
                              />
                              <Pagination.Next
                                disabled={safeClusterPage >= totalClusterPages}
                                onClick={() =>
                                  setClusterPage((p) => Math.min(totalClusterPages, p + 1))
                                }
                              />
                            </Pagination>
                          </div>
                        )}
                      </>
                    );
                  })()}
                </Card.Body>
              </Card>
            </Col>

            <Col xs={12} lg={8}>
              {selectedStory && (
                <Card className="sumsaar-surface rounded-3">
                  <Card.Body>
                    <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
                      <h5 className="fw-bold mb-0">Cluster #{selectedStory.cluster_id} Ground-Truthing</h5>
                      <div className="d-flex flex-wrap gap-1">
                        <Button
                          size="sm"
                          variant="outline-primary"
                          onClick={() =>
                            notify(`Dispatched re-synthesis for Cluster #${selectedStory.cluster_id}`)
                          }
                        >
                          Re-synthesize
                        </Button>
                        <Button
                          size="sm"
                          variant="outline-warning"
                          onClick={() =>
                            notify(`Split preview opened for Cluster #${selectedStory.cluster_id}`)
                          }
                        >
                          Split / Merge
                        </Button>
                        <Button
                          size="sm"
                          variant="outline-success"
                          onClick={() => {
                            onUpdateClusterStatus(selectedStory.cluster_id, 'settled');
                            notify(`Marked Cluster #${selectedStory.cluster_id} as settled`);
                          }}
                        >
                          Settle
                        </Button>
                      </div>
                    </div>

                    <div className="sumsaar-subpanel rounded-3 p-3 mb-3">
                      <div className="small sumsaar-muted mb-1">Synthesized Headline</div>
                      <div className="fw-semibold mb-2">{selectedStory.headline}</div>
                      <div className="small">{selectedStory.paragraphs[0]}</div>
                    </div>

                    <div className="d-flex justify-content-between align-items-center mb-2">
                      <h6 className="fw-bold mb-0">
                        Contributing RawArticles (L2 Similarity & L3 NER Gate)
                      </h6>
                      <Button
                        size="sm"
                        variant="outline-primary"
                        onClick={() => setShowAddToCluster(true)}
                      >
                        <i className="bi bi-plus-lg me-1" />
                        Add Item
                      </Button>
                    </div>
                    <div className="d-flex flex-column gap-2">
                      {selectedStory.sources.map((src) => (
                        <div
                          key={src.id}
                          className="p-2 px-3 rounded-2"
                          style={{ border: '1px solid var(--panel-border)' }}
                        >
                          <div className="d-flex justify-content-between align-items-center">
                            <div className="d-flex align-items-center gap-2">
                              <strong className="small">{src.outlet}</strong>
                              <Badge bg="secondary" className="text-uppercase" style={{ fontSize: '0.62rem' }}>
                                {src.source_type || 'rss'}
                              </Badge>
                              {src.image && (
                                <Badge
                                  bg={src.image.is_representational ? 'warning' : 'info'}
                                  text="dark"
                                  style={{ fontSize: '0.62rem' }}
                                >
                                  {src.image.is_representational ? 'Img: Representational' : 'Img: Event'}
                                </Badge>
                              )}
                            </div>
                            <Badge bg="primary">Cosine Sim: {src.l2_similarity}</Badge>
                          </div>
                          <div className="small mt-1">{src.title}</div>
                          <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mt-2">
                            <div className="d-flex flex-wrap gap-1">
                              {src.ner_entities.map((ent, idx) => (
                                <Badge key={idx} bg="secondary" className="fw-normal" style={{ fontSize: '0.68rem' }}>
                                  {ent}
                                </Badge>
                              ))}
                            </div>
                            <div className="d-flex flex-wrap gap-2">
                              {src.image && (
                                <Button
                                  size="sm"
                                  variant="outline-info"
                                  onClick={() =>
                                    notify(`Set ${src.outlet} image as Cluster #${selectedStory.cluster_id} lead image`)
                                  }
                                >
                                  Set Lead Img
                                </Button>
                              )}
                              <Button
                                size="sm"
                                variant="outline-primary"
                                onClick={() => setCachedSource(src)}
                              >
                                <i className="bi bi-file-text me-1" />
                                Cached Entry
                              </Button>
                              <Button
                                as="a"
                                href={src.url}
                                target="_blank"
                                rel="noopener noreferrer"
                                size="sm"
                                variant="outline-secondary"
                              >
                                Original <i className="bi bi-box-arrow-up-right ms-1" />
                              </Button>
                              <Button
                                size="sm"
                                variant="outline-danger"
                                onClick={() =>
                                  setConfirmAction({
                                    title: 'Remove Article from Cluster',
                                    message: `Remove RawArticle #${src.raw_article_id} ("${src.title}") from Cluster #${selectedStory.cluster_id}?`,
                                    confirmLabel: 'Remove',
                                    onConfirm: () => {
                                      onRemoveArticleFromCluster?.(
                                        selectedStory.cluster_id,
                                        src.raw_article_id
                                      );
                                      notify(
                                        `Removed RawArticle #${src.raw_article_id} from Cluster #${selectedStory.cluster_id}`
                                      );
                                    },
                                  })
                                }
                              >
                                Remove
                              </Button>
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  </Card.Body>
                </Card>
              )}
            </Col>
          </Row>
        </Tab>

        <Tab eventKey="jobs" title="LLM Jobs">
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
                  {(liveEvents
                    ? liveEvents.map((ev) => ({
                        id: ev.id,
                        raw_id: ev.feed_id || '—',
                        action: ev.stage,
                        status: ev.outcome === 'ok' ? 'completed' : 'failed',
                        duration: ev.duration_ms ? `${ev.duration_ms}ms` : '—',
                        detail: ev.detail || ev.error_code || '—',
                      }))
                    : MOCK_LLM_JOBS
                  ).map((job) => (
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
        </Tab>

        <Tab eventKey="analytics" title="Keyword Analytics">
          <Card className="sumsaar-surface rounded-3">
            <Card.Body>
              <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
                <Card.Title className="h6 fw-bold mb-0">
                  Top Entities & Topics (Last {analyticsTimeframe})
                </Card.Title>
                <ButtonGroup size="sm">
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
              <Table responsive hover className="mb-0">
                <thead>
                  <tr>
                    <th>Keyword / Entity</th>
                    <th>Mentions</th>
                    <th>Trend ({analyticsTimeframe})</th>
                  </tr>
                </thead>
                <tbody>
                  {(liveKeywords
                    ? liveKeywords.map((row) => ({
                        keyword: `${row.entity_type}: ${row.entity}`,
                        count: row.count,
                        trend: 'live',
                      }))
                    : MOCK_KEYWORD_ANALYTICS[analyticsTimeframe] || []
                  ).map((row) => (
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
              <ListPaginationBar
                page={eventsQuery.page}
                totalCount={liveEvents ? eventsTotal : MOCK_LLM_JOBS.length}
                pageSize={15}
                onPageChange={(page) => setEventsQuery((p) => ({ ...p, page }))}
              />
            </Card.Body>
          </Card>
        </Tab>

        <Tab eventKey="config" title="Config & Schedules">
          <Row className="g-3">
            <Col xs={12} lg={7}>
              <Card className="sumsaar-surface rounded-3 h-100">
                <Card.Body>
                  <Card.Title className="h6 fw-bold mb-3">Celery Beat Schedules (django-celery-beat)</Card.Title>
                  <div className="d-flex flex-column gap-3">
                    {beatConfigs.map((b) => (
                      <div key={b.id} className="sumsaar-subpanel rounded-3 p-3">
                        <div className="d-flex justify-content-between align-items-center mb-2">
                          <div>
                            <div className="fw-semibold font-monospace small">{b.task}</div>
                            <div className="small sumsaar-muted">{b.desc} · queue: {b.queue}</div>
                          </div>
                          <Form.Check
                            type="switch"
                            id={`beat-enable-${b.id}`}
                            label={b.enabled ? 'Enabled' : 'Paused'}
                            checked={b.enabled}
                            onChange={(e) =>
                              setBeatConfigs((prev) =>
                                prev.map((item) =>
                                  item.id === b.id ? { ...item, enabled: e.target.checked } : item
                                )
                              )
                            }
                          />
                        </div>
                        <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 pt-2 border-top" style={{ borderColor: 'var(--panel-border)' }}>
                          <div className="small">
                            <span className="sumsaar-muted me-2">Cron:</span>
                            <Badge bg="secondary" className="font-monospace">
                              {b.cron}
                            </Badge>
                          </div>
                          <Button
                            size="sm"
                            variant="outline-primary"
                            onClick={() => setEditingSchedule(b)}
                          >
                            <i className="bi bi-sliders me-1" />
                            Modify Schedule
                          </Button>
                        </div>
                      </div>
                    ))}
                  </div>
                </Card.Body>
              </Card>
            </Col>

            <Col xs={12} lg={5}>
              <Card className="sumsaar-surface rounded-3 h-100">
                <Card.Body>
                  <Card.Title className="h6 fw-bold mb-3">Pipeline & LLM Knobs</Card.Title>
                  <Form className="d-flex flex-column gap-3">
                    <Form.Group>
                      <Form.Label className="small mb-1">
                        Cosine Similarity Threshold ({knobs.similarityThreshold})
                      </Form.Label>
                      <Form.Range
                        min={0.65}
                        max={0.95}
                        step={0.01}
                        value={knobs.similarityThreshold}
                        onChange={(e) =>
                          setKnobs((k) => ({ ...k, similarityThreshold: Number(e.target.value) }))
                        }
                      />
                    </Form.Group>

                    <Row className="g-2">
                      <Col xs={6}>
                        <Form.Group>
                          <Form.Label className="small mb-1">Cluster Window (hrs)</Form.Label>
                          <Form.Control
                            size="sm"
                            type="number"
                            className="sumsaar-input"
                            value={knobs.searchWindowHours}
                            onChange={(e) =>
                              setKnobs((k) => ({ ...k, searchWindowHours: Number(e.target.value) }))
                            }
                          />
                        </Form.Group>
                      </Col>
                      <Col xs={6}>
                        <Form.Group>
                          <Form.Label className="small mb-1">Raw Retention (days)</Form.Label>
                          <Form.Control
                            size="sm"
                            type="number"
                            className="sumsaar-input"
                            value={knobs.retentionDays}
                            onChange={(e) =>
                              setKnobs((k) => ({ ...k, retentionDays: Number(e.target.value) }))
                            }
                          />
                        </Form.Group>
                      </Col>
                    </Row>

                    <Form.Group>
                      <Form.Label className="small mb-1">LLM Endpoint</Form.Label>
                      <Form.Control
                        size="sm"
                        className="sumsaar-input font-monospace"
                        value={knobs.openaiBaseUrl}
                        onChange={(e) => setKnobs((k) => ({ ...k, openaiBaseUrl: e.target.value }))}
                      />
                    </Form.Group>

                    <Row className="g-2">
                      <Col xs={6}>
                        <Form.Group>
                          <Form.Label className="small mb-1">Model</Form.Label>
                          <Form.Control
                            size="sm"
                            className="sumsaar-input font-monospace"
                            value={knobs.summaryLlm}
                            onChange={(e) => setKnobs((k) => ({ ...k, summaryLlm: e.target.value }))}
                          />
                        </Form.Group>
                      </Col>
                      <Col xs={6}>
                        <Form.Group>
                          <Form.Label className="small mb-1">Reasoning Level</Form.Label>
                          <Form.Select
                            size="sm"
                            className="sumsaar-input"
                            value={knobs.reasoningLevel}
                            onChange={(e) =>
                              setKnobs((k) => ({ ...k, reasoningLevel: e.target.value }))
                            }
                          >
                            <option value="off">Off</option>
                            <option value="low">Low</option>
                            <option value="medium">Medium</option>
                          </Form.Select>
                        </Form.Group>
                      </Col>
                    </Row>

                    <div className="border-top pt-3" style={{ borderColor: 'var(--panel-border)' }}>
                      <div className="small fw-semibold mb-2">Per-Role LLM Endpoint Overrides</div>
                      <div className="d-flex flex-column gap-2">
                        {roleEndpoints.map((r) => (
                          <div key={r.role} className="sumsaar-subpanel rounded-2 p-2">
                            <div className="d-flex justify-content-between align-items-center">
                              <span className="small fw-semibold font-monospace">{r.role}</span>
                              <Form.Check
                                type="switch"
                                id={`role-override-${r.role}`}
                                label={r.override ? 'Custom' : 'Default'}
                                checked={r.override}
                                onChange={(e) =>
                                  setRoleEndpoints((prev) =>
                                    prev.map((item) =>
                                      item.role === r.role ? { ...item, override: e.target.checked } : item
                                    )
                                  )
                                }
                              />
                            </div>
                            {r.override && (
                              <Row className="g-2 mt-1">
                                <Col xs={12}>
                                  <Form.Control
                                    size="sm"
                                    className="sumsaar-input font-monospace"
                                    value={r.baseUrl}
                                    placeholder="http://..."
                                    onChange={(e) =>
                                      setRoleEndpoints((prev) =>
                                        prev.map((item) =>
                                          item.role === r.role ? { ...item, baseUrl: e.target.value } : item
                                        )
                                      )
                                    }
                                  />
                                </Col>
                                <Col xs={7}>
                                  <Form.Control
                                    size="sm"
                                    className="sumsaar-input font-monospace"
                                    value={r.model}
                                    onChange={(e) =>
                                      setRoleEndpoints((prev) =>
                                        prev.map((item) =>
                                          item.role === r.role ? { ...item, model: e.target.value } : item
                                        )
                                      )
                                    }
                                  />
                                </Col>
                                <Col xs={5}>
                                  <Form.Select
                                    size="sm"
                                    className="sumsaar-input"
                                    value={r.reasoning}
                                    onChange={(e) =>
                                      setRoleEndpoints((prev) =>
                                        prev.map((item) =>
                                          item.role === r.role ? { ...item, reasoning: e.target.value } : item
                                        )
                                      )
                                    }
                                  >
                                    <option value="off">Off</option>
                                    <option value="low">Low</option>
                                    <option value="medium">Medium</option>
                                  </Form.Select>
                                </Col>
                              </Row>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>

                    <div className="d-flex justify-content-end gap-2 pt-2">
                      <Button
                        size="sm"
                        variant="primary"
                        onClick={() => {
                          if (apiConnected) {
                            api
                              .saveConfig({
                                configs: [
                                  {
                                    key: 'RAW_ARTICLE_RETENTION_DAYS',
                                    value: knobs.retentionDays,
                                  },
                                ],
                                schedules: beatConfigs,
                              })
                              .catch(() => {});
                          }
                          notify('Saved Celery Beat schedules and pipeline knobs');
                        }}
                      >
                        Save Configuration
                      </Button>
                    </div>
                  </Form>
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
                      {(liveOverview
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
                        : stats.stage_errors_24h
                      ).map((row) => (
                        <tr key={row.stage}>
                          <td className="fw-semibold small">{row.stage}</td>
                          <td>
                            <Badge bg="success">{row.ok}</Badge>
                          </td>
                          <td>
                            <Badge bg={row.errors > 10 ? 'warning' : 'secondary'} text={row.errors > 10 ? 'dark' : undefined}>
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
        </Tab>
      </Tabs>

      <CachedSourceModal
        source={cachedSource}
        show={Boolean(cachedSource)}
        onHide={() => setCachedSource(null)}
      />

      <CronScheduleModal
        schedule={editingSchedule}
        show={Boolean(editingSchedule)}
        onHide={() => setEditingSchedule(null)}
        onSave={(id, newCron) => {
          setBeatConfigs((prev) =>
            prev.map((item) => (item.id === id ? { ...item, cron: newCron } : item))
          );
          notify(`Updated schedule to "${newCron}"`);
        }}
      />

      <Modal show={Boolean(inspectingFeed)} onHide={() => setInspectingFeed(null)} size="lg" centered>
        <Modal.Header closeButton>
          <Modal.Title className="h5 fw-bold">
            Source Telemetry: {inspectingFeed?.name}
          </Modal.Title>
        </Modal.Header>
        {inspectingFeed && (
          <Modal.Body>
            <div className="d-flex flex-wrap gap-2 mb-3">
              <Badge bg="secondary" className="text-uppercase">{inspectingFeed.source_type}</Badge>
              <Badge bg={inspectingFeed.health === 'healthy' ? 'success' : inspectingFeed.health === 'degraded' ? 'warning' : 'danger'} text={inspectingFeed.health === 'degraded' ? 'dark' : undefined}>
                {inspectingFeed.health}
              </Badge>
              <span className="small sumsaar-muted ms-auto">{inspectingFeed.url}</span>
            </div>

            {inspectingFeed.last_error && (
              <Alert variant="warning" className="py-2 small">
                <strong>Last Error:</strong> {inspectingFeed.last_error}
              </Alert>
            )}

            <Row className="g-2 mb-3 text-center">
              {[
                ['Fetch OK', inspectingFeed.stage_counts.fetch_ok],
                ['Fetch Err', inspectingFeed.stage_counts.fetch_err],
                ['Staged OK', inspectingFeed.stage_counts.staged_ok],
                ['Extract Drop', inspectingFeed.stage_counts.extract_drop],
                ['Playwright', inspectingFeed.stage_counts.playwright_fallback],
                ['Clustered', inspectingFeed.stage_counts.clustered],
              ].map(([label, val]) => (
                <Col xs={4} sm={2} key={label}>
                  <div className="sumsaar-subpanel rounded-2 p-2">
                    <div className="small sumsaar-muted" style={{ fontSize: '0.7rem' }}>{label}</div>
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
                          <td className="small sumsaar-muted">
                            {new Date(art.fetched_at).toLocaleString()}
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
                                      setCachedSource({
                                        id: art.id,
                                        raw_article_id: art.id,
                                        source_type: full.source_type,
                                        outlet: inspectingFeed.name,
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

              <Tab eventKey="logs" title={`Pipeline Logs (${inspectingFeed.recent_events.length})`}>
                {inspectingFeed.recent_events.length === 0 ? (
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
                      {inspectingFeed.recent_events.map((ev, idx) => (
                        <tr key={idx}>
                          <td className="small sumsaar-muted">{ev.ts}</td>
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
                <ListPaginationBar
                  page={srcQuery.page}
                  totalCount={sourceArticlesTotal}
                  pageSize={10}
                  onPageChange={(page) => setSrcQuery((p) => ({ ...p, page }))}
                />
              </Tab>
            </Tabs>
          </Modal.Body>
        )}
        <Modal.Footer>
          <Button variant="outline-secondary" size="sm" onClick={() => setInspectingFeed(null)}>
            Close
          </Button>
        </Modal.Footer>
      </Modal>

      <Modal
        show={showAddSource}
        onHide={() => {
          setShowAddSource(false);
          setEditingSourceId(null);
        }}
        centered
      >
        <Modal.Header closeButton>
          <Modal.Title className="h5 fw-bold">
            {editingSourceId ? 'Edit DataSource' : 'Add DataSource'}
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
                value={newSource.name}
                onChange={(e) => setNewSource((s) => ({ ...s, name: e.target.value }))}
              />
            </Form.Group>
            <Row className="g-2">
              <Col xs={6}>
                <Form.Group>
                  <Form.Label className="small mb-1">Source Type</Form.Label>
                  <Form.Select
                    size="sm"
                    className="sumsaar-input"
                    value={newSource.source_type}
                    onChange={(e) => setNewSource((s) => ({ ...s, source_type: e.target.value }))}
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
                    value={newSource.rate_limit_rpm}
                    onChange={(e) =>
                      setNewSource((s) => ({ ...s, rate_limit_rpm: Number(e.target.value) }))
                    }
                  />
                </Form.Group>
              </Col>
            </Row>
            <Form.Group>
              <Form.Label className="small mb-1">Feed / Source URL</Form.Label>
              <Form.Control
                size="sm"
                className="sumsaar-input"
                placeholder="https://..."
                value={newSource.url}
                onChange={(e) => setNewSource((s) => ({ ...s, url: e.target.value }))}
              />
            </Form.Group>
          </Form>
        </Modal.Body>
        <Modal.Footer>
          <Button variant="outline-secondary" size="sm" onClick={() => setShowAddSource(false)}>
            Cancel
          </Button>
          <Button
            variant="primary"
            size="sm"
            disabled={!newSource.name.trim() || !newSource.url.trim()}
            onClick={() => {
              if (editingSourceId) {
                onEditSource?.(editingSourceId, newSource);
                notify(`Updated DataSource "${newSource.name}"`);
              } else {
                onAddSource?.(newSource);
                notify(`Added DataSource "${newSource.name}"`);
              }
              setNewSource({ name: '', source_type: 'rss', url: '', rate_limit_rpm: 30 });
              setEditingSourceId(null);
              setShowAddSource(false);
            }}
          >
            {editingSourceId ? 'Update Source' : 'Save Source'}
          </Button>
        </Modal.Footer>
      </Modal>

      <Modal show={showAddToCluster} onHide={() => setShowAddToCluster(false)} size="lg" centered>
        <Modal.Header closeButton>
          <Modal.Title className="h5 fw-bold">
            Add RawArticle to Cluster #{selectedStory?.cluster_id}
          </Modal.Title>
        </Modal.Header>
        <Modal.Body>
          {unclustered.length === 0 ? (
            <div className="small sumsaar-muted">No unclustered RawArticles available.</div>
          ) : (
            <div className="d-flex flex-column gap-2">
              {unclustered.map((item) => (
                <div
                  key={item.raw_article_id}
                  className="sumsaar-subpanel rounded-2 p-2 px-3 d-flex justify-content-between align-items-center gap-2"
                >
                  <div>
                    <div className="small fw-semibold">
                      #{item.raw_article_id} · {item.title}
                    </div>
                    <div className="small sumsaar-muted">
                      {item.outlet} ({item.source_type}) · {item.published_at}
                    </div>
                  </div>
                  <Button
                    size="sm"
                    variant="primary"
                    onClick={() => {
                      onAddArticleToCluster?.(selectedStory.cluster_id, item);
                      notify(`Added RawArticle #${item.raw_article_id} to Cluster #${selectedStory.cluster_id}`);
                      setShowAddToCluster(false);
                    }}
                  >
                    Add
                  </Button>
                </div>
              ))}
            </div>
          )}
        </Modal.Body>
        <Modal.Footer>
          <Button variant="outline-secondary" size="sm" onClick={() => setShowAddToCluster(false)}>
            Close
          </Button>
        </Modal.Footer>
      </Modal>

      <Modal show={Boolean(confirmAction)} onHide={() => setConfirmAction(null)} centered>
        <Modal.Header closeButton>
          <Modal.Title className="h5 fw-bold">{confirmAction?.title}</Modal.Title>
        </Modal.Header>
        <Modal.Body className="small">{confirmAction?.message}</Modal.Body>
        <Modal.Footer>
          <Button variant="outline-secondary" size="sm" onClick={() => setConfirmAction(null)}>
            Cancel
          </Button>
          <Button
            variant="danger"
            size="sm"
            onClick={() => {
              confirmAction?.onConfirm();
              setConfirmAction(null);
            }}
          >
            {confirmAction?.confirmLabel || 'Confirm'}
          </Button>
        </Modal.Footer>
      </Modal>
    </div>
  );
}
