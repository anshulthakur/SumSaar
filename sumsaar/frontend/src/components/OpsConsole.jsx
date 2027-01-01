import { useEffect, useState } from 'react';
import { Alert, Badge, Button, Form, Modal, Tab, Tabs } from 'react-bootstrap';
import { api } from '../api/client';
import CachedSourceModal from './CachedSourceModal';
import OpsAnalyticsTab from './ops/OpsAnalyticsTab';
import OpsConfigTab from './ops/OpsConfigTab';
import OpsJobsTab from './ops/OpsJobsTab';
import OpsOverviewTab from './ops/OpsOverviewTab';
import OpsSourcesTab from './ops/OpsSourcesTab';
import OpsWorkbenchTab from './ops/OpsWorkbenchTab';
import SourceInspectorModal from './ops/SourceInspectorModal';

export default function OpsConsole({
  stories,
  feeds,
  unclustered = [],
  apiConnected = false,
  activeTab = 'overview',
  onSelectTab,
  onToggleFeedStatus,
  onTriggerFeedFetch,
  onBulkSourceAction,
  onAddSource,
  onEditSource,
  onDeleteSource,
  onUpdateClusterStatus,
  onAddArticleToCluster,
  onRemoveArticleFromCluster,
  onSetClusterLeadImage,
  onRefreshStories,
  onTopTopicsChange,
}) {
  const [selectedClusterId, setSelectedClusterId] = useState(stories[0]?.cluster_id || null);
  const [actionBanner, setActionBanner] = useState(null);
  const [cachedSource, setCachedSource] = useState(null);
  const [inspectingFeed, setInspectingFeed] = useState(null);
  const [inspectTab, setInspectTab] = useState('items');
  const [sourceArticles, setSourceArticles] = useState([]);
  const [sourceArticlesTotal, setSourceArticlesTotal] = useState(0);
  const [srcQuery, setSrcQuery] = useState({ page: 1, sort: 'newest', dateFrom: '', dateTo: '', q: '' });
  const [eventsTotal, setEventsTotal] = useState(0);
  const [eventsQuery, setEventsQuery] = useState({ page: 1, sort: 'newest', dateFrom: '', dateTo: '', q: '' });
  const [analyticsTimeframe, setAnalyticsTimeframe] = useState('24h');
  const [confirmAction, setConfirmAction] = useState(null);
  const [confirmPriority, setConfirmPriority] = useState('immediate');

  const openConfirmAction = (cfg) => {
    setConfirmPriority(cfg?.defaultPriority || 'immediate');
    setConfirmAction(cfg);
  };

  const [liveOverview, setLiveOverview] = useState(null);
  const [liveEvents, setLiveEvents] = useState(null);
  const [liveKeywords, setLiveKeywords] = useState(null);
  const [liveFeedback, setLiveFeedback] = useState({ topics: [], clusters: [] });

  const [beatConfigs, setBeatConfigs] = useState([
    { id: 'fetch', task: 'fetch_articles_task', queue: 'ingestion', cron: '*/15 * * * *', enabled: false, desc: 'Poll active DB DataSources' },
    { id: 'resynth', task: 'resynthesize_developing_clusters', queue: 'llm', cron: '0 */6 * * *', enabled: false, desc: 'Full re-synthesis of developing stories' },
    { id: 'archive', task: 'archive_expired_raw_articles', queue: 'ingestion', cron: '0 2 * * *', enabled: false, desc: 'Cold-archive RawArticles past N-day window' },
  ]);

  const [knobs, setKnobs] = useState({
    similarityThreshold: 0.72,
    searchWindowHours: 48,
    retentionDays: 7,
    topTopicsCount: 12,
    enableNoiseGate: true,
    noiseFilterPatterns:
      'lottery result, lottery results, bumper lottery, daily horoscope, weekly horoscope, monthly horoscope, astrology prediction, panchangam, daily crossword, sudoku puzzle, sponsored post, partner content, affiliate link',
    openaiBaseUrl: 'http://192.168.111.150:11434/v1',
    summaryLlm: 'qwen3.5:4b',
    reasoningLevel: 'off',
    numCtx: 8192,
  });

  const [roleEndpoints, setRoleEndpoints] = useState([
    { role: 'FactExtractor', label: 'Step 1: Fact Extraction', override: false, baseUrl: 'http://192.168.111.150:11434/v1', model: 'qwen3.5:4b', reasoning: 'off', apiKey: '', maxTokens: '' },
    { role: 'TimelineReconciler', label: 'Step 2: Timeline Reconciliation', override: false, baseUrl: 'http://192.168.111.150:11434/v1', model: 'qwen3.5:4b', reasoning: 'off', apiKey: '', maxTokens: '' },
    { role: 'Summarizer', label: 'New Stories & Compaction', override: false, baseUrl: 'http://192.168.111.150:11434/v1', model: 'qwen3.5:4b', reasoning: 'off', apiKey: '', maxTokens: '' },
    { role: 'StoryUpdater', label: 'Step 3: Narrative Synthesis', override: false, baseUrl: 'http://192.168.111.150:11434/v1', model: 'qwen3.5:4b', reasoning: 'off', apiKey: '', maxTokens: '' },
    { role: 'TldrGenerator', label: 'Step 4: TL;DR Summary', override: false, baseUrl: 'http://192.168.111.150:11434/v1', model: 'qwen3.5:4b', reasoning: 'off', apiKey: '', maxTokens: '' },
    { role: 'DailyBriefGenerator', label: 'Daily Brief Synthesis', override: false, baseUrl: 'http://192.168.111.150:11434/v1', model: 'qwen3.5:4b', reasoning: 'off', apiKey: '', maxTokens: '' },
  ]);

  const notify = (msg) => {
    setActionBanner(msg);
    setTimeout(() => setActionBanner(null), 3500);
  };

  useEffect(() => {
    if (!apiConnected) return;
    let active = true;
    const loadOps = async () => {
      try {
        const [ov, cfg] = await Promise.all([
          api.getPipelineOverview(),
          api.getConfig(),
        ]);
        if (!active) return;
        setLiveOverview(ov);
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
        const cfgMap = Object.fromEntries((cfg?.configs || []).map((c) => [c.key, c.value]));
        setKnobs((k) => ({
          ...k,
          retentionDays: Number(cfgMap.RAW_ARTICLE_RETENTION_DAYS ?? k.retentionDays),
          similarityThreshold: Number(cfgMap.SIMILARITY_THRESHOLD ?? k.similarityThreshold),
          searchWindowHours: Number(cfgMap.BREAKING_WINDOW_HOURS ?? k.searchWindowHours),
          topTopicsCount: Number(cfgMap.TOP_N_TOPICS ?? k.topTopicsCount),
          enableNoiseGate:
            cfgMap.ENABLE_NOISE_GATE === undefined
              ? k.enableNoiseGate
              : Boolean(cfgMap.ENABLE_NOISE_GATE),
          noiseFilterPatterns: Array.isArray(cfgMap.NOISE_FILTER_PATTERNS)
            ? cfgMap.NOISE_FILTER_PATTERNS.join(', ')
            : cfgMap.NOISE_FILTER_PATTERNS || k.noiseFilterPatterns,
          openaiBaseUrl: cfgMap.OPENAI_BASE_URL || k.openaiBaseUrl,
          summaryLlm: cfgMap.SUMMARY_LLM || k.summaryLlm,
          reasoningLevel: cfgMap.LLM_REASONING_LEVEL || k.reasoningLevel,
          numCtx: Number(cfgMap.LLM_NUM_CTX ?? k.numCtx),
        }));
        if (cfgMap.LLM_ROLE_OVERRIDES && typeof cfgMap.LLM_ROLE_OVERRIDES === 'object') {
          setRoleEndpoints((prev) =>
            prev.map((r) => {
              const ov = cfgMap.LLM_ROLE_OVERRIDES[r.role];
              return ov
                ? {
                    ...r,
                    override: true,
                    baseUrl: ov.base_url || r.baseUrl,
                    model: ov.model || r.model,
                    reasoning: ov.reasoning || r.reasoning,
                    apiKey: ov.api_key || '',
                    maxTokens: ov.max_tokens || '',
                  }
                : r;
            })
          );
        }
      } catch {
        // Keep last state on transient error
      }
    };
    loadOps();
    const timer = setInterval(() => {
      if (typeof document === 'undefined' || !document.hidden) {
        loadOps();
      }
    }, 15000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [apiConnected]);

  useEffect(() => {
    if (!apiConnected) return;
    Promise.all([
      api.getKeywordAnalytics(analyticsTimeframe),
      api.getFeedbackAnalytics(analyticsTimeframe),
    ])
      .then(([kw, fb]) => {
        setLiveKeywords(kw?.results || []);
        setLiveFeedback({ topics: fb?.topics || [], clusters: fb?.clusters || [], flags: fb?.flags || [] });
      })
      .catch(() => {});
  }, [apiConnected, analyticsTimeframe]);

  useEffect(() => {
    if (!apiConnected) return;
    let active = true;
    const fetchEvents = () => {
      api
        .getEvents({
          page: eventsQuery.page,
          page_size: 15,
          sort: eventsQuery.sort,
          date_from: eventsQuery.dateFrom,
          date_to: eventsQuery.dateTo,
          stage: eventsQuery.stage && eventsQuery.stage !== 'all' ? eventsQuery.stage : '',
          outcome: eventsQuery.outcome && eventsQuery.outcome !== 'all' ? eventsQuery.outcome : '',
          q: eventsQuery.q,
        })
        .then((ev) => {
          if (!active) return;
          const list = Array.isArray(ev) ? ev : ev?.results || [];
          setLiveEvents(list);
          setEventsTotal(Array.isArray(ev) ? ev.length : ev?.count || list.length);
        })
        .catch(() => {});
    };
    fetchEvents();
    const timer = setInterval(() => {
      if (typeof document === 'undefined' || !document.hidden) {
        fetchEvents();
      }
    }, 15000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [apiConnected, eventsQuery]);

  useEffect(() => {
    if (!apiConnected || !inspectingFeed) return;
    const ctrl = new AbortController();
    Promise.all([
      api.getSourceEvents(inspectingFeed.id, { page_size: 20 }),
      api.getSourceArticles(inspectingFeed.id, {
        page: srcQuery.page,
        page_size: 10,
        sort: srcQuery.sort,
        date_from: srcQuery.dateFrom,
        date_to: srcQuery.dateTo,
        q: srcQuery.q,
      }),
    ])
      .then(([events, articles]) => {
        if (ctrl.signal.aborted) return;
        const evList = Array.isArray(events) ? events : events?.results || [];
        const artList = Array.isArray(articles) ? articles : articles?.results || [];
        setInspectingFeed((prev) =>
          prev && prev.id === inspectingFeed.id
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
        setSourceArticlesTotal(
          Array.isArray(articles) ? artList.length : articles?.count || artList.length
        );
      })
      .catch(() => {
        if (!ctrl.signal.aborted) {
          notify('Failed to load source inspector data');
        }
      });
    return () => ctrl.abort();
  }, [apiConnected, inspectingFeed?.id, srcQuery]);

  const openSourceInspector = (feed, defaultTab = 'items') => {
    setInspectTab(defaultTab);
    setSourceArticles([]);
    setSourceArticlesTotal(0);
    setSrcQuery({ page: 1, sort: 'newest', dateFrom: '', dateTo: '', q: '' });
    setInspectingFeed(feed);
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
        <Badge bg={apiConnected ? 'success' : 'danger'} className="px-3 py-2">
          <i className="bi bi-activity me-1" />
          {apiConnected ? 'Live DRF API Connected' : 'API Disconnected'}
        </Badge>
      </div>

      {actionBanner && (
        <Alert variant="info" dismissible onClose={() => setActionBanner(null)} className="py-2">
          {actionBanner}
        </Alert>
      )}

      <Tabs
        activeKey={activeTab}
        onSelect={(k) => onSelectTab?.(k || 'overview')}
        className="mb-3"
        mountOnEnter
        unmountOnExit
      >
        <Tab eventKey="overview" title="Pipeline Overview">
          <OpsOverviewTab
            liveOverview={liveOverview}
            beatConfigs={beatConfigs}
            knobs={knobs}
          />
        </Tab>

        <Tab eventKey="feeds" title={`Sources (${feeds.length})`}>
          <OpsSourcesTab
            feeds={feeds}
            apiConnected={apiConnected}
            api={api}
            onOpenInspector={openSourceInspector}
            onTriggerFeedFetch={onTriggerFeedFetch}
            onBulkAction={(ids, action) => {
              onBulkSourceAction?.(ids, action);
              notify(
                action === 'fetch'
                  ? `Queued fetch for ${ids.length} selected source(s)`
                  : `Paused ${ids.length} selected source(s)`
              );
            }}
            onToggleFeedStatus={onToggleFeedStatus}
            onAddSource={onAddSource}
            onEditSource={onEditSource}
            onDeleteSource={onDeleteSource}
            setConfirmAction={openConfirmAction}
            notify={notify}
          />
        </Tab>

        <Tab eventKey="workbench" title="Cluster Workbench">
          <OpsWorkbenchTab
            stories={stories}
            unclustered={unclustered}
            selectedClusterId={selectedClusterId}
            setSelectedClusterId={setSelectedClusterId}
            apiConnected={apiConnected}
            api={api}
            onUpdateClusterStatus={onUpdateClusterStatus}
            onAddArticleToCluster={onAddArticleToCluster}
            onRemoveArticleFromCluster={onRemoveArticleFromCluster}
            onSetClusterLeadImage={onSetClusterLeadImage}
            onRefreshStories={onRefreshStories}
            onInspectSource={setCachedSource}
            setConfirmAction={openConfirmAction}
            notify={notify}
          />
        </Tab>

        <Tab eventKey="jobs" title="LLM Jobs">
          <OpsJobsTab
            liveEvents={liveEvents}
            eventsTotal={eventsTotal}
            eventsQuery={eventsQuery}
            setEventsQuery={setEventsQuery}
            onOpenCluster={(clusterId) => {
              setSelectedClusterId(clusterId);
              onSelectTab?.('workbench');
            }}
            onInspectRawArticle={(rawId) =>
              setCachedSource({
                id: rawId,
                raw_article_id: rawId,
                title: `RawArticle #${rawId}`,
                outlet: 'RawArticle Cache',
                source_type: 'rss',
              })
            }
            onRescueRawArticle={(rawId, priority = 'immediate') => {
              if (!apiConnected) {
                notify(`Queued RawArticle #${rawId} (${priority}, bypassing noise gate)`);
                return;
              }
              api
                .reprocessRawArticle(rawId, priority)
                .then(() =>
                  notify(`Queued RawArticle #${rawId} (${priority}, bypassing noise gate)`)
                )
                .catch(() => notify(`Failed to reprocess RawArticle #${rawId}`));
            }}
            onRetryEvents={(payload) => {
              if (!apiConnected) {
                notify('Queued retry in mock mode');
                return;
              }
              api
                .retryPipelineEvents(payload)
                .then((res) =>
                  notify(
                    `Queued ${res?.queued ?? 0} RawArticle(s) for retry (${res?.priority || 'immediate'})`
                  )
                )
                .catch(() => notify('Failed to queue retry'));
            }}
            setConfirmAction={openConfirmAction}
          />
        </Tab>

        <Tab eventKey="analytics" title="Analytics & Feedback">
          <OpsAnalyticsTab
            liveKeywords={liveKeywords}
            liveFeedback={liveFeedback}
            analyticsTimeframe={analyticsTimeframe}
            setAnalyticsTimeframe={setAnalyticsTimeframe}
            setConfirmAction={openConfirmAction}
            onPruneCluster={(clusterId) => {
              onUpdateClusterStatus(clusterId, 'rejected');
              setLiveFeedback((prev) =>
                prev
                  ? {
                      ...prev,
                      clusters: (prev.clusters || []).filter((c) => c.cluster_id !== clusterId),
                    }
                  : prev
              );
              if (apiConnected) {
                api
                  .getFeedbackAnalytics(analyticsTimeframe)
                  .then((fb) => setLiveFeedback(fb))
                  .catch(() => {});
                onRefreshStories?.();
              }
              notify(`Pruned Cluster #${clusterId} as rejected/noise`);
            }}
            onFlagAction={(flagId, action) => {
              setLiveFeedback((prev) =>
                prev
                  ? { ...prev, flags: (prev.flags || []).filter((f) => f.id !== flagId) }
                  : prev
              );
              if (apiConnected) {
                api.flagAction(flagId, action).catch(() => {});
              }
              notify(`Marked Flag #${flagId} as ${action}`);
            }}
          />
        </Tab>

        <Tab eventKey="config" title="Config & Schedules">
          <OpsConfigTab
            beatConfigs={beatConfigs}
            setBeatConfigs={setBeatConfigs}
            knobs={knobs}
            setKnobs={setKnobs}
            roleEndpoints={roleEndpoints}
            setRoleEndpoints={setRoleEndpoints}
            apiConnected={apiConnected}
            api={api}
            notify={notify}
            onTopTopicsChange={onTopTopicsChange}
          />
        </Tab>
      </Tabs>

      <CachedSourceModal
        source={cachedSource}
        show={Boolean(cachedSource)}
        onHide={() => setCachedSource(null)}
      />

      <SourceInspectorModal
        feed={inspectingFeed}
        onHide={() => setInspectingFeed(null)}
        inspectTab={inspectTab}
        setInspectTab={setInspectTab}
        sourceArticles={sourceArticles}
        sourceArticlesTotal={sourceArticlesTotal}
        srcQuery={srcQuery}
        setSrcQuery={setSrcQuery}
        api={api}
        onSelectCachedSource={setCachedSource}
      />

      <Modal show={Boolean(confirmAction)} onHide={() => setConfirmAction(null)} centered>
        <Modal.Header closeButton>
          <Modal.Title className="h5 fw-bold">{confirmAction?.title}</Modal.Title>
        </Modal.Header>
        <Modal.Body className="small d-flex flex-column gap-3">
          <div>{confirmAction?.message || confirmAction?.body}</div>
          {confirmAction?.showPriorityToggle && (
            <Form.Group>
              <Form.Label className="small fw-semibold mb-1">Queue Priority</Form.Label>
              <Form.Select
                size="sm"
                className="sumsaar-input"
                aria-label="Modal queue priority"
                value={confirmPriority}
                onChange={(e) => setConfirmPriority(e.target.value)}
              >
                <option value="immediate">Immediate (Jump ahead of background queue)</option>
                <option value="normal">Normal (Append to background queue)</option>
              </Form.Select>
            </Form.Group>
          )}
        </Modal.Body>
        <Modal.Footer>
          <Button variant="outline-secondary" size="sm" onClick={() => setConfirmAction(null)}>
            Cancel
          </Button>
          <Button
            variant={confirmAction?.variant || 'danger'}
            size="sm"
            onClick={() => {
              confirmAction?.onConfirm(confirmPriority);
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
