import { useEffect, useState } from 'react';
import { Badge, Button, ButtonGroup, Card, Col, Form, Modal, Pagination, Row } from 'react-bootstrap';
import { formatRelativeTime } from '../../utils/formatters';
import { mapArticle } from '../../utils/mappers';
import ClusterGraph from '../ClusterGraph';

export default function OpsWorkbenchTab({
  stories,
  unclustered,
  selectedClusterId,
  setSelectedClusterId,
  apiConnected,
  api,
  onUpdateClusterStatus,
  onAddArticleToCluster,
  onRemoveArticleFromCluster,
  onSetClusterLeadImage,
  onRefreshStories,
  onInspectSource,
  setConfirmAction,
  notify,
}) {
  const [workbenchView, setWorkbenchView] = useState('graph');
  const [clusterSearch, setClusterSearch] = useState('');
  const [clusterSort, setClusterSort] = useState('newest');
  const [clusterStatusFilter, setClusterStatusFilter] = useState('all');
  const [clusterPage, setClusterPage] = useState(1);
  const [serverClusters, setServerClusters] = useState(null);
  const [serverTotal, setServerTotal] = useState(0);
  const [showAddToCluster, setShowAddToCluster] = useState(false);
  const [showSplitMerge, setShowSplitMerge] = useState(false);
  const [splitUrls, setSplitUrls] = useState([]);
  const [mergeSourceId, setMergeSourceId] = useState('');

  const CLUSTERS_PER_PAGE = 6;

  useEffect(() => {
    if (!apiConnected || !api?.getArticles) {
      setServerClusters(null);
      return;
    }
    let active = true;
    const sortMap = {
      newest: 'newest',
      oldest: 'oldest',
      updated: 'last_modified',
      sources: 'sources',
    };
    const timer = setTimeout(() => {
      api
        .getArticles({
          page: clusterPage,
          page_size: CLUSTERS_PER_PAGE,
          sort: sortMap[clusterSort] || 'newest',
          status: clusterStatusFilter !== 'all' ? clusterStatusFilter : '',
          q: clusterSearch.trim(),
        })
        .then((res) => {
          if (!active) return;
          const list = Array.isArray(res) ? res : res?.results || [];
          setServerClusters(list.map(mapArticle));
          setServerTotal(Array.isArray(res) ? list.length : res?.count ?? list.length);
        })
        .catch(() => {
          if (active) setServerClusters(null);
        });
    }, 200);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [apiConnected, clusterPage, clusterSort, clusterStatusFilter, clusterSearch]);

  const q = clusterSearch.trim().toLowerCase();
  const localFilteredClusters = stories
    .filter((s) => {
      if (clusterStatusFilter !== 'all' && s.status !== clusterStatusFilter) return false;
      if (!q) return true;
      return (
        String(s.cluster_id).includes(q) ||
        (s.headline || '').toLowerCase().includes(q)
      );
    })
    .sort((a, b) => {
      if (clusterSort === 'oldest') return (a.cluster_id || 0) - (b.cluster_id || 0);
      if (clusterSort === 'sources') return (b.sources?.length || 0) - (a.sources?.length || 0);
      if (clusterSort === 'updated') {
        return new Date(b.updated_iso || 0).getTime() - new Date(a.updated_iso || 0).getTime();
      }
      return (b.cluster_id || 0) - (a.cluster_id || 0);
    });

  const usingServer = serverClusters !== null;
  const totalClustersCount = usingServer ? serverTotal : localFilteredClusters.length;
  const totalClusterPages = Math.max(1, Math.ceil(totalClustersCount / CLUSTERS_PER_PAGE));
  const safeClusterPage = Math.min(clusterPage, totalClusterPages);
  const pagedClusters = usingServer
    ? serverClusters
    : localFilteredClusters.slice(
        (safeClusterPage - 1) * CLUSTERS_PER_PAGE,
        safeClusterPage * CLUSTERS_PER_PAGE
      );
  const activePool = usingServer ? [...serverClusters, ...stories] : localFilteredClusters;
  const selectedStory =
    activePool.find((s) => s.cluster_id === selectedClusterId) || pagedClusters[0] || stories[0];

  return (
    <>
      <div className="d-flex justify-content-between align-items-center mb-2">
        <Button
          size="sm"
          variant="outline-primary"
          disabled={!apiConnected}
          onClick={() =>
            setConfirmAction({
              title: 'Compact Duplicate Clusters',
              message:
                'Scan developing clusters for semantic overlaps, re-synthesize from primary RawArticles, and mark absorbed duplicates as merged?',
              variant: 'primary',
              confirmLabel: 'Compact Clusters',
              showPriorityToggle: true,
              defaultPriority: 'immediate',
              onConfirm: (priority = 'immediate') => {
                api
                  .compactClusters(priority)
                  .then(() =>
                    notify(`Queued developing cluster compaction (${priority}) on LLM worker`)
                  )
                  .catch(() => notify('Failed to queue cluster compaction'));
              },
            })
          }
        >
          <i className="bi bi-arrows-collapse me-1" />
          Compact Clusters
        </Button>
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
          stories={pagedClusters}
          selectedClusterId={selectedClusterId}
          onSelectCluster={setSelectedClusterId}
        />
      )}

      <Row className="g-3">
        <Col xs={12} lg={4}>
          <Card className="sumsaar-surface rounded-3">
            <Card.Body>
              <div className="d-flex justify-content-between align-items-center mb-2">
                <Card.Title className="h6 fw-bold mb-0">
                  Story Clusters ({totalClustersCount})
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
              <div className="d-flex gap-2 mb-2">
                <Form.Select
                  size="sm"
                  className="sumsaar-input"
                  aria-label="Sort clusters"
                  value={clusterSort}
                  onChange={(e) => {
                    setClusterSort(e.target.value);
                    setClusterPage(1);
                  }}
                >
                  <option value="newest">Newest (#ID)</option>
                  <option value="oldest">Oldest (#ID)</option>
                  <option value="updated">Recently Updated</option>
                  <option value="sources">Most Sources</option>
                </Form.Select>
                <Form.Select
                  size="sm"
                  className="sumsaar-input"
                  aria-label="Filter cluster status"
                  value={clusterStatusFilter}
                  onChange={(e) => {
                    setClusterStatusFilter(e.target.value);
                    setClusterPage(1);
                  }}
                >
                  <option value="all">All Status</option>
                  <option value="developing">Developing</option>
                  <option value="settled">Settled</option>
                  <option value="archived">Archived</option>
                  <option value="rejected">Rejected / Noise</option>
                </Form.Select>
              </div>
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
                    <div className="small sumsaar-muted mt-1" style={{ fontSize: '0.72rem' }}>
                      {s.sources?.length || 0} source{(s.sources?.length || 0) === 1 ? '' : 's'}
                      {s.updated_iso ? ` · ${formatRelativeTime(s.updated_iso, '')}` : ''}
                    </div>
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
                      onClick={() => setClusterPage((p) => Math.min(totalClusterPages, p + 1))}
                    />
                  </Pagination>
                </div>
              )}
            </Card.Body>
          </Card>
        </Col>

        <Col xs={12} lg={8}>
          {selectedStory && (
            <Card className="sumsaar-surface rounded-3">
              <Card.Body>
                <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
                  <h5 className="fw-bold mb-0">
                    Cluster #{selectedStory.cluster_id} Ground-Truthing
                  </h5>
                  <div className="d-flex flex-wrap gap-1">
                    <Button
                      size="sm"
                      variant="outline-primary"
                      onClick={() => {
                        const run = (priority = 'immediate') => {
                          if (apiConnected) {
                            api
                              .clusterAction(selectedStory.cluster_id, 'resynthesize', { priority })
                              .then(() =>
                                notify(
                                  `Dispatched re-synthesis (${priority}) for Cluster #${selectedStory.cluster_id}`
                                )
                              )
                              .catch(() =>
                                notify(
                                  `Failed to dispatch re-synthesis for Cluster #${selectedStory.cluster_id}`
                                )
                              );
                          } else {
                            notify(
                              `Dispatched re-synthesis (${priority}) for Cluster #${selectedStory.cluster_id}`
                            );
                          }
                        };
                        if (setConfirmAction) {
                          setConfirmAction({
                            title: 'Re-synthesize Story Cluster',
                            message: `Re-run full primary-source synthesis for Cluster #${selectedStory.cluster_id} ("${selectedStory.headline}")?`,
                            variant: 'primary',
                            confirmLabel: 'Re-synthesize',
                            showPriorityToggle: true,
                            defaultPriority: 'immediate',
                            onConfirm: run,
                          });
                        } else {
                          run('immediate');
                        }
                      }}
                    >
                      Re-synthesize
                    </Button>
                    <Button
                      size="sm"
                      variant="outline-warning"
                      onClick={() => {
                        setSplitUrls([]);
                        const firstOther = activePool.find(
                          (s) => s.cluster_id !== selectedStory.cluster_id
                        );
                        setMergeSourceId(firstOther ? String(firstOther.cluster_id) : '');
                        setShowSplitMerge(true);
                      }}
                    >
                      Split / Merge
                    </Button>
                    <Button
                      size="sm"
                      variant="outline-success"
                      onClick={() =>
                        setConfirmAction({
                          title: 'Settle Story Cluster',
                          message: `Mark Cluster #${selectedStory.cluster_id} ("${selectedStory.headline}") as settled?`,
                          variant: 'warning',
                          confirmLabel: 'Settle',
                          onConfirm: () => {
                            onUpdateClusterStatus(selectedStory.cluster_id, 'settled');
                            notify(`Marked Cluster #${selectedStory.cluster_id} as settled`);
                          },
                        })
                      }
                    >
                      Settle
                    </Button>
                    <Button
                      size="sm"
                      variant="outline-danger"
                      onClick={() =>
                        setConfirmAction({
                          title: 'Prune Cluster as Noise',
                          message: `Mark Cluster #${selectedStory.cluster_id} ("${selectedStory.headline}") as rejected/noise and hide it from public feeds?`,
                          variant: 'danger',
                          confirmLabel: 'Prune Noise',
                          onConfirm: () => {
                            onUpdateClusterStatus(selectedStory.cluster_id, 'rejected');
                            notify(`Pruned Cluster #${selectedStory.cluster_id} as rejected/noise`);
                          },
                        })
                      }
                    >
                      Prune Noise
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
                          <Badge
                            bg="secondary"
                            className="text-uppercase"
                            style={{ fontSize: '0.62rem' }}
                          >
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
                            <Badge
                              key={idx}
                              bg="secondary"
                              className="fw-normal"
                              style={{ fontSize: '0.68rem' }}
                            >
                              {ent}
                            </Badge>
                          ))}
                        </div>
                        <div className="d-flex flex-wrap gap-2">
                          {src.image && (
                            <Button
                              size="sm"
                              variant="outline-info"
                              onClick={() => {
                                const leadPayload = {
                                  url: src.image.url,
                                  caption: src.image.caption,
                                  credit: src.outlet,
                                  is_representational: src.image.is_representational,
                                };
                                if (apiConnected) {
                                  api
                                    .setClusterLeadImage(selectedStory.cluster_id, leadPayload)
                                    .then(() => {
                                      onSetClusterLeadImage?.(selectedStory.cluster_id, leadPayload);
                                      notify(
                                        `Set ${src.outlet} image as Cluster #${selectedStory.cluster_id} lead image`
                                      );
                                    })
                                    .catch(() =>
                                      notify(
                                        `Failed to update lead image for Cluster #${selectedStory.cluster_id}`
                                      )
                                    );
                                } else {
                                  onSetClusterLeadImage?.(selectedStory.cluster_id, leadPayload);
                                  notify(
                                    `Set ${src.outlet} image as Cluster #${selectedStory.cluster_id} lead image`
                                  );
                                }
                              }}
                            >
                              Set Lead Img
                            </Button>
                          )}
                          <Button
                            size="sm"
                            variant="outline-primary"
                            onClick={() => onInspectSource(src)}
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
                      notify(
                        `Added RawArticle #${item.raw_article_id} to Cluster #${selectedStory.cluster_id}`
                      );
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

      <Modal show={showSplitMerge} onHide={() => setShowSplitMerge(false)} size="lg" centered>
        <Modal.Header closeButton>
          <Modal.Title className="h5 fw-bold">
            Split / Merge Cluster #{selectedStory?.cluster_id}
          </Modal.Title>
        </Modal.Header>
        <Modal.Body>
          {selectedStory && (
            <div className="d-flex flex-column gap-4">
              <div>
                <h6 className="fw-bold mb-2">Split Selected Sources into a New Cluster</h6>
                <div className="small sumsaar-muted mb-2">
                  Select 1 to {Math.max(0, selectedStory.sources.length - 1)} source(s) to move out
                  into a separate cluster.
                </div>
                <div className="d-flex flex-column gap-1 mb-2">
                  {selectedStory.sources.map((src) => (
                    <Form.Check
                      key={src.url}
                      type="checkbox"
                      id={`split-${src.raw_article_id || src.url}`}
                      label={`${src.outlet} — ${src.title}`}
                      checked={splitUrls.includes(src.url)}
                      onChange={() =>
                        setSplitUrls((prev) =>
                          prev.includes(src.url)
                            ? prev.filter((u) => u !== src.url)
                            : [...prev, src.url]
                        )
                      }
                    />
                  ))}
                </div>
                <Button
                  size="sm"
                  variant="warning"
                  disabled={
                    !apiConnected ||
                    splitUrls.length === 0 ||
                    splitUrls.length >= selectedStory.sources.length
                  }
                  onClick={() => {
                    api
                      .splitCluster(selectedStory.cluster_id, splitUrls)
                      .then((res) => {
                        notify(
                          `Split ${splitUrls.length} source(s) into new Cluster #${res?.new_cluster_id}`
                        );
                        setShowSplitMerge(false);
                        onRefreshStories?.();
                      })
                      .catch(() => notify('Failed to split cluster'));
                  }}
                >
                  Split Selected ({splitUrls.length})
                </Button>
              </div>

              <hr className="my-0" />

              <div>
                <h6 className="fw-bold mb-2">Merge Another Cluster Into #{selectedStory.cluster_id}</h6>
                <div className="d-flex gap-2 align-items-center">
                  <Form.Select
                    size="sm"
                    className="sumsaar-input"
                    value={mergeSourceId}
                    onChange={(e) => setMergeSourceId(e.target.value)}
                  >
                    {stories
                      .filter((s) => s.cluster_id !== selectedStory.cluster_id)
                      .map((s) => (
                        <option key={s.cluster_id} value={s.cluster_id}>
                          #{s.cluster_id} — {s.headline}
                        </option>
                      ))}
                  </Form.Select>
                  <Button
                    size="sm"
                    variant="danger"
                    disabled={!apiConnected || !mergeSourceId}
                    onClick={() => {
                      const srcId = Number(mergeSourceId);
                      api
                        .mergeCluster(selectedStory.cluster_id, srcId)
                        .then(() => {
                          notify(
                            `Merged Cluster #${srcId} into Cluster #${selectedStory.cluster_id}`
                          );
                          setShowSplitMerge(false);
                          onRefreshStories?.();
                        })
                        .catch(() => notify('Failed to merge clusters'));
                    }}
                  >
                    Merge Into #{selectedStory.cluster_id}
                  </Button>
                </div>
              </div>
            </div>
          )}
        </Modal.Body>
        <Modal.Footer>
          <Button variant="outline-secondary" size="sm" onClick={() => setShowSplitMerge(false)}>
            Close
          </Button>
        </Modal.Footer>
      </Modal>
    </>
  );
}
