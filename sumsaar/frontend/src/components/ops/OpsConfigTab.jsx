import { useState } from 'react';
import { Badge, Button, Card, Col, Form, Row } from 'react-bootstrap';
import CronScheduleModal from '../CronScheduleModal';

export default function OpsConfigTab({
  beatConfigs,
  setBeatConfigs,
  knobs,
  setKnobs,
  roleEndpoints,
  setRoleEndpoints,
  apiConnected,
  api,
  notify,
  onTopTopicsChange,
}) {
  const [editingSchedule, setEditingSchedule] = useState(null);

  const persistSchedules = (nextSchedules, msg) => {
    setBeatConfigs(nextSchedules);
    if (apiConnected) {
      api
        .saveConfig({ schedules: nextSchedules })
        .then(() => notify(msg))
        .catch(() => notify('Failed to save schedule to backend'));
    } else {
      notify(msg);
    }
  };

  return (
    <>
      <Row className="g-3">
        <Col xs={12} lg={7}>
          <Card className="sumsaar-surface rounded-3 h-100">
            <Card.Body>
              <Card.Title className="h6 fw-bold mb-3">
                Celery Beat Schedules (django-celery-beat)
              </Card.Title>
              <div className="d-flex flex-column gap-3">
                {beatConfigs.map((b) => (
                  <div key={b.id} className="sumsaar-subpanel rounded-3 p-3">
                    <div className="d-flex justify-content-between align-items-center mb-2">
                      <div>
                        <div className="fw-semibold font-monospace small">{b.task}</div>
                        <div className="small sumsaar-muted">
                          {b.desc} · queue: {b.queue}
                        </div>
                      </div>
                      <Form.Check
                        type="switch"
                        id={`beat-enable-${b.id}`}
                        label={b.enabled ? 'Enabled' : 'Paused'}
                        checked={b.enabled}
                        onChange={(e) => {
                          const enabled = e.target.checked;
                          const next = beatConfigs.map((item) =>
                            item.id === b.id ? { ...item, enabled } : item
                          );
                          persistSchedules(
                            next,
                            `${enabled ? 'Enabled' : 'Paused'} "${b.task}"`
                          );
                        }}
                      />
                    </div>
                    <div
                      className="d-flex flex-wrap justify-content-between align-items-center gap-2 pt-2 border-top"
                      style={{ borderColor: 'var(--panel-border)' }}
                    >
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
                  <Col xs={4}>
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
                  <Col xs={4}>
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
                  <Col xs={4}>
                    <Form.Group>
                      <Form.Label className="small mb-1">Top Topics (N)</Form.Label>
                      <Form.Control
                        size="sm"
                        type="number"
                        min={3}
                        max={50}
                        className="sumsaar-input"
                        value={knobs.topTopicsCount ?? 12}
                        onChange={(e) =>
                          setKnobs((k) => ({
                            ...k,
                            topTopicsCount: Math.max(1, Number(e.target.value) || 12),
                          }))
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
                  <div className="d-flex justify-content-between align-items-center mb-2">
                    <span className="small fw-semibold">Proactive Noise Input Gate</span>
                    <Form.Check
                      type="switch"
                      id="enable-noise-gate"
                      label={knobs.enableNoiseGate !== false ? 'Enabled' : 'Disabled'}
                      checked={knobs.enableNoiseGate !== false}
                      onChange={(e) =>
                        setKnobs((k) => ({ ...k, enableNoiseGate: e.target.checked }))
                      }
                    />
                  </div>
                  <Form.Group>
                    <Form.Label className="small sumsaar-muted mb-1">
                      Noise Filter Patterns (comma-separated, dropped before LLM)
                    </Form.Label>
                    <Form.Control
                      as="textarea"
                      rows={2}
                      size="sm"
                      className="sumsaar-input font-monospace"
                      value={knobs.noiseFilterPatterns || ''}
                      onChange={(e) =>
                        setKnobs((k) => ({ ...k, noiseFilterPatterns: e.target.value }))
                      }
                    />
                  </Form.Group>
                </div>

                <div className="border-top pt-3" style={{ borderColor: 'var(--panel-border)' }}>
                  <div className="small fw-semibold mb-2">Per-Role LLM Endpoint Overrides</div>
                  <div className="d-flex flex-column gap-2">
                    {roleEndpoints.map((r) => (
                      <div key={r.role} className="sumsaar-subpanel rounded-2 p-2">
                        <div className="d-flex justify-content-between align-items-center">
                          <div>
                            <span className="small fw-semibold font-monospace">{r.role}</span>
                            {r.label && (
                              <span className="small sumsaar-muted ms-2">{r.label}</span>
                            )}
                          </div>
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
                                      item.role === r.role
                                        ? { ...item, reasoning: e.target.value }
                                        : item
                                    )
                                  )
                                }
                              >
                                <option value="off">Off</option>
                                <option value="low">Low</option>
                                <option value="medium">Medium</option>
                              </Form.Select>
                            </Col>
                            <Col xs={7}>
                              <Form.Control
                                size="sm"
                                type="password"
                                className="sumsaar-input font-monospace"
                                placeholder="API key (optional)"
                                value={r.apiKey || ''}
                                onChange={(e) =>
                                  setRoleEndpoints((prev) =>
                                    prev.map((item) =>
                                      item.role === r.role ? { ...item, apiKey: e.target.value } : item
                                    )
                                  )
                                }
                              />
                            </Col>
                            <Col xs={5}>
                              <Form.Control
                                size="sm"
                                type="number"
                                className="sumsaar-input font-monospace"
                                placeholder="Max tokens"
                                value={r.maxTokens || ''}
                                onChange={(e) =>
                                  setRoleEndpoints((prev) =>
                                    prev.map((item) =>
                                      item.role === r.role
                                        ? { ...item, maxTokens: e.target.value }
                                        : item
                                    )
                                  )
                                }
                              />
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
                        const overridesObj = {};
                        roleEndpoints.forEach((r) => {
                          if (r.override) {
                            const entry = {
                              base_url: r.baseUrl,
                              model: r.model,
                              reasoning: r.reasoning,
                            };
                            if (r.apiKey) entry.api_key = r.apiKey;
                            if (r.maxTokens) entry.max_tokens = Number(r.maxTokens);
                            overridesObj[r.role] = entry;
                          }
                        });
                        api
                          .saveConfig({
                            configs: [
                              { key: 'RAW_ARTICLE_RETENTION_DAYS', value: knobs.retentionDays },
                              { key: 'SIMILARITY_THRESHOLD', value: knobs.similarityThreshold },
                              { key: 'BREAKING_WINDOW_HOURS', value: knobs.searchWindowHours },
                              { key: 'TOP_N_TOPICS', value: knobs.topTopicsCount ?? 12 },
                              { key: 'ENABLE_NOISE_GATE', value: knobs.enableNoiseGate !== false },
                              {
                                key: 'NOISE_FILTER_PATTERNS',
                                value: String(knobs.noiseFilterPatterns || '')
                                  .split(',')
                                  .map((s) => s.trim())
                                  .filter(Boolean),
                              },
                              { key: 'OPENAI_BASE_URL', value: knobs.openaiBaseUrl },
                              { key: 'SUMMARY_LLM', value: knobs.summaryLlm },
                              { key: 'LLM_REASONING_LEVEL', value: knobs.reasoningLevel },
                              { key: 'LLM_NUM_CTX', value: knobs.numCtx },
                              { key: 'LLM_ROLE_OVERRIDES', value: overridesObj },
                            ],
                            schedules: beatConfigs,
                          })
                          .then(() => {
                            onTopTopicsChange?.(knobs.topTopicsCount ?? 12);
                            notify('Saved Celery Beat schedules and pipeline knobs');
                          })
                          .catch(() => notify('Failed to save configuration'));
                      } else {
                        onTopTopicsChange?.(knobs.topTopicsCount ?? 12);
                        notify('Saved Celery Beat schedules and pipeline knobs');
                      }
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

      <CronScheduleModal
        schedule={editingSchedule}
        show={Boolean(editingSchedule)}
        onHide={() => setEditingSchedule(null)}
        onSave={(id, newCron) => {
          const next = beatConfigs.map((item) =>
            item.id === id ? { ...item, cron: newCron } : item
          );
          persistSchedules(next, `Updated schedule to "${newCron}"`);
        }}
      />
    </>
  );
}
