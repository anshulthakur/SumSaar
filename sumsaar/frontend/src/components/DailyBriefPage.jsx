import { Badge, Button, Card, Col, Form, Row, Spinner } from 'react-bootstrap';
import { REGION_OPTIONS } from '../constants/preferences';
import { formatRelativeTime } from '../utils/formatters';

export default function DailyBriefPage({
  brief,
  loading = false,
  isAdmin = false,
  homeCountry = '',
  onHomeCountryChange,
  onRefreshBrief,
  onSelectArticleId,
  onSelectTopic,
  onSelectCountry,
  onBack,
}) {
  if (loading && !brief) {
    return (
      <div className="d-flex justify-content-center align-items-center py-5">
        <Spinner animation="border" size="sm" className="me-2" />
        <span className="sumsaar-muted">Loading Daily Brief...</span>
      </div>
    );
  }

  const sections = brief?.sections || [];
  const bullets = brief?.overview_bullets || [];
  const highlights = brief?.personalized_highlights || [];
  const countries = brief?.top_countries || [];
  const entities = brief?.top_entities || [];

  const clusterToArticle = new Map();
  sections.forEach((sec) => {
    (sec.items || []).forEach((it) => {
      if (it.cluster_id && it.article_id) {
        clusterToArticle.set(Number(it.cluster_id), it.article_id);
      }
    });
  });
  highlights.forEach((it) => {
    if (it.cluster_id && it.article_id && !clusterToArticle.has(Number(it.cluster_id))) {
      clusterToArticle.set(Number(it.cluster_id), it.article_id);
    }
  });

  return (
    <div className="d-flex flex-column gap-3">
      <div className="d-flex flex-wrap justify-content-between align-items-center gap-2">
        <div>
          <div className="d-flex flex-wrap align-items-center gap-2">
            <h2 className="h4 fw-bold mb-0">{brief?.headline || 'Daily Brief'}</h2>
            {brief?.user_country && (
              <Badge bg="info" text="dark">
                Region: {brief.user_country}
              </Badge>
            )}
          </div>
          <div className="small sumsaar-muted">
            Bird&apos;s-eye executive summary of top corroborated stories
            {brief?.generated_at ? ` · Updated ${formatRelativeTime(brief.generated_at, '')}` : ''}
          </div>
        </div>
        <div className="d-flex flex-wrap align-items-center gap-2">
          {onHomeCountryChange && (
            <Form.Select
              size="sm"
              className="sumsaar-input"
              style={{ width: 'auto' }}
              value={homeCountry}
              onChange={(e) => onHomeCountryChange(e.target.value)}
              aria-label="Brief Region"
            >
              {REGION_OPTIONS.map((opt) => (
                <option key={opt.value || 'global'} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </Form.Select>
          )}
          {isAdmin && onRefreshBrief && (
            <Button size="sm" variant="outline-primary" onClick={onRefreshBrief}>
              <i className="bi bi-arrow-clockwise me-1" />
              Regenerate Brief
            </Button>
          )}
          <Button size="sm" variant="outline-secondary" onClick={onBack}>
            <i className="bi bi-arrow-left me-1" />
            Back to Feed
          </Button>
        </div>
      </div>

      <Card className="sumsaar-surface rounded-3">
        <Card.Body>
          <Card.Title className="h6 fw-bold mb-3">
            <i className="bi bi-binoculars me-2" />
            The Big Picture
          </Card.Title>
          {bullets.length === 0 ? (
            <div className="small sumsaar-muted">
              No corroborated stories available yet for this window.
            </div>
          ) : (
            <ul className="mb-0 ps-3 d-flex flex-column gap-2">
              {bullets.map((b, idx) => (
                <li key={idx} className="small">
                  <span>{b.text}</span>
                  {(b.cluster_ids || []).length > 0 && (
                    <span className="ms-2 d-inline-flex flex-wrap gap-1">
                      {b.cluster_ids.map((cid) => {
                        const artId = clusterToArticle.get(Number(cid));
                        return (
                          <Button
                            key={cid}
                            size="sm"
                            variant="outline-secondary"
                            className="py-0 px-1"
                            style={{ fontSize: '0.7rem' }}
                            disabled={!artId}
                            onClick={() => artId && onSelectArticleId?.(artId)}
                          >
                            Zoom #{cid}
                          </Button>
                        );
                      })}
                    </span>
                  )}
                </li>
              ))}
            </ul>
          )}
        </Card.Body>
      </Card>

      {highlights.length > 0 && (
        <Card className="sumsaar-surface rounded-3">
          <Card.Body>
            <Card.Title className="h6 fw-bold mb-3">
              <i className="bi bi-stars me-2" />
              For You &amp; Your Region (Balanced Global + Local)
            </Card.Title>
            <Row className="g-2">
              {highlights.map((item) => (
                <Col key={item.article_id} xs={12} md={6}>
                  <div
                    className="sumsaar-subpanel rounded-3 p-3 h-100 sumsaar-clickable"
                    onClick={() => onSelectArticleId?.(item.article_id)}
                  >
                    <div className="d-flex flex-wrap justify-content-between align-items-center gap-1 mb-1">
                      <div className="d-flex flex-wrap gap-1">
                        {(item.relevance_reasons || []).map((r) => (
                          <Badge key={r} bg="primary" className="fw-normal">
                            {r}
                          </Badge>
                        ))}
                      </div>
                      <Badge bg="secondary" className="fw-normal">
                        {item.sources_count} sources
                      </Badge>
                    </div>
                    <div className="fw-semibold small mb-1">{item.headline}</div>
                    {item.tldr && <div className="small sumsaar-muted">{item.tldr}</div>}
                  </div>
                </Col>
              ))}
            </Row>
          </Card.Body>
        </Card>
      )}

      {(countries.length > 0 || entities.length > 0) && (
        <Card className="sumsaar-surface rounded-3">
          <Card.Body className="d-flex flex-column gap-2">
            {countries.length > 0 && (
              <div className="d-flex flex-wrap align-items-center gap-2">
                <span className="small fw-semibold sumsaar-muted">Active Regions:</span>
                {countries.map((c) => (
                  <Button
                    key={c.code}
                    size="sm"
                    variant="outline-secondary"
                    className="py-0 px-2"
                    onClick={() => onSelectCountry?.(c.code)}
                  >
                    {c.name} ({c.count})
                  </Button>
                ))}
              </div>
            )}
            {entities.length > 0 && (
              <div className="d-flex flex-wrap align-items-center gap-2">
                <span className="small fw-semibold sumsaar-muted">Key Entities:</span>
                {entities.map((e) => (
                  <Badge
                    key={`${e.entity}-${e.entity_type}`}
                    bg="secondary"
                    className="fw-normal"
                  >
                    {e.entity} ({e.count})
                  </Badge>
                ))}
              </div>
            )}
          </Card.Body>
        </Card>
      )}

      <Row className="g-3">
        {sections.map((sec) => (
          <Col key={sec.topic} xs={12} lg={6}>
            <Card className="sumsaar-surface rounded-3 h-100">
              <Card.Body>
                <div className="d-flex justify-content-between align-items-center mb-2">
                  <Card.Title className="h6 fw-bold mb-0">{sec.topic}</Card.Title>
                  <Button
                    size="sm"
                    variant="link"
                    className="p-0 text-decoration-none small"
                    onClick={() => onSelectTopic?.(sec.topic)}
                  >
                    Filter Feed →
                  </Button>
                </div>
                <div className="d-flex flex-column gap-2">
                  {(sec.items || []).map((item) => (
                    <div
                      key={item.article_id}
                      className="sumsaar-subpanel rounded-2 p-2 sumsaar-clickable"
                      onClick={() => onSelectArticleId?.(item.article_id)}
                    >
                      <div className="d-flex justify-content-between align-items-start gap-2">
                        <span className="fw-semibold small">{item.headline}</span>
                        <Badge bg="secondary" className="text-nowrap fw-normal">
                          {item.sources_count} src
                        </Badge>
                      </div>
                      {item.tldr && (
                        <div className="small sumsaar-muted mt-1">{item.tldr}</div>
                      )}
                    </div>
                  ))}
                </div>
              </Card.Body>
            </Card>
          </Col>
        ))}
      </Row>
    </div>
  );
}
