import { useEffect, useState } from 'react';
import { Badge, Button, Modal, Spinner } from 'react-bootstrap';
import { api } from '../api/client';
import { formatFullTimestamp, formatRelativeTime } from '../utils/formatters';

export default function CachedSourceModal({ source, show, onHide, isAdmin = false }) {
  const [loadedText, setLoadedText] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!show || !source) return;
    if (source.cached_text) {
      setLoadedText(source.cached_text);
      return;
    }
    if (!source.raw_article_id) {
      setLoadedText('No cached RawArticle found for this source URL.');
      return;
    }
    let active = true;
    setLoading(true);
    api
      .getRawArticle(source.raw_article_id)
      .then((res) => {
        if (active) setLoadedText(res.content || 'Empty cached content.');
      })
      .catch(() => {
        if (active) setLoadedText('Unable to load cached RawArticle content.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [show, source]);

  if (!source) return null;

  const textToShow = source.cached_text || loadedText;

  return (
    <Modal show={show} onHide={onHide} size="lg" centered scrollable>
      <Modal.Header closeButton>
        <Modal.Title className="h5 fw-bold d-flex align-items-center gap-2">
          <Badge bg="primary">[{source.id}]</Badge>
          <span>
            Cached RawArticle {source.raw_article_id ? `#${source.raw_article_id}` : ''}
          </span>
        </Modal.Title>
      </Modal.Header>
      <Modal.Body>
        <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
          <div>
            <div className="fw-bold d-flex align-items-center gap-2">
              <span>{source.outlet}</span>
              <Badge bg="secondary" className="text-uppercase" style={{ fontSize: '0.65rem' }}>
                {source.source_type || 'rss'}
              </Badge>
            </div>
            <div
              className="small sumsaar-muted"
              title={`Published: ${formatFullTimestamp(source.published_at)} | Cached: ${formatFullTimestamp(source.fetched_at_iso || source.fetched_at)}`}
            >
              Published: {formatRelativeTime(source.published_at, '—')} · Cached:{' '}
              {formatRelativeTime(source.fetched_at_iso || source.fetched_at, '—')}
            </div>
          </div>
          {isAdmin && <Badge bg="secondary">L2 Cosine Sim: {source.l2_similarity ?? '—'}</Badge>}
        </div>

        <h6 className="fw-bold mb-2">{source.title}</h6>

        {source.image && (
          <figure className="mb-3">
            <div className="position-relative rounded-3 overflow-hidden">
              <img
                src={source.image.url}
                alt={source.image.caption}
                className="w-100 d-block"
                style={{ maxHeight: '220px', objectFit: 'cover' }}
              />
              {source.image.is_representational && (
                <Badge bg="warning" text="dark" className="position-absolute top-0 end-0 m-2">
                  Representational
                </Badge>
              )}
            </div>
            <figcaption className="small sumsaar-muted mt-1">{source.image.caption}</figcaption>
          </figure>
        )}

        {source.ner_entities?.length > 0 && (
          <div className="d-flex flex-wrap gap-1 mb-3">
            {source.ner_entities.map((ent, idx) => (
              <Badge key={idx} bg="secondary" className="fw-normal" style={{ fontSize: '0.7rem' }}>
                {ent}
              </Badge>
            ))}
          </div>
        )}

        <div className="sumsaar-subpanel rounded-3 p-3">
          <div className="small sumsaar-muted mb-2">
            <i className="bi bi-database me-1" />
            Cached Extracted Text (PostgreSQL `RawArticle.source_data`)
          </div>
          {loading ? (
            <div className="d-flex align-items-center gap-2 small sumsaar-muted py-2">
              <Spinner size="sm" animation="border" />
              <span>Loading cached content...</span>
            </div>
          ) : (
            <div className="sumsaar-article-body" style={{ fontSize: '0.95rem' }}>
              {textToShow.split('\n\n').map((para, idx) => (
                <p key={idx} className="mb-2">
                  {para}
                </p>
              ))}
            </div>
          )}
        </div>
      </Modal.Body>
      <Modal.Footer className="d-flex justify-content-between">
        <span className="small sumsaar-muted text-truncate" style={{ maxWidth: '60%' }}>
          {source.url}
        </span>
        <div className="d-flex gap-2">
          <Button variant="outline-secondary" size="sm" onClick={onHide}>
            Close
          </Button>
          <Button
            as="a"
            href={source.url}
            target="_blank"
            rel="noopener noreferrer"
            variant="primary"
            size="sm"
          >
            Open Original Page <i className="bi bi-box-arrow-up-right ms-1" />
          </Button>
        </div>
      </Modal.Footer>
    </Modal>
  );
}
