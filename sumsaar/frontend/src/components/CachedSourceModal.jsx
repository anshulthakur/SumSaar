import { Badge, Button, Modal } from 'react-bootstrap';

export default function CachedSourceModal({ source, show, onHide }) {
  if (!source) return null;

  return (
    <Modal show={show} onHide={onHide} size="lg" centered scrollable>
      <Modal.Header closeButton>
        <Modal.Title className="h5 fw-bold d-flex align-items-center gap-2">
          <Badge bg="primary">[{source.id}]</Badge>
          <span>Cached RawArticle #{source.raw_article_id}</span>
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
            <div className="small sumsaar-muted">
              Published: {source.published_at} · Cached: {source.fetched_at}
            </div>
          </div>
          <Badge bg="secondary">L2 Cosine Sim: {source.l2_similarity}</Badge>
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
          <div className="sumsaar-article-body" style={{ fontSize: '0.95rem' }}>
            {source.cached_text.split('\n\n').map((para, idx) => (
              <p key={idx} className="mb-2">
                {para}
              </p>
            ))}
          </div>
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
