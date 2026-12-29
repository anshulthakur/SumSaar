import { Container } from 'react-bootstrap';

const SUPPORT_EMAIL = import.meta.env.VITE_SUPPORT_EMAIL || 'support@sumsaar.com';

export default function SiteFooter({ onNavigate }) {
  const links = [
    { label: 'About', path: '/about' },
    { label: 'Publishers & Bot', path: '/publishers' },
    { label: 'Terms', path: '/terms' },
    { label: 'Privacy & Telemetry', path: '/privacy' },
  ];

  return (
    <footer
      className="mt-5 py-4 border-top small sumsaar-muted"
      style={{ borderColor: 'var(--panel-border)', backgroundColor: 'var(--panel-bg)' }}
    >
      <Container fluid="xl" className="d-flex flex-wrap justify-content-between align-items-center gap-2">
        <div>
          <span className="fw-semibold" style={{ color: 'var(--text-color)' }}>
            SumSaar
          </span>{' '}
          — AI-assisted factual briefings linked to primary reporting. Contact:{' '}
          <a href={`mailto:${SUPPORT_EMAIL}`}>{SUPPORT_EMAIL}</a>
        </div>
        <nav aria-label="Compliance navigation" className="d-flex flex-wrap gap-3">
          {links.map((item) => (
            <button
              key={item.path}
              type="button"
              className="btn btn-link btn-sm p-0 text-decoration-none sumsaar-muted"
              onClick={() => onNavigate?.(item.path)}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </Container>
    </footer>
  );
}
