import { useState } from 'react';
import { Alert, Badge, Button, Card, Form, Nav } from 'react-bootstrap';

const SITE_DOMAIN = import.meta.env.VITE_SITE_DOMAIN || 'sumsaar.com';
const SUPPORT_EMAIL = import.meta.env.VITE_SUPPORT_EMAIL || 'support@sumsaar.com';
const BOT_NAME = import.meta.env.VITE_BOT_NAME || 'narada-bot';

const SECTIONS = [
  { key: 'about', label: 'About & Positioning' },
  { key: 'publishers', label: 'Publishers & Bot' },
  { key: 'terms', label: 'Terms of Service' },
  { key: 'privacy', label: 'Privacy & Telemetry' },
];

export default function CompliancePage({ section = 'about', onSelectSection, onBack }) {
  const activeKey = SECTIONS.some((s) => s.key === section) ? section : 'about';
  const [umamiDisabled, setUmamiDisabled] = useState(
    () => typeof window !== 'undefined' && localStorage.getItem('umami.disabled') === '1'
  );

  const handleToggleTelemetry = (checked) => {
    const nextDisabled = !checked;
    setUmamiDisabled(nextDisabled);
    if (typeof window !== 'undefined') {
      if (nextDisabled) {
        localStorage.setItem('umami.disabled', '1');
      } else {
        localStorage.removeItem('umami.disabled');
      }
    }
  };

  return (
    <div className="mx-auto" style={{ maxWidth: '880px' }}>
      <div className="d-flex align-items-center justify-content-between mb-3">
        <Button variant="outline-secondary" size="sm" onClick={onBack}>
          <i className="bi bi-arrow-left me-1" />
          Back to Feed
        </Button>
        <Badge bg="secondary" className="fw-normal">
          {SITE_DOMAIN}
        </Badge>
      </div>

      <Card className="sumsaar-surface rounded-3">
        <Card.Header className="bg-transparent border-bottom" style={{ borderColor: 'var(--panel-border)' }}>
          <Nav variant="tabs" activeKey={activeKey} onSelect={(k) => k && onSelectSection?.(k)}>
            {SECTIONS.map((sec) => (
              <Nav.Item key={sec.key}>
                <Nav.Link eventKey={sec.key} style={{ color: 'var(--text-color)' }}>
                  {sec.label}
                </Nav.Link>
              </Nav.Item>
            ))}
          </Nav>
        </Card.Header>

        <Card.Body className="p-4">
          {activeKey === 'about' && (
            <div>
              <h2 className="h4 fw-bold mb-3">About SumSaar</h2>
              <p>
                <strong>SumSaar</strong> ({SITE_DOMAIN}) is an independent, non-commercial civic-tech
                <strong> Evolving Event Tracker &amp; Factual Briefing Companion</strong>. It is built to
                help readers cut through information overload by grouping related reporting into living
                stories, extracting verifiable facts and timelines, and pointing readers directly to primary
                publishers for full-depth journalism.
              </p>
              <Alert variant="info" className="small mb-3">
                <i className="bi bi-info-circle me-2" />
                <strong>Companion, not a replacement:</strong> SumSaar does not host paywalled articles
                or replace original reporting. Every briefing includes inline citations and direct links to
                the contributing outlets.
              </Alert>
              <h3 className="h6 fw-bold mt-4">AI &amp; Accuracy Disclaimer</h3>
              <p className="small sumsaar-muted mb-0">
                Briefings and timelines are synthesized automatically by language models from linked
                third-party sources and may occasionally contain omissions or errors. Always verify
                critical details against the linked primary reporting.
              </p>
            </div>
          )}

          {activeKey === 'publishers' && (
            <div>
              <h2 className="h4 fw-bold mb-3">Publisher Opt-Out &amp; Crawler Policy ({BOT_NAME})</h2>
              <p>
                SumSaar operates the <code>{BOT_NAME}</code> ingestion agent (
                <code>{BOT_NAME}/1.0 (+https://{SITE_DOMAIN}/bot)</code>) to discover public RSS/Atom feeds
                and extract atomic facts for multi-source event tracking and outbound attribution.
              </p>
              <ul className="mb-3">
                <li>
                  <strong>robots.txt &amp; AI Directives:</strong> <code>{BOT_NAME}</code> honors{' '}
                  <code>robots.txt</code> disallow rules as well as <code>noai</code> /{' '}
                  <code>noimageai</code> meta and header directives.
                </li>
                <li>
                  <strong>No Paywall Bypass:</strong> We never bypass login walls, paywalls, or anti-bot
                  challenges.
                </li>
                <li>
                  <strong>Direct Referral Traffic:</strong> Every story links directly to contributing
                  publishers via inline citations and the <em>Read Full Coverage</em> section.
                </li>
              </ul>
              <Alert variant="secondary" className="mb-0">
                <div className="fw-semibold mb-1">24–48 Hour Takedown &amp; Domain Blacklist</div>
                <p className="small mb-0">
                  If you are a publisher or rights holder and want a feed, domain, or summary excluded or
                  removed, email{' '}
                  <a href={`mailto:${SUPPORT_EMAIL}`}>{SUPPORT_EMAIL}</a>. Valid requests are processed
                  and blacklisted within 24–48 hours.
                </p>
              </Alert>
            </div>
          )}

          {activeKey === 'terms' && (
            <div>
              <h2 className="h4 fw-bold mb-3">Terms of Service &amp; Attribution</h2>
              <p>
                By accessing <strong>{SITE_DOMAIN}</strong>, you agree to use the service for lawful,
                informational purposes.
              </p>
              <ul>
                <li>
                  <strong>Third-Party Content Ownership:</strong> SumSaar claims no ownership over linked
                  news articles, headlines, or publisher trademarks. All rights remain with their
                  respective publishers.
                </li>
                <li>
                  <strong>No Warranty:</strong> AI-generated briefings and timelines are provided &ldquo;as
                  is&rdquo; without warranty of completeness or accuracy.
                </li>
                <li>
                  <strong>Abuse &amp; Rate Limits:</strong> Automated scraping of SumSaar APIs or attempts
                  to circumvent authentication/throttles are prohibited.
                </li>
              </ul>
              <p className="small sumsaar-muted mb-0">
                Questions or legal/DMCA notices: <a href={`mailto:${SUPPORT_EMAIL}`}>{SUPPORT_EMAIL}</a>
              </p>
            </div>
          )}

          {activeKey === 'privacy' && (
            <div>
              <h2 className="h4 fw-bold mb-3">Privacy &amp; Telemetry Notice</h2>
              <p>
                SumSaar collects only the minimum data needed to personalize your reading feed and
                understand aggregate product usage.
              </p>
              <ul>
                <li>
                  <strong>Essential Cookies &amp; Local Storage:</strong> Used for Django session
                  authentication, CSRF protection, theme preference, and page-size settings.
                </li>
                <li>
                  <strong>Reader Personalization:</strong> If you sign in, your followed/excluded topics,
                  bookmarks, likes, and downvotes are stored in your <code>UserProfile</code> and{' '}
                  <code>UserInteraction</code> records to rank and filter your feed.
                </li>
                <li>
                  <strong>Cookieless Web Analytics (Umami):</strong> We use self-hosted, cookieless Umami
                  analytics to measure aggregate traffic and outbound publisher referrals without storing
                  personally identifiable information.
                </li>
              </ul>

              <Card
                className="p-3 mt-3"
                style={{ backgroundColor: 'var(--bg-color)', borderColor: 'var(--panel-border)' }}
              >
                <Form.Check
                  type="switch"
                  id="umami-opt-out-switch"
                  label="Allow anonymous aggregate web analytics (Umami)"
                  checked={!umamiDisabled}
                  onChange={(e) => handleToggleTelemetry(e.target.checked)}
                />
                <div className="small sumsaar-muted mt-1">
                  Status: {umamiDisabled ? 'Opted out on this browser' : 'Enabled (cookieless)'}.
                </div>
              </Card>
            </div>
          )}
        </Card.Body>
      </Card>
    </div>
  );
}
