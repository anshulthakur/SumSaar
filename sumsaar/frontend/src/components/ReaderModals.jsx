import { useState } from 'react';
import { Badge, Button, Form, ListGroup, Modal } from 'react-bootstrap';
import { ALL_TOPICS } from '../constants/topics';

export function PreferencesModal({
  show,
  onHide,
  followedTopics,
  onToggleFollowTopic,
  pageSize,
  onPageSizeChange,
  sortOrder,
  onSortOrderChange,
  bookmarkedStories,
  onOpenProfile,
  onOpenStory,
  onSave,
}) {
  return (
    <Modal show={show} onHide={onHide} centered>
      <Modal.Header closeButton>
        <Modal.Title className="h5 fw-bold">Quick Preferences & Saved</Modal.Title>
      </Modal.Header>
      <Modal.Body>
        <div className="mb-3">
          <div className="fw-semibold small mb-2">Broad Categories (For You)</div>
          <div className="d-flex flex-wrap gap-2">
            {ALL_TOPICS.map((topic) => (
              <Form.Check
                key={`follow-${topic}`}
                type="switch"
                id={`follow-${topic}`}
                label={topic}
                checked={followedTopics.includes(topic)}
                onChange={() => onToggleFollowTopic(topic)}
              />
            ))}
          </div>
        </div>

        <div className="mb-3 d-flex flex-wrap gap-3 align-items-center">
          <Form.Group className="flex-grow-1">
            <Form.Label className="small mb-1">Stories / Page</Form.Label>
            <Form.Select
              size="sm"
              className="sumsaar-input"
              value={pageSize}
              onChange={(e) => onPageSizeChange(Number(e.target.value))}
            >
              {[4, 8, 12, 24, 40].map((n) => (
                <option key={n} value={n}>
                  {n} / page
                </option>
              ))}
            </Form.Select>
          </Form.Group>
          <Form.Group className="flex-grow-1">
            <Form.Label className="small mb-1">Default Sort</Form.Label>
            <Form.Select
              size="sm"
              className="sumsaar-input"
              value={sortOrder}
              onChange={(e) => onSortOrderChange(e.target.value)}
            >
              <option value="last_modified">Last Modified</option>
              <option value="newest">Newest Added</option>
              <option value="oldest">Oldest First</option>
              <option value="sources">Most Sources</option>
            </Form.Select>
          </Form.Group>
        </div>

        <div className="mb-3">
          <Button size="sm" variant="outline-primary" onClick={onOpenProfile}>
            <i className="bi bi-person-gear me-1" />
            Manage Followed Topics & Profile →
          </Button>
        </div>

        <div>
          <div className="fw-semibold small mb-2">
            Bookmarked Stories ({bookmarkedStories.length})
          </div>
          {bookmarkedStories.length === 0 ? (
            <div className="small sumsaar-muted">No bookmarked stories yet.</div>
          ) : (
            <ListGroup variant="flush">
              {bookmarkedStories.map((b) => (
                <ListGroup.Item
                  key={b.id}
                  className="px-0 py-2 bg-transparent d-flex justify-content-between align-items-center gap-2"
                  style={{ color: 'var(--text-color)', borderColor: 'var(--panel-border)' }}
                >
                  <span
                    className="small sumsaar-clickable"
                    onClick={() => onOpenStory(b.id)}
                  >
                    {b.headline}
                  </span>
                  <Badge bg="secondary">{b.status}</Badge>
                </ListGroup.Item>
              ))}
            </ListGroup>
          )}
        </div>
      </Modal.Body>
      <Modal.Footer>
        <Button variant="primary" size="sm" onClick={onSave}>
          Done
        </Button>
      </Modal.Footer>
    </Modal>
  );
}

export function LoginModal({ show, onHide, onLogin }) {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const handleClose = () => {
    setUsername('');
    setPassword('');
    setError('');
    onHide();
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setSubmitting(true);
    try {
      await onLogin(username, password);
      setUsername('');
      setPassword('');
    } catch {
      setError('Invalid username or password.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Modal show={show} onHide={handleClose} centered>
      <Form onSubmit={handleSubmit}>
        <Modal.Header closeButton>
          <Modal.Title className="h5 fw-bold">Sign In</Modal.Title>
        </Modal.Header>
        <Modal.Body>
          {error && <div className="text-danger small mb-2">{error}</div>}
          <div className="d-flex flex-column gap-3">
            <Form.Group>
              <Form.Label className="small mb-1">Username</Form.Label>
              <Form.Control
                size="sm"
                className="sumsaar-input"
                autoComplete="username"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                required
              />
            </Form.Group>
            <Form.Group>
              <Form.Label className="small mb-1">Password</Form.Label>
              <Form.Control
                size="sm"
                type="password"
                className="sumsaar-input"
                autoComplete="current-password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
              />
            </Form.Group>
          </div>
        </Modal.Body>
        <Modal.Footer>
          <Button variant="outline-secondary" size="sm" type="button" onClick={handleClose}>
            Cancel
          </Button>
          <Button variant="primary" size="sm" type="submit" disabled={submitting}>
            {submitting ? 'Signing In...' : 'Sign In'}
          </Button>
        </Modal.Footer>
      </Form>
    </Modal>
  );
}
