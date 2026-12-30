import { useState } from 'react';
import { Badge, Button, Card, Col, Form, InputGroup, ListGroup, Row } from 'react-bootstrap';
import { REGION_OPTIONS } from '../constants/preferences';
import { ALL_TOPICS } from '../constants/topics';

export default function ProfilePage({
  user,
  apiConnected,
  followedTopics,
  excludedTopics,
  onToggleFollowTopic,
  onToggleExcludeTopic,
  pageSize,
  onPageSizeChange,
  sortOrder,
  onSortOrderChange,
  theme,
  onToggleTheme,
  homeCountry = '',
  onHomeCountryChange,
  bookmarkedStories,
  onSelectStory,
  onToggleBookmark,
  onOpenLogin,
  onLogout,
  onBack,
}) {
  const [newTopic, setNewTopic] = useState('');

  const handleAddFollowed = (e) => {
    e.preventDefault();
    const cleaned = newTopic.trim();
    if (!cleaned) return;
    if (!followedTopics.includes(cleaned)) {
      onToggleFollowTopic(cleaned);
    }
    setNewTopic('');
  };

  const starterTopics = Array.from(new Set([...ALL_TOPICS, ...followedTopics]));

  return (
    <div>
      <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
        <div>
          <h2 className="h4 fw-bold mb-0">Profile & Preferences</h2>
          <div className="small sumsaar-muted">
            Manage followed topics, muted topics, UI knobs, and saved stories
          </div>
        </div>
        <Button size="sm" variant="outline-secondary" onClick={onBack}>
          <i className="bi bi-arrow-left me-1" />
          Back to Reader Feed
        </Button>
      </div>

      <Row className="g-3">
        <Col xs={12} lg={5}>
          <Card className="sumsaar-surface rounded-3 mb-3">
            <Card.Body>
              <Card.Title className="h6 fw-bold mb-3">Account</Card.Title>
              {apiConnected && user && (user.authenticated || user.username) ? (
                <div className="d-flex justify-content-between align-items-center gap-2">
                  <div>
                    <div className="fw-semibold">{user.username}</div>
                    <Badge bg={user.is_staff ? 'primary' : 'secondary'} className="mt-1">
                      {user.is_staff ? 'Staff / Admin' : 'Reader'}
                    </Badge>
                  </div>
                  <Button size="sm" variant="outline-danger" onClick={onLogout}>
                    Sign Out
                  </Button>
                </div>
              ) : (
                <div className="d-flex justify-content-between align-items-center gap-2">
                  <div className="small sumsaar-muted">
                    Sign in to sync your preferences across devices.
                  </div>
                  {apiConnected && (
                    <Button size="sm" variant="primary" onClick={onOpenLogin}>
                      Sign In
                    </Button>
                  )}
                </div>
              )}
            </Card.Body>
          </Card>

          <Card className="sumsaar-surface rounded-3">
            <Card.Body>
              <Card.Title className="h6 fw-bold mb-3">Display Preferences</Card.Title>
              <Form className="d-flex flex-column gap-3">
                <Form.Group>
                  <Form.Label className="small mb-1">Stories per Page</Form.Label>
                  <Form.Select
                    size="sm"
                    className="sumsaar-input"
                    value={pageSize}
                    onChange={(e) => onPageSizeChange(Number(e.target.value))}
                  >
                    {[4, 8, 12, 24, 40].map((n) => (
                      <option key={n} value={n}>
                        {n} stories / page
                      </option>
                    ))}
                  </Form.Select>
                </Form.Group>

                <Form.Group>
                  <Form.Label className="small mb-1">Default Feed Sort</Form.Label>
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

                <Form.Group>
                  <Form.Label className="small mb-1">Home Country / Region (Daily Brief)</Form.Label>
                  <Form.Select
                    size="sm"
                    className="sumsaar-input"
                    value={homeCountry}
                    onChange={(e) => onHomeCountryChange?.(e.target.value)}
                    aria-label="Home Country"
                  >
                    {REGION_OPTIONS.map((opt) => (
                      <option key={opt.value || 'global'} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </Form.Select>
                </Form.Group>

                <Form.Check
                  type="switch"
                  id="profile-theme-switch"
                  label={`Dark Mode (${theme === 'dark' ? 'On' : 'Off'})`}
                  checked={theme === 'dark'}
                  onChange={onToggleTheme}
                />
              </Form>
            </Card.Body>
          </Card>
        </Col>

        <Col xs={12} lg={7}>
          <Card className="sumsaar-surface rounded-3 mb-3">
            <Card.Body>
              <Card.Title className="h6 fw-bold mb-2">Followed Topics (For You)</Card.Title>
              <div className="small sumsaar-muted mb-3">
                Toggle topics on/off here or follow any topic directly from the main feed.
              </div>
              <Form onSubmit={handleAddFollowed} className="mb-3">
                <InputGroup size="sm" style={{ maxWidth: '320px' }}>
                  <Form.Control
                    className="sumsaar-input"
                    placeholder="Add topic to follow..."
                    value={newTopic}
                    onChange={(e) => setNewTopic(e.target.value)}
                  />
                  <Button type="submit" variant="outline-primary">
                    Follow
                  </Button>
                </InputGroup>
              </Form>
              <div className="d-flex flex-wrap gap-2">
                {starterTopics.map((topic) => {
                  const active = followedTopics.includes(topic);
                  return (
                    <Button
                      key={topic}
                      size="sm"
                      variant={active ? 'primary' : 'outline-secondary'}
                      className="rounded-pill px-3"
                      onClick={() => onToggleFollowTopic(topic)}
                    >
                      <i className={`bi ${active ? 'bi-check2-circle' : 'bi-plus-circle'} me-1`} />
                      {topic}
                    </Button>
                  );
                })}
              </div>
            </Card.Body>
          </Card>

          <Card className="sumsaar-surface rounded-3 mb-3">
            <Card.Body>
              <Card.Title className="h6 fw-bold mb-2">
                Muted / Excluded Topics ({excludedTopics.length})
              </Card.Title>
              {excludedTopics.length === 0 ? (
                <div className="small sumsaar-muted">
                  No excluded topics. You can mute any topic from the main feed.
                </div>
              ) : (
                <div className="d-flex flex-wrap gap-2">
                  {excludedTopics.map((topic) => (
                    <Button
                      key={topic}
                      size="sm"
                      variant="outline-danger"
                      className="rounded-pill px-3"
                      onClick={() => onToggleExcludeTopic(topic)}
                      title="Click to unmute"
                    >
                      {topic}
                      <i className="bi bi-x ms-1" />
                    </Button>
                  ))}
                </div>
              )}
            </Card.Body>
          </Card>

          <Card className="sumsaar-surface rounded-3">
            <Card.Body>
              <Card.Title className="h6 fw-bold mb-2">
                Saved Bookmarks ({bookmarkedStories.length})
              </Card.Title>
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
                        onClick={() => onSelectStory(b)}
                      >
                        {b.headline}
                      </span>
                      <Button
                        size="sm"
                        variant="outline-danger"
                        onClick={() => onToggleBookmark(b.id)}
                      >
                        <i className="bi bi-trash" />
                      </Button>
                    </ListGroup.Item>
                  ))}
                </ListGroup>
              )}
            </Card.Body>
          </Card>
        </Col>
      </Row>
    </div>
  );
}
