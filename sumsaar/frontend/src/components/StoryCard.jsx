import { memo } from 'react';
import { Badge, Button, Card, Col } from 'react-bootstrap';

function StoryCard({
  story,
  isAdmin = false,
  searchQuery = '',
  onSelectStory,
  onToggleLike,
  onToggleDownvote,
  onToggleBookmark,
  onToggleFollowStory,
}) {
  const summaryText = story.tldr || story.summary || '';

  return (
    <Col xs={12} lg={6}>
      <Card className="sumsaar-card h-100 rounded-3 overflow-hidden">
        {story.lead_image && (
          <div
            className="position-relative sumsaar-clickable"
            onClick={() => onSelectStory?.(story)}
          >
            <img
              src={story.lead_image.url}
              alt={story.lead_image.caption}
              className="w-100 d-block"
              style={{ height: '180px', objectFit: 'cover' }}
            />
            {story.lead_image.is_representational && (
              <Badge
                bg="dark"
                className="position-absolute bottom-0 end-0 m-2 opacity-75"
                style={{ fontSize: '0.68rem' }}
              >
                Representational · {story.lead_image.credit}
              </Badge>
            )}
          </div>
        )}
        <Card.Body className="d-flex flex-column">
          <div className="d-flex justify-content-between align-items-center gap-2 mb-2">
            <div className="d-flex flex-wrap gap-1">
              <Badge
                bg={story.status === 'developing' ? 'warning' : 'success'}
                text={story.status === 'developing' ? 'dark' : undefined}
                className="text-uppercase"
                style={{ fontSize: '0.68rem' }}
              >
                {story.status}
              </Badge>
              {(story.topics || []).map((t) => (
                <Badge
                  key={t}
                  bg="secondary"
                  className="fw-normal"
                  style={{ fontSize: '0.7rem' }}
                >
                  {t}
                </Badge>
              ))}
            </div>
            <span className="small sumsaar-muted text-nowrap">{story.updated_at}</span>
          </div>

          <Card.Title
            className="h5 fw-bold sumsaar-clickable mb-2"
            onClick={() => onSelectStory?.(story)}
          >
            {story.headline}
          </Card.Title>

          <Card.Text className="sumsaar-muted small flex-grow-1 mb-3">
            {summaryText}
          </Card.Text>

          <div
            className="d-flex flex-wrap justify-content-between align-items-center gap-2 pt-2 border-top"
            style={{ borderColor: 'var(--panel-border)' }}
          >
            <div className="d-flex align-items-center gap-3 small sumsaar-muted">
              <span>
                <i className="bi bi-diagram-3 me-1" />
                {(story.sources || []).length} sources
              </span>
              {story.read_time && (
                <span>
                  <i className="bi bi-clock me-1" />
                  {story.read_time}
                </span>
              )}
              {isAdmin && searchQuery.trim() && (
                <span>
                  RRF: <strong>{story.rrf_score}</strong>
                </span>
              )}
            </div>

            <div className="d-flex align-items-center gap-1">
              {onToggleLike && (
                <Button
                  variant={story.liked ? 'primary' : 'outline-secondary'}
                  size="sm"
                  onClick={() => onToggleLike(story.id)}
                  title="Upvote story"
                >
                  <i
                    className={
                      story.liked ? 'bi bi-hand-thumbs-up-fill me-1' : 'bi bi-hand-thumbs-up me-1'
                    }
                  />
                  {story.likes || 0}
                </Button>
              )}
              {onToggleDownvote && (
                <Button
                  variant={story.downvoted ? 'danger' : 'outline-secondary'}
                  size="sm"
                  onClick={() => onToggleDownvote(story.id)}
                  title="Downvote (show less like this)"
                  aria-label="Downvote story"
                >
                  <i
                    className={
                      story.downvoted
                        ? 'bi bi-hand-thumbs-down-fill me-1'
                        : 'bi bi-hand-thumbs-down me-1'
                    }
                  />
                  {story.downvotes || 0}
                </Button>
              )}
              {onToggleBookmark && (
                <Button
                  variant={story.bookmarked ? 'primary' : 'outline-secondary'}
                  size="sm"
                  onClick={() => onToggleBookmark(story.id)}
                  title="Bookmark"
                >
                  <i className={story.bookmarked ? 'bi bi-bookmark-fill' : 'bi bi-bookmark'} />
                </Button>
              )}
              {onToggleFollowStory && (
                <Button
                  variant={story.following ? 'info' : 'outline-secondary'}
                  size="sm"
                  onClick={() => onToggleFollowStory(story.id)}
                  title="Follow developing story"
                >
                  <i className={story.following ? 'bi bi-bell-fill' : 'bi bi-bell'} />
                </Button>
              )}
              <Button variant="primary" size="sm" onClick={() => onSelectStory?.(story)}>
                Read
              </Button>
            </div>
          </div>
        </Card.Body>
      </Card>
    </Col>
  );
}

export default memo(StoryCard);
