import { Card, Row } from 'react-bootstrap';
import { ListPaginationBar } from './ListToolbar';
import StoryCard from './StoryCard';

export default function StoryGrid({
  stories,
  isAdmin = false,
  searchQuery = '',
  onSelectStory,
  onToggleLike,
  onToggleDownvote,
  onToggleBookmark,
  onToggleFollowStory,
  emptyTitle = 'No stories match the current filters',
  emptySubtitle = 'Try adjusting your filters or search query.',
  page,
  totalCount,
  pageSize,
  onPageChange,
  onPageSizeChange,
  pageSizeOptions,
}) {
  const handlePageChange = (nextPage) => {
    onPageChange?.(nextPage);
    if (typeof window !== 'undefined' && typeof window.scrollTo === 'function') {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  };

  if (!stories || stories.length === 0) {
    return (
      <Card className="sumsaar-surface text-center p-5">
        <Card.Body>
          <i className="bi bi-inbox fs-2 sumsaar-muted d-block mb-2" />
          <div className="fw-semibold">{emptyTitle}</div>
          <div className="small sumsaar-muted mt-1">{emptySubtitle}</div>
        </Card.Body>
      </Card>
    );
  }

  return (
    <>
      <Row className="g-3">
        {stories.map((story) => (
          <StoryCard
            key={story.id}
            story={story}
            isAdmin={isAdmin}
            searchQuery={searchQuery}
            onSelectStory={onSelectStory}
            onToggleLike={onToggleLike}
            onToggleDownvote={onToggleDownvote}
            onToggleBookmark={onToggleBookmark}
            onToggleFollowStory={onToggleFollowStory}
          />
        ))}
      </Row>
      {onPageChange && (
        <ListPaginationBar
          page={page}
          totalCount={totalCount}
          pageSize={pageSize}
          onPageChange={handlePageChange}
          onPageSizeChange={onPageSizeChange}
          pageSizeOptions={pageSizeOptions}
        />
      )}
    </>
  );
}
