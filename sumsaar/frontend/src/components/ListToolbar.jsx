import { Col, Form, Pagination, Row } from 'react-bootstrap';

export function ListFilterBar({
  search = '',
  onSearchChange,
  searchPlaceholder = 'Search...',
  sort = 'newest',
  onSortChange,
  sortOptions = [
    { value: 'newest', label: 'Newest First' },
    { value: 'oldest', label: 'Oldest First' },
  ],
  dateFrom = '',
  onDateFromChange,
  dateTo = '',
  onDateToChange,
  extraFilters = null,
}) {
  return (
    <Row className="g-2 mb-3 align-items-center">
      {onSearchChange && (
        <Col xs={12} md={4}>
          <Form.Control
            size="sm"
            type="search"
            className="sumsaar-input"
            placeholder={searchPlaceholder}
            value={search}
            onChange={(e) => onSearchChange(e.target.value)}
          />
        </Col>
      )}
      {onSortChange && (
        <Col xs={6} md={3}>
          <Form.Select
            size="sm"
            aria-label="Sort items"
            className="sumsaar-input"
            value={sort}
            onChange={(e) => onSortChange(e.target.value)}
          >
            {sortOptions.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </Form.Select>
        </Col>
      )}
      {onDateFromChange && (
        <Col xs={6} md={2}>
          <Form.Control
            size="sm"
            type="date"
            aria-label="From date"
            className="sumsaar-input"
            title="From date"
            value={dateFrom}
            onChange={(e) => onDateFromChange(e.target.value)}
          />
        </Col>
      )}
      {onDateToChange && (
        <Col xs={6} md={2}>
          <Form.Control
            size="sm"
            type="date"
            aria-label="To date"
            className="sumsaar-input"
            title="To date"
            value={dateTo}
            onChange={(e) => onDateToChange(e.target.value)}
          />
        </Col>
      )}
      {extraFilters}
    </Row>
  );
}

export function ListPaginationBar({
  page,
  totalCount,
  pageSize,
  onPageChange,
  onPageSizeChange,
  pageSizeOptions = [4, 8, 12, 24, 40],
}) {
  const totalPages = Math.max(1, Math.ceil(totalCount / pageSize));
  if (totalCount === 0 || (totalPages <= 1 && !onPageSizeChange)) return null;

  return (
    <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mt-3">
      <div className="d-flex align-items-center gap-2 small sumsaar-muted">
        <span>
          Page {page} of {totalPages} ({totalCount} total)
        </span>
        {onPageSizeChange && (
          <Form.Select
            size="sm"
            className="sumsaar-input"
            style={{ width: 'auto' }}
            value={pageSize}
            onChange={(e) => onPageSizeChange(Number(e.target.value))}
            aria-label="Items per page"
          >
            {pageSizeOptions.map((sz) => (
              <option key={sz} value={sz}>
                {sz} / page
              </option>
            ))}
          </Form.Select>
        )}
      </div>
      {totalPages > 1 && (
        <Pagination size="sm" className="mb-0">
          <Pagination.Prev disabled={page <= 1} onClick={() => onPageChange(page - 1)} />
          <Pagination.Next
            disabled={page >= totalPages}
            onClick={() => onPageChange(page + 1)}
          />
        </Pagination>
      )}
    </div>
  );
}
