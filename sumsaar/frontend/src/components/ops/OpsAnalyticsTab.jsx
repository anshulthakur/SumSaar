import { Badge, Button, ButtonGroup, Card, Table } from 'react-bootstrap';
import { MOCK_KEYWORD_ANALYTICS } from '../../data/mockData';

export default function OpsAnalyticsTab({
  liveKeywords,
  analyticsTimeframe,
  setAnalyticsTimeframe,
}) {
  const rows = liveKeywords
    ? liveKeywords.map((row) => ({
        keyword: `${row.entity_type}: ${row.entity}`,
        count: row.count,
        trend: 'live',
      }))
    : MOCK_KEYWORD_ANALYTICS[analyticsTimeframe] || [];

  return (
    <Card className="sumsaar-surface rounded-3">
      <Card.Body>
        <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
          <Card.Title className="h6 fw-bold mb-0">
            Top Entities & Topics (Last {analyticsTimeframe})
          </Card.Title>
          <ButtonGroup size="sm">
            {['24h', '7d', '30d', '90d'].map((tf) => (
              <Button
                key={tf}
                variant={analyticsTimeframe === tf ? 'primary' : 'outline-secondary'}
                onClick={() => setAnalyticsTimeframe(tf)}
              >
                {tf}
              </Button>
            ))}
          </ButtonGroup>
        </div>
        <Table responsive hover className="mb-0">
          <thead>
            <tr>
              <th>Keyword / Entity</th>
              <th>Mentions</th>
              <th>Trend ({analyticsTimeframe})</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.keyword}>
                <td className="fw-semibold">{row.keyword}</td>
                <td>{row.count}</td>
                <td>
                  <Badge bg={row.trend.startsWith('-') ? 'secondary' : 'success'}>
                    {row.trend}
                  </Badge>
                </td>
              </tr>
            ))}
          </tbody>
        </Table>
      </Card.Body>
    </Card>
  );
}
