import { useMemo, useState } from 'react';
import { Badge, Card } from 'react-bootstrap';

export default function ClusterGraph({ stories, selectedClusterId, onSelectCluster }) {
  const [hoveredEntity, setHoveredEntity] = useState(null);

  const graph = useMemo(() => {
    const visibleStories = stories.slice(0, 6);
    const width = 760;
    const height = 400;

    // Position cluster nodes in a clean left-center arc/column
    const clusterNodes = visibleStories.map((s, idx) => {
      const y = 55 + idx * ((height - 110) / Math.max(1, visibleStories.length - 1));
      const x = 155 + (idx % 2 === 0 ? 0 : 45);
      return {
        id: s.cluster_id,
        label: `Cluster #${s.cluster_id}`,
        shortTitle: s.headline.slice(0, 28) + (s.headline.length > 28 ? '…' : ''),
        status: s.status,
        x,
        y,
        story: s,
      };
    });

    // Collect top entities/topics per cluster
    const entityMap = new Map();
    visibleStories.forEach((s) => {
      const ents = new Set();
      s.topics.forEach((t) => ents.add(t));
      s.sources.forEach((src) => {
        (src.ner_entities || []).slice(0, 2).forEach((e) => ents.add(e));
      });
      Array.from(ents)
        .slice(0, 4)
        .forEach((ent) => {
          if (!entityMap.has(ent)) entityMap.set(ent, []);
          entityMap.get(ent).push(s.cluster_id);
        });
    });

    const entitiesList = Array.from(entityMap.entries()).slice(0, 12);
    const entityNodes = entitiesList.map(([label, clusterIds], idx) => {
      const y = 36 + idx * ((height - 72) / Math.max(1, entitiesList.length - 1));
      const x = 445 + (idx % 2 === 0 ? 0 : 45);
      return { label, clusterIds, x, y };
    });

    // Selected cluster's source nodes on the far right
    const selected = visibleStories.find((s) => s.cluster_id === selectedClusterId) || visibleStories[0];
    const sourceNodes = (selected?.sources || []).map((src, idx, arr) => {
      const y =
        arr.length === 1
          ? height / 2
          : 90 + idx * ((height - 180) / Math.max(1, arr.length - 1));
      return {
        id: src.id,
        label: src.outlet,
        sim: src.l2_similarity,
        source_type: src.source_type || 'rss',
        x: 665,
        y,
      };
    });

    return { width, height, clusterNodes, entityNodes, sourceNodes, selected };
  }, [stories, selectedClusterId]);

  const selectedClusterNode = graph.clusterNodes.find(
    (c) => c.id === graph.selected?.cluster_id
  );

  return (
    <Card className="sumsaar-surface rounded-3 mb-3">
      <Card.Body>
        <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-2">
          <div className="small fw-semibold">
            Cluster ↔ Entity/Keyword ↔ Source Graph
          </div>
          <div className="d-flex flex-wrap gap-2 small">
            <Badge bg="warning" text="dark">Developing</Badge>
            <Badge bg="success">Settled</Badge>
            <Badge bg="secondary">Entity / Keyword</Badge>
            <Badge bg="primary">Source (L2 Sim)</Badge>
          </div>
        </div>

        <div className="sumsaar-subpanel rounded-3 p-2 overflow-auto">
          <svg
            viewBox={`0 0 ${graph.width} ${graph.height}`}
            style={{ width: '100%', minWidth: '580px', height: 'auto', display: 'block' }}
          >
            {/* Cluster <-> Entity edges */}
            {graph.entityNodes.map((ent) =>
              ent.clusterIds.map((cid) => {
                const cNode = graph.clusterNodes.find((c) => c.id === cid);
                if (!cNode) return null;
                const isActive =
                  cid === graph.selected?.cluster_id || hoveredEntity === ent.label;
                return (
                  <line
                    key={`ce-${cid}-${ent.label}`}
                    x1={cNode.x}
                    y1={cNode.y}
                    x2={ent.x}
                    y2={ent.y}
                    stroke={isActive ? 'var(--accent-color)' : 'var(--panel-border)'}
                    strokeWidth={isActive ? 2 : 1}
                    strokeOpacity={isActive ? 0.9 : 0.65}
                  />
                );
              })
            )}

            {/* Selected Cluster <-> Source edges */}
            {selectedClusterNode &&
              graph.sourceNodes.map((src) => {
                const midX = (selectedClusterNode.x + src.x) / 2;
                const midY = (selectedClusterNode.y + src.y) / 2;
                return (
                  <g key={`cs-${src.id}`}>
                    <line
                      x1={selectedClusterNode.x}
                      y1={selectedClusterNode.y}
                      x2={src.x}
                      y2={src.y}
                      stroke="var(--accent-color)"
                      strokeWidth={1.6}
                      strokeDasharray="4 3"
                    />
                    <text
                      x={midX}
                      y={midY - 4}
                      textAnchor="middle"
                      fontSize="10"
                      fill="var(--text-muted-color)"
                    >
                      L2 {src.sim}
                    </text>
                  </g>
                );
              })}

            {/* Cluster Nodes */}
            {graph.clusterNodes.map((c) => {
              const isSelected = c.id === graph.selected?.cluster_id;
              const isHighlightedByEntity =
                hoveredEntity &&
                graph.entityNodes
                  .find((e) => e.label === hoveredEntity)
                  ?.clusterIds.includes(c.id);
              const fill = c.status === 'developing' ? 'var(--bs-warning, #f59e0b)' : 'var(--bs-success, #198754)';
              const textFill = c.status === 'developing' ? '#111827' : 'var(--bs-white, #ffffff)';
              return (
                <g
                  key={`c-${c.id}`}
                  onClick={() => onSelectCluster(c.id)}
                  style={{ cursor: 'pointer' }}
                >
                  <circle
                    cx={c.x}
                    cy={c.y}
                    r={isSelected ? 18 : 14}
                    fill={fill}
                    stroke={isSelected || isHighlightedByEntity ? 'var(--text-color)' : 'none'}
                    strokeWidth={2.5}
                  />
                  <text
                    x={c.x}
                    y={c.y + 4}
                    textAnchor="middle"
                    fontSize="10"
                    fontWeight="700"
                    fill={textFill}
                  >
                    #{c.id}
                  </text>
                  <text
                    x={c.x - 22}
                    y={c.y + 4}
                    textAnchor="end"
                    fontSize="10"
                    fill="var(--text-color)"
                  >
                    {c.shortTitle}
                  </text>
                </g>
              );
            })}

            {/* Entity / Keyword Nodes */}
            {graph.entityNodes.map((ent) => {
              const isHovered = hoveredEntity === ent.label;
              const isForSelected = ent.clusterIds.includes(graph.selected?.cluster_id);
              return (
                <g
                  key={`e-${ent.label}`}
                  onMouseEnter={() => setHoveredEntity(ent.label)}
                  onMouseLeave={() => setHoveredEntity(null)}
                  style={{ cursor: 'pointer' }}
                >
                  <rect
                    x={ent.x - 62}
                    y={ent.y - 11}
                    width={124}
                    height={22}
                    rx={11}
                    fill={isHovered || isForSelected ? 'var(--accent-soft)' : 'var(--panel-bg)'}
                    stroke={isHovered || isForSelected ? 'var(--accent-color)' : 'var(--panel-border)'}
                    strokeWidth={1.2}
                  />
                  <text
                    x={ent.x}
                    y={ent.y + 3.5}
                    textAnchor="middle"
                    fontSize="10"
                    fill="var(--text-color)"
                  >
                    {ent.label.length > 20 ? ent.label.slice(0, 19) + '…' : ent.label}
                  </text>
                </g>
              );
            })}

            {/* Source Nodes for Selected Cluster */}
            {graph.sourceNodes.map((src) => (
              <g key={`s-${src.id}`}>
                <rect
                  x={src.x - 56}
                  y={src.y - 13}
                  width={112}
                  height={26}
                  rx={6}
                  fill="var(--panel-bg)"
                  stroke="var(--accent-color)"
                  strokeWidth={1.4}
                />
                <text
                  x={src.x}
                  y={src.y + 3.5}
                  textAnchor="middle"
                  fontSize="10"
                  fontWeight="600"
                  fill="var(--text-color)"
                >
                  {src.label}
                </text>
              </g>
            ))}
          </svg>
        </div>
        <div className="small sumsaar-muted mt-2">
          Click any cluster node to inspect it below; hover an entity/keyword pill to highlight shared clusters.
        </div>
      </Card.Body>
    </Card>
  );
}
