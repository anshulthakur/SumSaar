import { useEffect, useMemo, useState } from 'react';
import {
  Badge,
  Button,
  ButtonGroup,
  Card,
  Col,
  Form,
  Row,
  Spinner,
} from 'react-bootstrap';
import { geoNaturalEarth1, geoPath } from 'd3-geo';
import { feature } from 'topojson-client';
import worldAtlas from 'world-atlas/countries-110m.json';
import { trackEvent } from '../utils/analytics';
import { mapArticle } from '../utils/mappers';
import { ListFilterBar, ListPaginationBar } from './ListToolbar';

const SVG_WIDTH = 900;
const SVG_HEIGHT = 440;
const MAP_PAGE_SIZE = 20;

export default function WorldMapExplorer({ api, apiConnected, onSelectStory, onBack }) {
  const [countryStats, setCountryStats] = useState([]);
  const [selectedCountries, setSelectedCountries] = useState([]);
  const [countriesMode, setCountriesMode] = useState('any');
  const [multiSelectMode, setMultiSelectMode] = useState(
    () =>
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(pointer: coarse)').matches
  );
  const [hoveredCountry, setHoveredCountry] = useState(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragOrigin, setDragOrigin] = useState(null);
  const [stories, setStories] = useState([]);
  const [totalCount, setTotalCount] = useState(0);
  const [page, setPage] = useState(1);
  const [sortOrder, setSortOrder] = useState('last_modified');
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');
  const [loadingStories, setLoadingStories] = useState(false);

  const { features, pathGen } = useMemo(() => {
    const fc = feature(worldAtlas, worldAtlas.objects.countries);
    const projection = geoNaturalEarth1().fitSize([SVG_WIDTH, SVG_HEIGHT], fc);
    return { features: fc.features || [], pathGen: geoPath(projection) };
  }, []);

  useEffect(() => {
    if (!apiConnected) return;
    api
      .getCountryMapStats()
      .then((res) => setCountryStats(res?.results || []))
      .catch(() => {});
  }, [apiConnected, api]);

  const statsByNumericId = useMemo(() => {
    const map = {};
    for (const row of countryStats) {
      map[String(row.numeric_id).padStart(3, '0')] = row;
    }
    return map;
  }, [countryStats]);

  const statsByCode = useMemo(() => {
    const map = {};
    for (const row of countryStats) {
      map[row.code] = row;
    }
    return map;
  }, [countryStats]);

  useEffect(() => {
    if (!apiConnected || selectedCountries.length === 0) {
      setStories([]);
      setTotalCount(0);
      return;
    }
    let active = true;
    setLoadingStories(true);
    api
      .getArticles({
        countries: selectedCountries.join(','),
        countries_mode: countriesMode,
        sort: sortOrder,
        date_from: dateFrom || undefined,
        date_to: dateTo || undefined,
        page,
        page_size: MAP_PAGE_SIZE,
      })
      .then((res) => {
        if (!active) return;
        const list = Array.isArray(res) ? res : res?.results || [];
        setStories(list.map(mapArticle));
        setTotalCount(Array.isArray(res) ? list.length : res?.count ?? list.length);
      })
      .catch(() => {
        if (active) {
          setStories([]);
          setTotalCount(0);
        }
      })
      .finally(() => {
        if (active) setLoadingStories(false);
      });
    return () => {
      active = false;
    };
  }, [apiConnected, api, selectedCountries, countriesMode, sortOrder, dateFrom, dateTo, page]);

  const toggleCountrySelection = (code, isMulti) => {
    if (!code) return;
    trackEvent('map_country_select', { code, multi: Boolean(isMulti) });
    setPage(1);
    setSelectedCountries((prev) => {
      if (isMulti) {
        return prev.includes(code) ? prev.filter((c) => c !== code) : [...prev, code];
      }
      if (prev.length === 1 && prev[0] === code) return [];
      return [code];
    });
  };

  const handleCountryClick = (e, geo) => {
    const numId = String(geo.id || '').padStart(3, '0');
    const stat = statsByNumericId[numId];
    if (!stat) return;
    const isMulti = Boolean(e.ctrlKey || e.metaKey || multiSelectMode);
    toggleCountrySelection(stat.code, isMulti);
  };

  const handlePointerDown = (e) => {
    if (zoom <= 1) return;
    setDragOrigin({ x: e.clientX - pan.x, y: e.clientY - pan.y });
  };

  const handlePointerMove = (e) => {
    if (!dragOrigin) return;
    setPan({ x: e.clientX - dragOrigin.x, y: e.clientY - dragOrigin.y });
  };

  const handlePointerUp = () => setDragOrigin(null);

  return (
    <div className="d-flex flex-column gap-3">
      <div className="d-flex flex-wrap justify-content-between align-items-center gap-2">
        <div className="d-flex align-items-center gap-2">
          <Button variant="outline-secondary" size="sm" onClick={onBack}>
            <i className="bi bi-arrow-left me-1" />
            Feed
          </Button>
          <h2 className="h5 fw-bold mb-0">
            <i className="bi bi-globe-americas me-2" />
            Explore News by Country
          </h2>
        </div>

        <div className="d-flex flex-wrap align-items-center gap-2">
          <Button
            size="sm"
            variant={multiSelectMode ? 'primary' : 'outline-secondary'}
            onClick={() => setMultiSelectMode((m) => !m)}
            aria-pressed={multiSelectMode}
            title="Toggle multi-select mode for touch or mouse without Ctrl"
          >
            <i className="bi bi-check2-square me-1" />
            Multi-select: {multiSelectMode ? 'On' : 'Off'}
          </Button>

          {selectedCountries.length >= 2 && (
            <ButtonGroup size="sm" aria-label="Multi-country match mode">
              <Button
                variant={countriesMode === 'any' ? 'primary' : 'outline-secondary'}
                onClick={() => {
                  setCountriesMode('any');
                  setPage(1);
                }}
              >
                Any (OR)
              </Button>
              <Button
                variant={countriesMode === 'all' ? 'primary' : 'outline-secondary'}
                onClick={() => {
                  setCountriesMode('all');
                  setPage(1);
                }}
              >
                All (AND)
              </Button>
            </ButtonGroup>
          )}

          <ButtonGroup size="sm" aria-label="Map zoom controls">
            <Button
              variant="outline-secondary"
              onClick={() => setZoom((z) => Math.min(4, +(z + 0.5).toFixed(1)))}
              aria-label="Zoom in"
            >
              <i className="bi bi-zoom-in" />
            </Button>
            <Button
              variant="outline-secondary"
              onClick={() =>
                setZoom((z) => {
                  const next = Math.max(1, +(z - 0.5).toFixed(1));
                  if (next === 1) setPan({ x: 0, y: 0 });
                  return next;
                })
              }
              aria-label="Zoom out"
            >
              <i className="bi bi-zoom-out" />
            </Button>
            <Button
              variant="outline-secondary"
              onClick={() => {
                setZoom(1);
                setPan({ x: 0, y: 0 });
              }}
              aria-label="Reset zoom"
            >
              Reset
            </Button>
          </ButtonGroup>
        </div>
      </div>

      <Card className="sumsaar-surface rounded-3">
        <Card.Body className="p-3">
          <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-2">
            <span className="small sumsaar-muted">
              Desktop: click a country or <strong>Ctrl/Cmd + Click</strong> for multiple. Mobile/Touch:
              enable <strong>Multi-select</strong> or use the quick picker.
            </span>
            <Form.Select
              size="sm"
              aria-label="Quick country picker"
              className="sumsaar-input"
              style={{ width: 'auto', minWidth: '200px' }}
              value=""
              onChange={(e) => {
                if (e.target.value) {
                  toggleCountrySelection(e.target.value, true);
                }
              }}
            >
              <option value="">+ Add country ({countryStats.length} active)</option>
              {countryStats.map((c) => (
                <option key={c.code} value={c.code}>
                  {c.name} ({c.count})
                </option>
              ))}
            </Form.Select>
          </div>

          <div
            className="position-relative rounded-3 overflow-hidden border"
            style={{
              backgroundColor: 'var(--bg-color)',
              borderColor: 'var(--panel-border)',
              touchAction: zoom > 1 ? 'none' : 'pan-y',
            }}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerLeave={handlePointerUp}
          >
            {hoveredCountry && (
              <div
                className="position-absolute top-0 start-0 m-2 px-2 py-1 rounded small fw-semibold"
                style={{
                  backgroundColor: 'var(--panel-bg)',
                  color: 'var(--text-color)',
                  border: '1px solid var(--panel-border)',
                  pointerEvents: 'none',
                  zIndex: 2,
                }}
              >
                {hoveredCountry.name}: {hoveredCountry.count} stor{hoveredCountry.count === 1 ? 'y' : 'ies'}
              </div>
            )}

            <svg
              viewBox={`0 0 ${SVG_WIDTH} ${SVG_HEIGHT}`}
              className="w-100 d-block"
              style={{ maxHeight: '460px' }}
              role="img"
              aria-label="Interactive world news map"
            >
              <g
                transform={`translate(${pan.x + (SVG_WIDTH * (1 - zoom)) / 2}, ${
                  pan.y + (SVG_HEIGHT * (1 - zoom)) / 2
                }) scale(${zoom})`}
              >
                {features.map((geo) => {
                  const numId = String(geo.id || '').padStart(3, '0');
                  const stat = statsByNumericId[numId];
                  const isSelected = Boolean(stat && selectedCountries.includes(stat.code));
                  const hasStories = Boolean(stat && stat.count > 0);
                  const d = pathGen(geo) || '';
                  return (
                    <path
                      key={geo.id || geo.properties?.name || d.slice(0, 24)}
                      d={d}
                      data-country-code={stat?.code || ''}
                      aria-label={stat ? `${stat.name} (${stat.count})` : geo.properties?.name || 'Region'}
                      onClick={(e) => handleCountryClick(e, geo)}
                      onMouseEnter={() => {
                        if (stat) setHoveredCountry(stat);
                      }}
                      onMouseLeave={() => setHoveredCountry(null)}
                      style={{
                        cursor: hasStories ? 'pointer' : 'default',
                        fill: isSelected
                          ? 'var(--accent-color)'
                          : hasStories
                          ? 'rgba(13, 110, 253, 0.38)'
                          : 'var(--panel-bg)',
                        stroke: 'var(--panel-border)',
                        strokeWidth: isSelected ? 1.2 / zoom : 0.6 / zoom,
                        transition: 'fill 0.15s ease',
                      }}
                    />
                  );
                })}
              </g>
            </svg>
          </div>

          {selectedCountries.length > 0 && (
            <div className="d-flex flex-wrap align-items-center gap-2 mt-3">
              <span className="small fw-semibold">Selected:</span>
              {selectedCountries.map((code) => {
                const info = statsByCode[code];
                return (
                  <Button
                    key={code}
                    size="sm"
                    variant="primary"
                    onClick={() => toggleCountrySelection(code, true)}
                  >
                    {info ? `${info.name} (${info.count})` : code} ×
                  </Button>
                );
              })}
              <Button
                size="sm"
                variant="outline-secondary"
                onClick={() => setSelectedCountries([])}
              >
                Clear all
              </Button>
            </div>
          )}
        </Card.Body>
      </Card>

      <div>
        <h3 className="h6 fw-bold mb-2">
          {selectedCountries.length === 0
            ? 'Select one or more countries on the map to view stories'
            : `Stories for ${selectedCountries.map((c) => statsByCode[c]?.name || c).join(countriesMode === 'all' ? ' + ' : ' / ')} (${totalCount})`}
        </h3>

        {selectedCountries.length > 0 && (
          <ListFilterBar
            sort={sortOrder}
            onSortChange={(val) => {
              setSortOrder(val);
              setPage(1);
            }}
            sortOptions={[
              { value: 'last_modified', label: 'Last Modified' },
              { value: 'newest', label: 'Newest Added' },
              { value: 'oldest', label: 'Oldest First' },
              { value: 'sources', label: 'Most Sources' },
            ]}
            dateFrom={dateFrom}
            onDateFromChange={(val) => {
              setDateFrom(val);
              setPage(1);
            }}
            dateTo={dateTo}
            onDateToChange={(val) => {
              setDateTo(val);
              setPage(1);
            }}
          />
        )}

        {loadingStories ? (
          <div className="py-4 text-center">
            <Spinner animation="border" size="sm" />
          </div>
        ) : (
          <>
            <Row className="g-3">
              {stories.map((story) => (
                <Col key={story.id} xs={12} md={6}>
                  <Card className="sumsaar-surface rounded-3 h-100">
                    <Card.Body className="d-flex flex-column justify-content-between gap-2">
                      <div>
                        <div className="d-flex flex-wrap align-items-center gap-1 mb-1">
                          <Badge bg={story.status === 'developing' ? 'warning' : 'secondary'} text={story.status === 'developing' ? 'dark' : undefined}>
                            {story.status}
                          </Badge>
                          {(story.topics || []).slice(0, 3).map((t) => (
                            <Badge key={t} bg="secondary" className="fw-normal">
                              {t}
                            </Badge>
                          ))}
                        </div>
                        <h4 className="h6 fw-bold mb-1">{story.headline}</h4>
                        <p className="small sumsaar-muted mb-0">
                          {(story.summary || '').slice(0, 160)}
                          {(story.summary || '').length > 160 ? '...' : ''}
                        </p>
                      </div>
                      <div className="d-flex justify-content-between align-items-center pt-2 border-top" style={{ borderColor: 'var(--panel-border)' }}>
                        <span className="small sumsaar-muted">
                          {story.sourceCount || (story.sources || []).length} source(s)
                          {story.updated_at ? ` · ${story.updated_at}` : ''}
                        </span>
                        <Button size="sm" variant="primary" onClick={() => onSelectStory?.(story)}>
                          Read
                        </Button>
                      </div>
                    </Card.Body>
                  </Card>
                </Col>
              ))}
            </Row>
            <ListPaginationBar
              page={page}
              totalCount={totalCount}
              pageSize={MAP_PAGE_SIZE}
              onPageChange={setPage}
            />
          </>
        )}
      </div>
    </div>
  );
}
