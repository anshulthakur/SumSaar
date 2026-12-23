import { useEffect, useState } from 'react';
import { Badge, Button, Col, Form, Modal, Row, Tab, Tabs } from 'react-bootstrap';

const DAYS_OF_WEEK = [
  { value: '0', label: 'Sunday' },
  { value: '1', label: 'Monday' },
  { value: '2', label: 'Tuesday' },
  { value: '3', label: 'Wednesday' },
  { value: '4', label: 'Thursday' },
  { value: '5', label: 'Friday' },
  { value: '6', label: 'Saturday' },
];

function buildCron({ frequency, everyMinutes, everyHours, hour, minute, dayOfWeek }) {
  if (frequency === 'minutes') return `*/${everyMinutes} * * * *`;
  if (frequency === 'hours') return `${minute} */${everyHours} * * *`;
  if (frequency === 'daily') return `${minute} ${hour} * * *`;
  if (frequency === 'weekly') return `${minute} ${hour} * * ${dayOfWeek}`;
  return '*/15 * * * *';
}

function describeSimple({ frequency, everyMinutes, everyHours, hour, minute, dayOfWeek }) {
  const hh = String(hour).padStart(2, '0');
  const mm = String(minute).padStart(2, '0');
  if (frequency === 'minutes') return `Runs every ${everyMinutes} minutes.`;
  if (frequency === 'hours') return `Runs every ${everyHours} hour(s) at minute :${mm}.`;
  if (frequency === 'daily') return `Runs daily at ${hh}:${mm}.`;
  if (frequency === 'weekly') {
    const day = DAYS_OF_WEEK.find((d) => d.value === dayOfWeek)?.label || 'Sunday';
    return `Runs every ${day} at ${hh}:${mm}.`;
  }
  return '';
}

export default function CronScheduleModal({ schedule, show, onHide, onSave }) {
  const [mode, setMode] = useState('simple');
  const [frequency, setFrequency] = useState('minutes');
  const [everyMinutes, setEveryMinutes] = useState('15');
  const [everyHours, setEveryHours] = useState('6');
  const [hour, setHour] = useState('2');
  const [minute, setMinute] = useState('0');
  const [dayOfWeek, setDayOfWeek] = useState('1');
  const [rawCron, setRawCron] = useState('*/15 * * * *');

  useEffect(() => {
    if (!schedule) return;
    setRawCron(schedule.cron);
    const parts = schedule.cron.trim().split(/\s+/);
    if (parts.length === 5) {
      const [m, h, dom, mon, dow] = parts;
      if (m.startsWith('*/') && h === '*' && dom === '*' && mon === '*' && dow === '*') {
        setFrequency('minutes');
        setEveryMinutes(m.slice(2));
        setMode('simple');
        return;
      }
      if (/^\d+$/.test(m) && h.startsWith('*/') && dom === '*' && mon === '*' && dow === '*') {
        setFrequency('hours');
        setMinute(m);
        setEveryHours(h.slice(2));
        setMode('simple');
        return;
      }
      if (/^\d+$/.test(m) && /^\d+$/.test(h) && dom === '*' && mon === '*' && dow === '*') {
        setFrequency('daily');
        setMinute(m);
        setHour(h);
        setMode('simple');
        return;
      }
      if (/^\d+$/.test(m) && /^\d+$/.test(h) && dom === '*' && mon === '*' && /^\d+$/.test(dow)) {
        setFrequency('weekly');
        setMinute(m);
        setHour(h);
        setDayOfWeek(dow);
        setMode('simple');
        return;
      }
      setMode('expert');
    }
  }, [schedule]);

  if (!schedule) return null;

  const simpleState = { frequency, everyMinutes, everyHours, hour, minute, dayOfWeek };
  const computedCron = mode === 'simple' ? buildCron(simpleState) : rawCron.trim();
  const isValidExpert = rawCron.trim().split(/\s+/).length === 5;
  const canApply = mode === 'simple' || isValidExpert;

  const handleApply = () => {
    if (!canApply) return;
    onSave(schedule.id, computedCron);
    onHide();
  };

  return (
    <Modal show={show} onHide={onHide} centered>
      <Modal.Header closeButton>
        <Modal.Title className="h5 fw-bold">Configure Schedule</Modal.Title>
      </Modal.Header>
      <Modal.Body>
        <div className="mb-3">
          <div className="fw-semibold font-monospace small">{schedule.task}</div>
          <div className="small sumsaar-muted">{schedule.desc}</div>
        </div>

        <Tabs
          activeKey={mode}
          onSelect={(k) => {
            if (k === 'expert' && mode === 'simple') {
              setRawCron(buildCron(simpleState));
            }
            setMode(k || 'simple');
          }}
          className="mb-3"
        >
          <Tab eventKey="simple" title="Simple Builder">
            <Form className="d-flex flex-column gap-3">
              <Form.Group>
                <Form.Label className="small mb-1">Frequency</Form.Label>
                <Form.Select
                  size="sm"
                  className="sumsaar-input"
                  value={frequency}
                  onChange={(e) => setFrequency(e.target.value)}
                >
                  <option value="minutes">Every N Minutes</option>
                  <option value="hours">Every N Hours</option>
                  <option value="daily">Daily</option>
                  <option value="weekly">Weekly</option>
                </Form.Select>
              </Form.Group>

              {frequency === 'minutes' && (
                <Form.Group>
                  <Form.Label className="small mb-1">Interval (Minutes)</Form.Label>
                  <Form.Select
                    size="sm"
                    className="sumsaar-input"
                    value={everyMinutes}
                    onChange={(e) => setEveryMinutes(e.target.value)}
                  >
                    {['5', '10', '15', '20', '30', '45'].map((v) => (
                      <option key={v} value={v}>
                        Every {v} minutes
                      </option>
                    ))}
                  </Form.Select>
                </Form.Group>
              )}

              {frequency === 'hours' && (
                <Row className="g-2">
                  <Col xs={6}>
                    <Form.Group>
                      <Form.Label className="small mb-1">Every N Hours</Form.Label>
                      <Form.Select
                        size="sm"
                        className="sumsaar-input"
                        value={everyHours}
                        onChange={(e) => setEveryHours(e.target.value)}
                      >
                        {['1', '2', '3', '4', '6', '8', '12'].map((v) => (
                          <option key={v} value={v}>
                            Every {v} hr(s)
                          </option>
                        ))}
                      </Form.Select>
                    </Form.Group>
                  </Col>
                  <Col xs={6}>
                    <Form.Group>
                      <Form.Label className="small mb-1">At Minute</Form.Label>
                      <Form.Select
                        size="sm"
                        className="sumsaar-input"
                        value={minute}
                        onChange={(e) => setMinute(e.target.value)}
                      >
                        {['0', '15', '30', '45'].map((v) => (
                          <option key={v} value={v}>
                            :{v.padStart(2, '0')}
                          </option>
                        ))}
                      </Form.Select>
                    </Form.Group>
                  </Col>
                </Row>
              )}

              {(frequency === 'daily' || frequency === 'weekly') && (
                <Row className="g-2">
                  {frequency === 'weekly' && (
                    <Col xs={12}>
                      <Form.Group>
                        <Form.Label className="small mb-1">Day of Week</Form.Label>
                        <Form.Select
                          size="sm"
                          className="sumsaar-input"
                          value={dayOfWeek}
                          onChange={(e) => setDayOfWeek(e.target.value)}
                        >
                          {DAYS_OF_WEEK.map((d) => (
                            <option key={d.value} value={d.value}>
                              {d.label}
                            </option>
                          ))}
                        </Form.Select>
                      </Form.Group>
                    </Col>
                  )}
                  <Col xs={6}>
                    <Form.Group>
                      <Form.Label className="small mb-1">Hour (UTC)</Form.Label>
                      <Form.Select
                        size="sm"
                        className="sumsaar-input"
                        value={hour}
                        onChange={(e) => setHour(e.target.value)}
                      >
                        {Array.from({ length: 24 }, (_, i) => String(i)).map((v) => (
                          <option key={v} value={v}>
                            {v.padStart(2, '0')}:00
                          </option>
                        ))}
                      </Form.Select>
                    </Form.Group>
                  </Col>
                  <Col xs={6}>
                    <Form.Group>
                      <Form.Label className="small mb-1">Minute</Form.Label>
                      <Form.Select
                        size="sm"
                        className="sumsaar-input"
                        value={minute}
                        onChange={(e) => setMinute(e.target.value)}
                      >
                        {['0', '15', '30', '45'].map((v) => (
                          <option key={v} value={v}>
                            :{v.padStart(2, '0')}
                          </option>
                        ))}
                      </Form.Select>
                    </Form.Group>
                  </Col>
                </Row>
              )}

              <div className="sumsaar-subpanel rounded-3 p-2 px-3 small">
                <div>{describeSimple(simpleState)}</div>
                <div className="mt-1">
                  Cron preview: <Badge bg="secondary" className="font-monospace">{computedCron}</Badge>
                </div>
              </div>
            </Form>
          </Tab>

          <Tab eventKey="expert" title="Expert (Cron)">
            <Form.Group className="mb-2">
              <Form.Label className="small mb-1">
                5-Field Cron Expression (min hour day month weekday)
              </Form.Label>
              <Form.Control
                size="sm"
                className="sumsaar-input font-monospace"
                value={rawCron}
                onChange={(e) => setRawCron(e.target.value)}
                placeholder="*/15 * * * *"
                isInvalid={!isValidExpert}
              />
              <Form.Control.Feedback type="invalid">
                Enter exactly 5 space-separated cron fields.
              </Form.Control.Feedback>
            </Form.Group>
            <div className="d-flex flex-wrap gap-1 mt-2">
              {['*/15 * * * *', '0 */6 * * *', '0 2 * * *', '0 0 * * 0'].map((preset) => (
                <Button
                  key={preset}
                  size="sm"
                  variant="outline-secondary"
                  className="font-monospace"
                  onClick={() => setRawCron(preset)}
                >
                  {preset}
                </Button>
              ))}
            </div>
          </Tab>
        </Tabs>
      </Modal.Body>
      <Modal.Footer>
        <Button variant="outline-secondary" size="sm" onClick={onHide}>
          Cancel
        </Button>
        <Button variant="primary" size="sm" disabled={!canApply} onClick={handleApply}>
          Apply Schedule
        </Button>
      </Modal.Footer>
    </Modal>
  );
}
