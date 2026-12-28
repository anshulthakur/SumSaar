export function formatDuration(ms) {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms)) || Number(ms) <= 0) {
    return '—';
  }
  const num = Number(ms);
  if (num < 1000) return `${Math.round(num)} ms`;
  if (num < 60000) return `${(num / 1000).toFixed(1)} s`;
  const totalSec = Math.round(num / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  if (mins < 60) return secs > 0 ? `${mins}m ${secs}s` : `${mins}m`;
  const hrs = Math.floor(mins / 60);
  const remMins = mins % 60;
  return remMins > 0 ? `${hrs}h ${remMins}m` : `${hrs}h`;
}

export function formatFullTimestamp(dateInput) {
  if (!dateInput) return '';
  const dt = new Date(dateInput);
  if (Number.isNaN(dt.getTime())) return String(dateInput);
  return dt.toLocaleString();
}

export function formatRelativeTime(dateInput, fallback = 'Never') {
  if (!dateInput) return fallback;
  const dt = new Date(dateInput);
  if (Number.isNaN(dt.getTime())) return String(dateInput);
  const diffSec = Math.floor((Date.now() - dt.getTime()) / 1000);
  if (diffSec < 0) return dt.toLocaleDateString();
  if (diffSec < 45) return 'Just now';
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
  if (diffSec < 7 * 86400) return `${Math.floor(diffSec / 86400)}d ago`;
  return dt.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
}
