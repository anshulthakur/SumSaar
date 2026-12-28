import threading
import time
from typing import Any

_CACHE_TTL_SECONDS = 30.0
_cache_lock = threading.Lock()
_config_cache: dict[str, tuple[float, Any]] = {}


def invalidate_runtime_config_cache(key: str | None = None) -> None:
    """Clear one or all cached RuntimeConfig entries."""
    with _cache_lock:
        if key is None:
            _config_cache.clear()
        else:
            _config_cache.pop(key, None)


def get_runtime_config(key: str, default: Any) -> Any:
    """Read a runtime knob from PostgreSQL RuntimeConfig with short-TTL caching."""
    now = time.monotonic()
    with _cache_lock:
        cached = _config_cache.get(key)
        if cached is not None and (now - cached[0]) < _CACHE_TTL_SECONDS:
            return default if cached[1] is None else cached[1]

    try:
        from chitrapat.models import RuntimeConfig

        row = RuntimeConfig.objects.filter(key=key).first()
        val = row.value if (row is not None and row.value is not None) else None
        with _cache_lock:
            _config_cache[key] = (now, val)
        if val is not None:
            return val
    except Exception:
        pass
    return default
