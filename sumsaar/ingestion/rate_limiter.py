import logging
import os
import time
from typing import Protocol

import redis

logger = logging.getLogger(__name__)


class RateLimiter(Protocol):
    """Generic, pluggable rate limiter interface across all ingestion engines."""

    def acquire(self, source_key: str, rpm: int, max_wait_seconds: float = 10.0) -> bool:
        ...


class RedisRateLimiter:
    """Atomic fixed-window per-minute Redis rate limiter shared across Celery workers."""

    _LUA_ACQUIRE = """
    local current = tonumber(redis.call('GET', KEYS[1]) or '0')
    local limit = tonumber(ARGV[1])
    if current >= limit then
        return 0
    end
    local updated = redis.call('INCR', KEYS[1])
    if updated == 1 then
        redis.call('EXPIRE', KEYS[1], tonumber(ARGV[2]))
    end
    return 1
    """

    def __init__(self, redis_url: str | None = None):
        url = redis_url or os.getenv('CELERY_BROKER_URL', 'redis://redis:6379/0')
        self._client = redis.Redis.from_url(url, decode_responses=True)
        self._script = self._client.register_script(self._LUA_ACQUIRE)

    def acquire(self, source_key: str, rpm: int, max_wait_seconds: float = 0.0) -> bool:
        if rpm <= 0:
            return True

        minute_bucket = int(time.time() // 60)
        redis_key = f'sumsaar:rl:{source_key}:{minute_bucket}'
        try:
            allowed = self._script(keys=[redis_key], args=[rpm, 65])
            return bool(int(allowed))
        except redis.RedisError as exc:
            logger.warning('RateLimiter Redis error (%s); allowing request.', exc)
            return True


_RATE_LIMITER = None


def get_rate_limiter() -> RateLimiter:
    global _RATE_LIMITER
    if _RATE_LIMITER is None:
        _RATE_LIMITER = RedisRateLimiter()
    return _RATE_LIMITER
