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
    """Fixed-window per-minute Redis rate limiter shared across Celery workers."""

    def __init__(self, redis_url: str | None = None):
        url = redis_url or os.getenv('CELERY_BROKER_URL', 'redis://redis:6379/0')
        self._client = redis.Redis.from_url(url, decode_responses=True)

    def acquire(self, source_key: str, rpm: int, max_wait_seconds: float = 10.0) -> bool:
        if rpm <= 0:
            return True

        deadline = time.monotonic() + max_wait_seconds
        while True:
            minute_bucket = int(time.time() // 60)
            redis_key = f'sumsaar:rl:{source_key}:{minute_bucket}'
            try:
                count = self._client.incr(redis_key)
                if count == 1:
                    self._client.expire(redis_key, 65)
                if count <= rpm:
                    return True
            except redis.RedisError as exc:
                logger.warning('RateLimiter Redis error (%s); allowing request.', exc)
                return True

            if time.monotonic() >= deadline:
                return False
            time.sleep(1.0)


_RATE_LIMITER = None


def get_rate_limiter() -> RateLimiter:
    global _RATE_LIMITER
    if _RATE_LIMITER is None:
        _RATE_LIMITER = RedisRateLimiter()
    return _RATE_LIMITER
