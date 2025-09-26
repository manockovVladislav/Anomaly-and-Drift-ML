from __future__ import annotations
import time
from typing import Dict, Tuple

from fastapi import Header, HTTPException, status
from app.core.config import settings

# In-memory счётчики: {(key, bucket_name): (window_start, count)}
_counters: Dict[Tuple[str, str], Tuple[int, int]] = {}

async def api_key_auth(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
    """Простой API-ключ. Если settings.api_key не задан — проверка отключена."""
    if settings.api_key is None:
        return
    if not x_api_key or x_api_key != settings.api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key")

def rate_limiter(bucket: str, window_sec: int, max_requests: int):
    """Ограничение числа запросов на API"""
    async def _limiter(x_api_key: str | None = Header(default="anon", alias="X-API-Key")):
        key = x_api_key or "anon"
        now = int(time.time())
        window = now - (now % window_sec)
        k = (key, bucket)
        start, cnt = _counters.get(k, (window, 0))
        if start != window:
            start, cnt = window, 0
        cnt += 1
        _counters[k] = (start, cnt)
        if cnt > max_requests:
            raise HTTPException(status_code=429, detail=f"Rate limit exceeded: {max_requests}/{window_sec}s for {bucket}")
    return _limiter
