"""Process-wide LLM rate limiter (free-tier Gemini has low requests/minute)."""
import asyncio
import os
import threading
import time


class RateLimiter:
    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm
        self._next = 0.0
        self._lock = threading.Lock()

    def _reserve(self) -> float:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
            return start - now

    def acquire(self):
        time.sleep(self._reserve())

    async def acquire_async(self):
        await asyncio.sleep(self._reserve())


LLM_LIMITER = RateLimiter(float(os.environ.get("LLM_RPM", "8")))
