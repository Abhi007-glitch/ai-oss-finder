"""Client-side rate limiting for the Jina embeddings API.

Jina meters every key over a rolling 60-second window, by requests per minute
(RPM) *and* tokens per minute (TPM); a request is rejected with 429 as soon as
either is exceeded (https://jina.ai/embeddings/ — free key: 100 RPM / 100K TPM).
This limiter keeps us under both, so a long indexing run waits instead of
burning through the window and failing repos with 429s.
"""

import asyncio
import logging
import time
from collections import deque
from typing import Awaitable, Callable, Deque, List

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 60.0


class SlidingWindowRateLimiter:
    """Async RPM + TPM limiter over a rolling window.

    Call ``acquire(estimated_tokens)`` before each request; it sleeps until the
    request fits in both budgets and returns a slot. After the response, call
    ``settle(slot, actual_tokens)`` to replace the estimate with the real usage
    Jina reports, so the window tracks what Jina actually counts.
    """

    def __init__(
        self,
        rpm: int,
        tpm: int,
        window: float = WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        if rpm <= 0 or tpm <= 0:
            raise ValueError("rpm and tpm must be positive")
        self.rpm = rpm
        self.tpm = tpm
        self.window = window
        self._clock = clock
        self._sleep = sleep
        # Each slot is [timestamp, tokens]; a list so settle() can correct tokens.
        self._slots: Deque[List[float]] = deque()
        self._lock = asyncio.Lock()

    def _prune(self, now: float) -> None:
        while self._slots and now - self._slots[0][0] >= self.window:
            self._slots.popleft()

    def _tokens_in_window(self) -> float:
        return sum(tokens for _, tokens in self._slots)

    def _wait_time(self, now: float, tokens: int) -> float:
        """Seconds until a request of `tokens` fits; 0 if it fits now."""
        if len(self._slots) < self.rpm and self._tokens_in_window() + tokens <= self.tpm:
            return 0.0
        if not self._slots:
            # A single request larger than the whole TPM budget can only ever run
            # into an empty window; let it through rather than deadlock.
            return 0.0
        # Walk the oldest slots forward until enough requests/tokens expire.
        need_requests = len(self._slots) - self.rpm + 1
        need_tokens = self._tokens_in_window() + tokens - self.tpm
        freed_tokens = 0.0
        for i, (ts, slot_tokens) in enumerate(self._slots):
            freed_tokens += slot_tokens
            if i + 1 >= need_requests and freed_tokens >= need_tokens:
                return max(0.0, ts + self.window - now)
        return max(0.0, self._slots[-1][0] + self.window - now)

    async def acquire(self, tokens: int) -> List[float]:
        if tokens > self.tpm:
            logger.warning("Request of ~%d tokens exceeds the %d TPM budget; it will wait for an empty window", tokens, self.tpm)
        async with self._lock:
            while True:
                now = self._clock()
                self._prune(now)
                wait = self._wait_time(now, tokens)
                if wait <= 0:
                    slot = [now, float(tokens)]
                    self._slots.append(slot)
                    return slot
                logger.info(
                    "Jina rate limit: waiting %.1fs (%d requests, ~%d tokens in the last %ds)",
                    wait, len(self._slots), self._tokens_in_window(), int(self.window),
                )
                await self._sleep(wait)

    def settle(self, slot: List[float], actual_tokens: int) -> None:
        """Record the real token count for a request that already went out."""
        slot[1] = float(actual_tokens)
