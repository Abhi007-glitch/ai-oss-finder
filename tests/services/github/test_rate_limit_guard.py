"""Tests for _RateLimitGuard — the hard stop behind per-pool pacing (HLD C4).

Static delays pace the steady state, but under concurrency they can't enforce an
hourly quota. This guard reads the rate-limit headers off every response and
parks callers until the window resets once a pool is nearly spent.
"""

import asyncio
import time
from unittest.mock import AsyncMock, patch

from src.services.github.client import _RateLimitGuard


def test_observe_parses_headers():
    guard = _RateLimitGuard("core")
    guard.observe({"x-ratelimit-remaining": "4321", "x-ratelimit-reset": "1700000000"})
    assert guard.remaining == 4321
    assert guard.reset_at == 1700000000.0


def test_observe_ignores_missing_or_malformed_headers():
    guard = _RateLimitGuard("core")
    guard.observe({})                                     # endpoint reported nothing
    assert guard.remaining is None
    guard.observe({"x-ratelimit-remaining": "not-a-number"})
    assert guard.remaining is None                        # keeps the previous view


def test_no_wait_when_pool_is_healthy():
    guard = _RateLimitGuard("core", floor=50)
    guard.observe({"x-ratelimit-remaining": "500", "x-ratelimit-reset": "0"})

    with patch("asyncio.sleep", new=AsyncMock()) as slept:
        asyncio.run(guard.wait_if_exhausted())
    slept.assert_not_awaited()


def test_no_wait_before_any_observation():
    # Nothing observed yet -> don't block the very first call.
    guard = _RateLimitGuard("core")
    with patch("asyncio.sleep", new=AsyncMock()) as slept:
        asyncio.run(guard.wait_if_exhausted())
    slept.assert_not_awaited()


def test_waits_until_reset_when_pool_is_spent():
    guard = _RateLimitGuard("core", floor=50)
    reset_at = time.time() + 30
    guard.observe({"x-ratelimit-remaining": "3", "x-ratelimit-reset": str(reset_at)})

    with patch("asyncio.sleep", new=AsyncMock()) as slept:
        asyncio.run(guard.wait_if_exhausted())

    slept.assert_awaited_once()
    waited = slept.await_args[0][0]
    assert 29 <= waited <= 32          # ~time-to-reset plus a 1s cushion
    assert guard.remaining is None     # forces a fresh observation after reset


def test_search_pool_uses_a_tighter_floor():
    """Search's quota is 30/min, so its guard must trip far earlier than core's."""
    from src.config import GitHubSettings
    from src.services.github.client import GitHubAPIClient

    client = GitHubAPIClient(GitHubSettings(token="x"))
    assert client._search_guard.floor < client._core_guard.floor
