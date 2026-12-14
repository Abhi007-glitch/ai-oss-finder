"""Jina free-key limits (100 RPM / 100K TPM) must be respected client-side.

The limiter is driven by a fake clock, and the client by httpx.MockTransport,
so these tests never sleep for real or touch the network.
"""

import asyncio

import httpx
import pytest
from src.services.embeddings import jina_client as jc
from src.services.embeddings.jina_client import JinaEmbeddingsClient, estimate_tokens
from src.services.embeddings.rate_limiter import SlidingWindowRateLimiter


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _limiter(rpm, tpm):
    clock = FakeClock()
    return SlidingWindowRateLimiter(rpm=rpm, tpm=tpm, clock=clock, sleep=clock.sleep), clock


# ── limiter ─────────────────────────────────────────────────────────────────


def test_rpm_limit_waits_for_oldest_request_to_expire():
    limiter, clock = _limiter(rpm=2, tpm=1_000_000)

    async def run():
        await limiter.acquire(1)
        clock.now = 10
        await limiter.acquire(1)
        await limiter.acquire(1)  # 3rd in window -> waits until t=60

    asyncio.run(run())
    assert clock.sleeps == [50]
    assert clock.now == 60


def test_tpm_limit_waits_until_enough_tokens_expire():
    limiter, clock = _limiter(rpm=100, tpm=1_000)

    async def run():
        await limiter.acquire(600)
        clock.now = 20
        await limiter.acquire(300)
        await limiter.acquire(500)  # 900 + 500 > 1000: first slot (600) must expire

    asyncio.run(run())
    assert clock.sleeps == [40]


def test_settle_replaces_estimate_with_actual_usage():
    limiter, clock = _limiter(rpm=100, tpm=1_000)

    async def run():
        slot = await limiter.acquire(900)
        limiter.settle(slot, 200)  # Jina counted far fewer tokens
        await limiter.acquire(700)  # fits now: 200 + 700 <= 1000

    asyncio.run(run())
    assert clock.sleeps == []


def test_request_larger_than_tpm_runs_in_empty_window_instead_of_deadlocking():
    limiter, clock = _limiter(rpm=100, tpm=1_000)
    asyncio.run(limiter.acquire(5_000))
    assert clock.sleeps == []


def test_invalid_limits_rejected():
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(rpm=0, tpm=100)


# ── client ──────────────────────────────────────────────────────────────────


def _ok(n, total_tokens=10):
    return httpx.Response(
        200,
        json={
            "model": "jina-embeddings-v3",
            "usage": {"total_tokens": total_tokens},
            "data": [{"embedding": [0.1, 0.2]} for _ in range(n)],
        },
    )


def _client(handler, **kwargs):
    limiter, _ = _limiter(rpm=1_000, tpm=10_000_000)
    client = JinaEmbeddingsClient(api_key="k", rate_limiter=limiter, **kwargs)
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


@pytest.fixture(autouse=True)
def no_real_backoff(monkeypatch):
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(jc.asyncio, "sleep", fake_sleep)
    return sleeps


def test_retries_429_then_succeeds(no_real_backoff):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(429, json={"detail": "rate limited"})
        return _ok(2, total_tokens=42)

    client = _client(handler)
    out = asyncio.run(client.embed_passages(["a", "b"]))

    assert len(out) == 2
    assert len(calls) == 3
    assert len(no_real_backoff) == 2
    assert no_real_backoff[1] > no_real_backoff[0]  # exponential backoff
    assert client.tokens_used == 42  # real usage, failed attempts cost nothing


def test_gives_up_after_max_retries():
    client = _client(lambda r: httpx.Response(429), max_retries=2)
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(client.embed_passages(["a"]))


def test_does_not_retry_auth_errors():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(401)

    client = _client(handler)
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(client.embed_query("q"))
    assert len(calls) == 1


def test_retry_after_header_is_honoured(no_real_backoff):
    responses = [httpx.Response(429, headers={"Retry-After": "7"}), _ok(1)]
    client = _client(lambda r: responses.pop(0))
    asyncio.run(client.embed_query("q"))
    assert no_real_backoff == [7.0]


def test_batches_split_by_token_budget():
    sizes = []

    def handler(request):
        n = len(__import__("json").loads(request.content)["input"])
        sizes.append(n)
        return _ok(n)

    text = "x" * 300  # ~101 estimated tokens each
    client = _client(handler, max_tokens_per_request=250)
    out = asyncio.run(client.embed_passages([text] * 5, batch_size=100))

    assert len(out) == 5
    assert sizes == [2, 2, 1]


def test_token_estimate_counts_non_ascii_as_one_token_per_char():
    assert estimate_tokens("中文说明") > estimate_tokens("abcd")
    assert estimate_tokens("a" * 300) == 101
