import asyncio
import base64
import logging
import time
from typing import Any, Dict

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import GitHubSettings
from src.exceptions import GitHubAPIException, GitHubNotFoundError, GitHubRateLimitError

logger = logging.getLogger(__name__)


class _RateLimitGuard:
    """Tracks one GitHub rate-limit pool from response headers.

    Static per-call delays pace the steady state, but under concurrency they
    can't enforce an hourly quota (5 workers x 0.75s ≈ 24k req/hr vs a 5k cap).
    This guard reads `x-ratelimit-remaining`/`-reset` off every response and
    parks callers until the window resets once the pool is nearly spent.
    """

    def __init__(self, name: str, floor: int = 50):
        self.name = name
        self.floor = floor
        self.remaining: int | None = None
        self.reset_at: float = 0.0
        self._lock = asyncio.Lock()

    def observe(self, headers: Any) -> None:
        try:
            self.remaining = int(headers["x-ratelimit-remaining"])
            self.reset_at = float(headers["x-ratelimit-reset"])
        except (KeyError, TypeError, ValueError):
            pass  # endpoint didn't report limits — keep the previous view

    async def wait_if_exhausted(self) -> None:
        if self.remaining is None or self.remaining > self.floor:
            return
        async with self._lock:
            # Re-check: a concurrent waiter may have already slept through the reset.
            if self.remaining is None or self.remaining > self.floor:
                return
            sleep_for = max(0.0, self.reset_at - time.time()) + 1.0
            logger.warning(
                "%s pool nearly exhausted (%s left) — pausing %.0fs until reset",
                self.name, self.remaining, sleep_for,
            )
            await asyncio.sleep(sleep_for)
            self.remaining = None  # force a fresh observation after the reset


class GitHubAPIClient:
    def __init__(self, settings: GitHubSettings):
        self.settings = settings
        self.base_url = settings.base_url
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if settings.token:
            headers["Authorization"] = f"Bearer {settings.token}"
        self._client = httpx.AsyncClient(
            headers=headers,
            timeout=settings.timeout_seconds,
            follow_redirects=True,
        )
        # One guard per independent GitHub quota pool.
        self._search_guard = _RateLimitGuard("search", floor=5)
        self._core_guard = _RateLimitGuard("core-rest")
        self._graphql_guard = _RateLimitGuard("graphql")

    async def _pace(self, guard: _RateLimitGuard, delay: float) -> None:
        await guard.wait_if_exhausted()
        await asyncio.sleep(delay)

    async def _get(self, path: str, params: Dict[str, Any] | None = None,
                   headers: Dict[str, str] | None = None) -> httpx.Response:
        url = f"{self.base_url}{path}"
        try:
            resp = await self._client.get(url, params=params, headers=headers)
        except httpx.HTTPError as e:
            raise GitHubAPIException(f"HTTP error: {e}") from e

        # Search responses report the search pool; everything else the core pool.
        guard = self._search_guard if path.startswith("/search/") else self._core_guard
        guard.observe(resp.headers)

        if resp.status_code == 429 or (resp.status_code == 403 and "rate limit" in resp.text.lower()):
            raise GitHubRateLimitError(reset_at=int(resp.headers.get("x-ratelimit-reset", 0)))
        if resp.status_code == 404:
            raise GitHubNotFoundError(path)
        # 304 is a successful conditional request — the caller decides what it means.
        if resp.status_code == 304:
            return resp
        if not resp.is_success:
            raise GitHubAPIException(f"GitHub API error {resp.status_code}: {resp.text}", status_code=resp.status_code)

        return resp

    @retry(
        retry=retry_if_exception_type(GitHubAPIException),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    async def search_repos(
        self,
        query: str,
        sort: str = "stars",
        order: str = "desc",
        per_page: int = 100,
        page: int = 1,
    ) -> Dict[str, Any]:
        await self._pace(self._search_guard, self.settings.search_delay)
        resp = await self._get("/search/repositories", params={
            "q": query,
            "sort": sort,
            "order": order,
            "per_page": per_page,
            "page": page,
        })
        return resp.json()

    async def get_readme(self, full_name: str, etag: str | None = None) -> Dict[str, Any] | None:
        """Fetch the repo's canonical README via the dedicated /readme endpoint.

        Resolves any README filename/case/location (README.md, readme.md,
        README.rst, docs/README.md, ...) — unlike an exact `HEAD:README.md`
        path lookup.

        When `etag` is supplied it's sent as `If-None-Match`. GitHub answers an
        unchanged README with `304 Not Modified`, which **does not count against
        the rate limit** — the single biggest lever on enrichment throughput.

        :returns: ``{"not_modified": True}`` if unchanged, ``None`` if absent,
            else ``{"sha", "size", "text", "etag"}``.
        """
        await self._pace(self._core_guard, self.settings.rest_delay)
        req_headers = {"If-None-Match": etag} if etag else None
        try:
            resp = await self._get(f"/repos/{full_name}/readme", headers=req_headers)
        except (GitHubNotFoundError, GitHubAPIException):
            return None

        if resp.status_code == 304:
            return {"not_modified": True}

        data = resp.json()
        text: str | None = None
        if data.get("encoding") == "base64" and data.get("content"):
            text = base64.b64decode(data["content"]).decode("utf-8", errors="replace")
        return {
            "sha": data.get("sha"),
            "size": data.get("size", 0),
            "text": text,
            "etag": resp.headers.get("etag"),
        }

    @retry(
        retry=retry_if_exception_type(GitHubAPIException),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    async def graphql(self, query: str, variables: Dict[str, Any] | None = None) -> Dict[str, Any]:
        """POST a GraphQL query. Requires an auth token (anonymous GraphQL is rejected).

        Returns the raw payload ({"data": ..., "errors": [...]}). GraphQL returns
        HTTP 200 even for partial failures, so callers must inspect "errors".
        """
        await self._pace(self._graphql_guard, self.settings.graphql_delay)
        url = f"{self.base_url}/graphql"
        try:
            resp = await self._client.post(url, json={"query": query, "variables": variables or {}})
        except httpx.HTTPError as e:
            raise GitHubAPIException(f"HTTP error: {e}") from e

        self._graphql_guard.observe(resp.headers)

        if resp.status_code == 429 or (resp.status_code == 403 and "rate limit" in resp.text.lower()):
            raise GitHubRateLimitError(reset_at=int(resp.headers.get("x-ratelimit-reset", 0)))
        if not resp.is_success:
            raise GitHubAPIException(f"GitHub GraphQL error {resp.status_code}: {resp.text}", status_code=resp.status_code)

        payload = resp.json()
        # GitHub signals quota exhaustion inside a 200 body as a RATE_LIMITED error.
        if any(err.get("type") == "RATE_LIMITED" for err in payload.get("errors", [])):
            raise GitHubRateLimitError(reset_at=int(resp.headers.get("x-ratelimit-reset", 0)))
        return payload

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "GitHubAPIClient":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()
