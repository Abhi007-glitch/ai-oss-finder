import asyncio
import base64
import logging
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import GitHubSettings
from src.exceptions import GitHubAPIException, GitHubNotFoundError, GitHubRateLimitError
from src.schemas.github.repo import GitHubRepoRaw

logger = logging.getLogger(__name__)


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

    async def _get(self, path: str, params: Dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}{path}"
        try:
            resp = await self._client.get(url, params=params)
        except httpx.HTTPError as e:
            raise GitHubAPIException(f"HTTP error: {e}") from e

        if resp.status_code == 429 or (resp.status_code == 403 and "rate limit" in resp.text.lower()):
            reset_at = int(resp.headers.get("x-ratelimit-reset", 0))
            raise GitHubRateLimitError(reset_at=reset_at)
        if resp.status_code == 404:
            raise GitHubNotFoundError(path)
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
        await asyncio.sleep(self.settings.rate_limit_delay)
        resp = await self._get("/search/repositories", params={
            "q": query,
            "sort": sort,
            "order": order,
            "per_page": per_page,
            "page": page,
        })
        return resp.json()

    @retry(
        retry=retry_if_exception_type(GitHubAPIException),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    async def get_repo(self, full_name: str) -> GitHubRepoRaw:
        await asyncio.sleep(self.settings.rate_limit_delay)
        resp = await self._get(f"/repos/{full_name}")
        return GitHubRepoRaw(**resp.json())

    async def get_contributors_count(self, full_name: str) -> int | None:
        """Returns contributor count via X-Total-Count header trick (1 API call)."""
        await asyncio.sleep(self.settings.rate_limit_delay)
        try:
            resp = await self._get(f"/repos/{full_name}/contributors", params={"per_page": 1, "anon": "false"})
            total = resp.headers.get("x-total-count") or resp.headers.get("X-Total-Count")
            return int(total) if total else None
        except (GitHubNotFoundError, GitHubAPIException):
            return None

    async def get_releases(self, full_name: str, per_page: int = 10) -> Dict[str, Any]:
        await asyncio.sleep(self.settings.rate_limit_delay)
        try:
            resp = await self._get(f"/repos/{full_name}/releases", params={"per_page": per_page})
            releases = resp.json()
            return {
                "count": len(releases),
                "latest_tag": releases[0]["tag_name"] if releases else None,
                "latest_date": releases[0]["published_at"] if releases else None,
            }
        except (GitHubNotFoundError, GitHubAPIException):
            return {"count": 0, "latest_tag": None, "latest_date": None}

    async def get_issue_counts(self, full_name: str) -> Dict[str, int]:
        await asyncio.sleep(self.settings.rate_limit_delay)
        try:
            open_resp = await self._get(f"/repos/{full_name}/issues", params={"state": "open", "per_page": 1})
            closed_resp = await self._get(f"/repos/{full_name}/issues", params={"state": "closed", "per_page": 1})
            open_count = int(open_resp.headers.get("x-total-count", 0) or 0)
            closed_count = int(closed_resp.headers.get("x-total-count", 0) or 0)
            return {"open": open_count, "closed": closed_count}
        except (GitHubNotFoundError, GitHubAPIException):
            return {"open": 0, "closed": 0}

    async def check_ci_presence(self, full_name: str) -> bool:
        await asyncio.sleep(self.settings.rate_limit_delay)
        try:
            await self._get(f"/repos/{full_name}/contents/.github/workflows")
            return True
        except GitHubNotFoundError:
            return False
        except GitHubAPIException:
            return False

    async def get_languages(self, full_name: str) -> Dict[str, int]:
        await asyncio.sleep(self.settings.rate_limit_delay)
        try:
            resp = await self._get(f"/repos/{full_name}/languages")
            return resp.json()
        except (GitHubNotFoundError, GitHubAPIException):
            return {}

    async def get_org_data(self, org: str) -> Dict[str, Any]:
        await asyncio.sleep(self.settings.rate_limit_delay)
        try:
            resp = await self._get(f"/orgs/{org}")
            data = resp.json()
            return {"is_verified": data.get("is_verified", False)}
        except (GitHubNotFoundError, GitHubAPIException):
            return {"is_verified": False}

    async def get_readme(self, full_name: str) -> Dict[str, Any] | None:
        """Fetch the repo's canonical README via the dedicated /readme endpoint.

        Resolves any README filename/case/location (README.md, readme.md,
        README.rst, docs/README.md, ...) — unlike an exact `HEAD:README.md`
        path lookup. Returns {"sha", "size", "text"} or None if absent.
        """
        await asyncio.sleep(self.settings.rate_limit_delay)
        try:
            resp = await self._get(f"/repos/{full_name}/readme")
        except (GitHubNotFoundError, GitHubAPIException):
            return None
        data = resp.json()
        text: str | None = None
        if data.get("encoding") == "base64" and data.get("content"):
            text = base64.b64decode(data["content"]).decode("utf-8", errors="replace")
        return {"sha": data.get("sha"), "size": data.get("size", 0), "text": text}

    async def get_readme_content(self, full_name: str) -> str | None:
        """Download raw README content."""
        await asyncio.sleep(self.settings.rate_limit_delay)
        try:
            resp = await self._client.get(
                f"{self.base_url}/repos/{full_name}/readme",
                headers={**self._client.headers, "Accept": "application/vnd.github.raw+json"},
            )
            if resp.is_success:
                return resp.text
        except httpx.HTTPError:
            pass
        return None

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
        await asyncio.sleep(self.settings.rate_limit_delay)
        url = f"{self.base_url}/graphql"
        try:
            resp = await self._client.post(url, json={"query": query, "variables": variables or {}})
        except httpx.HTTPError as e:
            raise GitHubAPIException(f"HTTP error: {e}") from e

        if resp.status_code == 429 or (resp.status_code == 403 and "rate limit" in resp.text.lower()):
            raise GitHubRateLimitError(reset_at=int(resp.headers.get("x-ratelimit-reset", 0)))
        if not resp.is_success:
            raise GitHubAPIException(f"GitHub GraphQL error {resp.status_code}: {resp.text}", status_code=resp.status_code)

        payload = resp.json()
        # GitHub signals quota exhaustion inside a 200 body as a RATE_LIMITED error.
        if any(err.get("type") == "RATE_LIMITED" for err in payload.get("errors", [])):
            raise GitHubRateLimitError(reset_at=int(resp.headers.get("x-ratelimit-reset", 0)))
        return payload

    async def get_rate_limit(self) -> Dict[str, Any]:
        resp = await self._get("/rate_limit")
        return resp.json()

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "GitHubAPIClient":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()
