"""Tests for canonical README resolution and conditional (ETag) fetching."""

import asyncio
import base64
from unittest.mock import AsyncMock, MagicMock

from src.config import GitHubSettings
from src.services.github.client import GitHubAPIClient


def _client() -> GitHubAPIClient:
    # Zero delays keep the tests fast; pacing is exercised elsewhere.
    return GitHubAPIClient(GitHubSettings(token="x", rest_delay=0.0))


def _resp(status_code=200, json_body=None, headers=None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.json = lambda: json_body or {}
    return resp


def test_get_readme_decodes_lowercase_filename():
    client = _client()
    # /readme resolves any filename — here a lowercase readme.md (audio-webui case).
    client._get = AsyncMock(return_value=_resp(
        json_body={
            "name": "readme.md",
            "sha": "abc123",
            "size": 5,
            "encoding": "base64",
            "content": base64.b64encode(b"hello").decode(),
        },
        headers={"etag": 'W/"tag-1"'},
    ))

    result = asyncio.run(client.get_readme("gitmylo/audio-webui"))
    assert result == {"sha": "abc123", "size": 5, "text": "hello", "etag": 'W/"tag-1"'}


def test_get_readme_missing_returns_none():
    from src.exceptions import GitHubNotFoundError

    client = _client()
    client._get = AsyncMock(side_effect=GitHubNotFoundError("/repos/o/r/readme"))
    assert asyncio.run(client.get_readme("o/r")) is None


# ── Conditional requests (HLD C2) ────────────────────────────────────────────

def test_etag_is_sent_as_if_none_match():
    client = _client()
    client._get = AsyncMock(return_value=_resp(json_body={"sha": "s"}, headers={}))

    asyncio.run(client.get_readme("o/r", etag='W/"tag-1"'))

    _, kwargs = client._get.call_args
    assert kwargs["headers"] == {"If-None-Match": 'W/"tag-1"'}


def test_no_etag_sends_no_conditional_header():
    client = _client()
    client._get = AsyncMock(return_value=_resp(json_body={"sha": "s"}))

    asyncio.run(client.get_readme("o/r"))

    _, kwargs = client._get.call_args
    assert kwargs["headers"] is None


def test_304_returns_not_modified_without_parsing_body():
    """An unchanged README costs no rate-limit quota — that's the whole point."""
    client = _client()
    client._get = AsyncMock(return_value=_resp(status_code=304))

    result = asyncio.run(client.get_readme("o/r", etag='W/"tag-1"'))
    assert result == {"not_modified": True}
