"""Tests for canonical README resolution via the /readme endpoint."""

import asyncio
import base64
from unittest.mock import AsyncMock

from src.config import GitHubSettings
from src.services.github.client import GitHubAPIClient


def _client() -> GitHubAPIClient:
    return GitHubAPIClient(GitHubSettings(token="x"))


def test_get_readme_decodes_lowercase_filename():
    client = _client()
    resp = AsyncMock()
    # /readme resolves any filename — here a lowercase readme.md (the audio-webui case).
    resp.json = lambda: {
        "name": "readme.md",
        "sha": "abc123",
        "size": 5,
        "encoding": "base64",
        "content": base64.b64encode(b"hello").decode(),
    }
    client._get = AsyncMock(return_value=resp)

    result = asyncio.run(client.get_readme("gitmylo/audio-webui"))
    assert result == {"sha": "abc123", "size": 5, "text": "hello"}


def test_get_readme_missing_returns_none():
    from src.exceptions import GitHubNotFoundError

    client = _client()
    client._get = AsyncMock(side_effect=GitHubNotFoundError("/repos/o/r/readme"))
    assert asyncio.run(client.get_readme("o/r")) is None
