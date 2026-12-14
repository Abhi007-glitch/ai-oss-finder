"""Tests for GitHub search truncation detection in _run_topic_sweep.

A search result is "truncated" when GitHub reports more matches than we
actually fetched — either because of our own max_results_per_search budget or
GitHub's hard 1000-result cap. The caller uses this flag to avoid advancing a
date cursor past a window it never fully saw (see discover_and_store_repos).
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from github_ingestion.discovery import _run_topic_sweep


def _settings(max_results: int = 1000, min_stars: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        github=SimpleNamespace(max_results_per_search=max_results, min_stars_threshold=min_stars)
    )


def _item(repo_id: int, stars: int = 100) -> dict:
    return {
        "id": repo_id,
        "full_name": f"owner/repo{repo_id}",
        "name": f"repo{repo_id}",
        "owner": {"login": "owner", "type": "User"},
        "stargazers_count": stars,
        "html_url": f"https://github.com/owner/repo{repo_id}",
    }


def _classifier():
    c = SimpleNamespace()
    c.classify = lambda topics, description, language: ([], [])
    c.detect_commercial_equiv = lambda text: []
    return c


def test_full_single_page_result_is_not_truncated():
    client = AsyncMock()
    client.search_repos.return_value = {
        "total_count": 3,
        "items": [_item(1), _item(2), _item(3)],
    }
    repos, truncated = asyncio.run(
        _run_topic_sweep("t", "q", set(), client, _classifier(), None, _settings(max_results=1000))
    )
    assert truncated is False
    assert len(repos) == 3
    client.search_repos.assert_awaited_once()  # empty 2nd page never needed


def test_result_capped_by_our_own_budget_is_truncated():
    # GitHub has 250 matches total, but our own budget only lets us fetch 100.
    client = AsyncMock()
    client.search_repos.return_value = {
        "total_count": 250,
        "items": [_item(i) for i in range(100)],
    }
    repos, truncated = asyncio.run(
        _run_topic_sweep("t", "q", set(), client, _classifier(), None, _settings(max_results=100))
    )
    assert truncated is True
    assert len(repos) == 100
    client.search_repos.assert_awaited_once()  # stopped after hitting our budget


def test_githubs_hard_1000_cap_is_truncated():
    # 5000 real matches on GitHub; even with an unlimited budget we can only
    # ever pull 10 pages x 100 = 1000 via the Search API.
    client = AsyncMock()
    client.search_repos.return_value = {
        "total_count": 5000,
        "items": [_item(i) for i in range(100)],
    }
    repos, truncated = asyncio.run(
        _run_topic_sweep("t", "q", set(), client, _classifier(), None, _settings(max_results=1000000))
    )
    assert truncated is True
    assert client.search_repos.await_count == 10  # exhausted all 10 pages


def test_api_error_mid_fetch_is_treated_as_truncated():
    client = AsyncMock()
    client.search_repos.side_effect = Exception("boom")
    repos, truncated = asyncio.run(
        _run_topic_sweep("t", "q", set(), client, _classifier(), None, _settings())
    )
    assert truncated is True
    assert repos == []


def test_no_results_is_not_truncated():
    client = AsyncMock()
    client.search_repos.return_value = {"total_count": 0, "items": []}
    repos, truncated = asyncio.run(
        _run_topic_sweep("t", "q", set(), client, _classifier(), None, _settings())
    )
    assert truncated is False
    assert repos == []


def test_known_ids_filtered_but_not_truncated():
    # All items already known -> repos empty, but we DID see everything GitHub had.
    client = AsyncMock()
    client.search_repos.return_value = {"total_count": 2, "items": [_item(1), _item(2)]}
    repos, truncated = asyncio.run(
        _run_topic_sweep("t", "q", {1, 2}, client, _classifier(), None, _settings())
    )
    assert truncated is False
    assert repos == []
