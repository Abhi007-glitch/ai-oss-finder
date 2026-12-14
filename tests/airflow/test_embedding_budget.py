"""The free-tier token budget must be *enforced*, not advisory.

Embedding is the only stage that can cost real money, so the capacity profile's
monthly token allowance stops the run rather than merely logging a warning.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from github_ingestion.embedding import _index_all
from src.services.embeddings.jina_client import estimate_tokens


def _repo(name):
    return SimpleNamespace(
        id=name, full_name=name, description="", domain_tags=[], language="Python",
        quality_tier="STABLE", combined_score=1.0, current_stars=10,
    )


def _repo_repo(chars_per_repo):
    """A repo_repo whose every repo yields one ASCII chunk of `chars_per_repo` chars."""
    rr = MagicMock()
    rr.get_readme_chunks.return_value = [
        SimpleNamespace(chunk_index=0, text="x" * chars_per_repo, section_title="s", breadcrumb="b",
                        word_count=1)
    ]
    return rr


def _indexer(errors=0):
    ix = MagicMock()
    ix.index_repo = AsyncMock(return_value={"chunks_indexed": 1, "embeddings_generated": 1, "errors": errors})
    return ix


def test_unlimited_allowance_processes_everything():
    rr, ix = _repo_repo(100), _indexer()
    repos = [_repo(f"o/r{i}") for i in range(5)]

    result = asyncio.run(_index_all(rr, repos, ix, token_allowance=0))  # 0 = unlimited

    assert result["repos_indexed"] == 5
    assert result["budget_stopped"] == 0


def test_stops_early_when_allowance_runs_out():
    # 300 ASCII chars -> 101 estimated tokens/repo. An allowance of 300 affords exactly 2.
    rr, ix = _repo_repo(300), _indexer()
    repos = [_repo(f"o/r{i}") for i in range(5)]

    result = asyncio.run(_index_all(rr, repos, ix, token_allowance=300))

    assert result["repos_indexed"] == 2
    assert result["budget_stopped"] == 1
    assert result["tokens"] == 2 * estimate_tokens("x" * 300)
    assert ix.index_repo.await_count == 2        # never spent on the 3rd


def test_never_starts_a_repo_it_cannot_afford():
    """A repo is embedded whole or not at all — no partial spend."""
    rr, ix = _repo_repo(1000), _indexer()        # ~334 tokens/repo
    repos = [_repo("o/big")]

    result = asyncio.run(_index_all(rr, repos, ix, token_allowance=100))

    assert result["repos_indexed"] == 0
    assert result["budget_stopped"] == 1
    ix.index_repo.assert_not_awaited()           # zero tokens spent


def test_failed_repo_is_not_marked_embedded():
    rr, ix = _repo_repo(10), _indexer(errors=2)
    result = asyncio.run(_index_all(rr, [_repo("o/r")], ix, token_allowance=0))

    assert result["repos_indexed"] == 0
    rr.mark_embedded.assert_not_called()         # stays queued for retry


def test_summary_only_repo_skips_readme_chunks_and_counts_summary_tokens():
    rr, ix = _repo_repo(3000), _indexer()
    repo = _repo("o/r")
    repo.embedding_dirty_reason = "summary_updated"
    repo.technical_summary = "t" * 300
    repo.functional_summary = "f" * 300

    result = asyncio.run(_index_all(rr, [repo], ix, token_allowance=0))

    rr.get_readme_chunks.assert_not_called()              # chunks already indexed
    _, kwargs = ix.index_repo.call_args
    assert kwargs["summaries_only"] is True
    assert result["tokens"] == 2 * estimate_tokens("x" * 300)
