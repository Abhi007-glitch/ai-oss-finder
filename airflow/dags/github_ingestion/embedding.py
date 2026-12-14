"""Phase 3 — embed README chunks and index them into OpenSearch.

Selects repos flagged `needs_reembedding` (set by Phase 2 chunking, or by
summarize_repos.py when only the LLM summaries changed), loads their stored
chunks and summaries, embeds + indexes them, and clears the flag. Uses the Jina API
(embeddings) + OpenSearch (index); no GitHub API calls.
"""

import asyncio
import logging
from typing import Any, Dict

from github_ingestion.common import get_cached_services

from src.config import get_settings
from src.models.repo import SUMMARY_DIRTY_REASON
from src.repositories.repo import RepoRepository
from src.services.embeddings.factory import make_embeddings_client
from src.services.embeddings.jina_client import estimate_tokens
from src.services.indexing.readme_indexer import ReadmeIndexingService
from src.services.opensearch.factory import make_opensearch_client
from src.services.opensearch.index_config import DOC_TYPE_FUNCTIONAL_SUMMARY, DOC_TYPE_TECHNICAL_SUMMARY

logger = logging.getLogger(__name__)

# Embedding is the only stage that can cost real money, so its limits come from
# the capacity profile (src/config.py) and are enforced, not just advisory:
#   * embed_batch_limit             — repos per run
#   * embedding_monthly_token_budget — hard monthly stop (0 = unlimited)
#   * max_indexed_chunks            — protects a small OpenSearch (0 = unlimited)
# Pre-spend token estimates use the Jina client's character-based estimator.
# Calibrated on 50 repos / 641 chunks Jina actually billed (383,284 tokens): it
# came out at 1.06x the real count, while the old words x 1.4 rule gave 0.51x
# (real ratio ~2.75 tokens/word, and much higher for CJK READMEs, which have few
# whitespace-separated words). Over-estimating is the safe direction for a budget.


def _repo_meta(repo: Any) -> Dict[str, Any]:
    return {
        "repo_id": str(repo.id),
        "full_name": repo.full_name,
        "description": repo.description,
        "domain_tags": repo.domain_tags,
        "use_domain": getattr(repo, "use_domain", None),
        "language": repo.language,
        "quality_tier": repo.quality_tier,
        "combined_score": repo.combined_score,
        "current_stars": repo.current_stars,
    }


def _summaries(repo: Any) -> Dict[str, Any]:
    return {
        DOC_TYPE_TECHNICAL_SUMMARY: getattr(repo, "technical_summary", None),
        DOC_TYPE_FUNCTIONAL_SUMMARY: getattr(repo, "functional_summary", None),
    }


def _chunk_dict(c: Any) -> Dict[str, Any]:
    return {
        "chunk_index": c.chunk_index,
        "text": c.text,
        "section_title": c.section_title,
        "breadcrumb": c.breadcrumb,
        "word_count": c.word_count,
    }


async def _index_all(
    repo_repo: RepoRepository,
    repos: list,
    indexer: ReadmeIndexingService,
    token_allowance: int = 0,
) -> Dict[str, int]:
    """Embed+index repos, stopping early if the token allowance runs out.

    :param token_allowance: remaining tokens for the month; 0 means unlimited.
    """
    indexed_repos = 0
    total_chunks = 0
    total_tokens = 0
    budget_stopped = False

    for repo in repos:
        try:
            summaries = _summaries(repo)
            # Only the summaries changed: the README chunks are already indexed.
            summaries_only = getattr(repo, "embedding_dirty_reason", None) == SUMMARY_DIRTY_REASON
            chunks = [] if summaries_only else [_chunk_dict(c) for c in repo_repo.get_readme_chunks(repo.id)]
            # Estimate before spending: a repo is embedded whole or not at all,
            # so never start one we can't afford.
            est_tokens = sum(estimate_tokens(c["text"]) for c in chunks)
            est_tokens += sum(estimate_tokens(t) for t in summaries.values() if t)
            if token_allowance and total_tokens + est_tokens > token_allowance:
                logger.warning(
                    "Monthly embedding token budget reached (%d used this run, next repo needs "
                    "~%d, allowance %d) — stopping early; remaining repos stay queued.",
                    total_tokens, est_tokens, token_allowance,
                )
                budget_stopped = True
                break

            stats = await indexer.index_repo(_repo_meta(repo), chunks, summaries=summaries, summaries_only=summaries_only)
            if stats["errors"] == 0:
                repo_repo.mark_embedded(repo.id)
                indexed_repos += 1
                total_chunks += stats["chunks_indexed"]
                total_tokens += est_tokens
            else:
                logger.warning("Repo %s indexed with %d errors; left for retry", repo.full_name, stats["errors"])
        except Exception as e:
            logger.warning("Indexing failed for %s: %s", repo.full_name, e)

    return {
        "repos_indexed": indexed_repos,
        "chunks_indexed": total_chunks,
        "tokens": total_tokens,
        "budget_stopped": int(budget_stopped),
    }


def embed_and_index_repos(**context: Any) -> Dict[str, Any]:
    _, _, _, db = get_cached_services()
    settings = get_settings()

    # NB: make_opensearch_client is @lru_cache'd, so it must be called with no
    # args — passing the Settings object would make lru_cache try to hash it, and
    # it has unhashable list fields (e.g. github.ai_search_topics).
    os_client = make_opensearch_client()
    os_client.setup_indices(force=False)  # idempotent: creates index + RRF pipeline if missing
    embeddings_client = make_embeddings_client(settings)
    indexer = ReadmeIndexingService(embeddings_client, os_client)

    cap = settings.capacity
    logger.info(
        "Capacity profile=%s (repos/run=%d, monthly tokens=%s, max chunks=%s)",
        cap.profile.value, cap.embed_batch_limit,
        cap.embedding_monthly_token_budget or "unlimited",
        cap.max_indexed_chunks or "unlimited",
    )

    # Guard the index size before spending anything — protects a small
    # OpenSearch, whose HNSW graphs must stay resident in memory.
    if not cap.unlimited_chunks:
        indexed = os_client.get_index_stats().get("document_count", 0)
        if indexed >= cap.max_indexed_chunks:
            logger.error(
                "Index holds %d chunks, at/over the %d cap for profile '%s' — skipping run. "
                "Raise CAPACITY__MAX_INDEXED_CHUNKS or move to a larger profile.",
                indexed, cap.max_indexed_chunks, cap.profile.value,
            )
            return {"repos_indexed": 0, "chunks_indexed": 0, "skipped": "max_indexed_chunks"}

    with db.get_session() as session:
        repo_repo = RepoRepository(session)

        # Hard monthly token stop, tracked in the embedding_budget table.
        allowance = 0
        if not cap.unlimited_tokens:
            used = repo_repo.get_embedding_tokens_this_month()
            allowance = cap.embedding_monthly_token_budget - used
            if allowance <= 0:
                logger.error(
                    "Monthly embedding token budget exhausted (%d/%d used) — skipping run. "
                    "Raise CAPACITY__EMBEDDING_MONTHLY_TOKEN_BUDGET or move to a larger profile.",
                    used, cap.embedding_monthly_token_budget,
                )
                return {"repos_indexed": 0, "chunks_indexed": 0, "skipped": "token_budget"}
            logger.info("Token budget: %d used this month, %d remaining", used, allowance)

        repos = repo_repo.get_needs_reembedding(limit=cap.embed_batch_limit)
        logger.info("Embedding/indexing %d repos", len(repos))

        async def _run() -> Dict[str, int]:
            try:
                return await _index_all(repo_repo, repos, indexer, token_allowance=allowance)
            finally:
                await embeddings_client.close()

        result = asyncio.run(_run())
        # Bill the budget with what Jina actually counted (from response usage),
        # which also covers tokens spent on repos that failed partway. The
        # word-based estimate only drives the in-run early stop.
        # A local model costs nothing, so it never bills the Jina budget.
        if getattr(embeddings_client, "is_local", False):
            billed = 0
        else:
            billed = embeddings_client.tokens_used or result["tokens"]
        repo_repo.record_embedding_budget(repos_refreshed=result["repos_indexed"], tokens_used=billed)
        session.commit()
        logger.info(
            "Indexing complete: %d repos, %d chunks, %d tokens billed by Jina (~%d estimated)",
            result["repos_indexed"], result["chunks_indexed"], billed, result["tokens"],
        )

    return {
        "repos_indexed": result["repos_indexed"],
        "chunks_indexed": result["chunks_indexed"],
        "tokens": billed,
        "budget_stopped": bool(result["budget_stopped"]),
    }
