"""Phase 3 — embed README chunks and index them into OpenSearch.

Selects repos flagged `needs_reembedding` (set by Phase 2 chunking), loads their
stored chunks, embeds + indexes them, and clears the flag. Uses the Jina API
(embeddings) + OpenSearch (index); no GitHub API calls.
"""

import asyncio
import logging
from typing import Any, Dict

from github_ingestion.common import get_cached_services

from src.config import get_settings
from src.repositories.repo import RepoRepository
from src.services.embeddings.factory import make_embeddings_client
from src.services.indexing.readme_indexer import ReadmeIndexingService
from src.services.opensearch.factory import make_opensearch_client

logger = logging.getLogger(__name__)

# Repos per run. Embedding is the cost/latency driver (one Jina batch per repo),
# so this caps run length and API spend.
REPOS_PER_RUN = 50


def _repo_meta(repo: Any) -> Dict[str, Any]:
    return {
        "repo_id": str(repo.id),
        "full_name": repo.full_name,
        "description": repo.description,
        "domain_tags": repo.domain_tags,
        "language": repo.language,
        "quality_tier": repo.quality_tier,
        "combined_score": repo.combined_score,
        "current_stars": repo.current_stars,
    }


def _chunk_dict(c: Any) -> Dict[str, Any]:
    return {
        "chunk_index": c.chunk_index,
        "text": c.text,
        "section_title": c.section_title,
        "breadcrumb": c.breadcrumb,
        "word_count": c.word_count,
    }


async def _index_all(repo_repo: RepoRepository, repos: list, indexer: ReadmeIndexingService) -> Dict[str, int]:
    indexed_repos = 0
    total_chunks = 0
    total_tokens = 0
    for repo in repos:
        try:
            chunks = [_chunk_dict(c) for c in repo_repo.get_readme_chunks(repo.id)]
            stats = await indexer.index_repo(_repo_meta(repo), chunks)
            if stats["errors"] == 0:
                repo_repo.mark_embedded(repo.id)
                indexed_repos += 1
                total_chunks += stats["chunks_indexed"]
                total_tokens += sum(c["word_count"] or 0 for c in chunks)
            else:
                logger.warning("Repo %s indexed with %d errors; left for retry", repo.full_name, stats["errors"])
        except Exception as e:
            logger.warning("Indexing failed for %s: %s", repo.full_name, e)
    return {"repos_indexed": indexed_repos, "chunks_indexed": total_chunks, "tokens": total_tokens}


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

    with db.get_session() as session:
        repo_repo = RepoRepository(session)
        repos = repo_repo.get_needs_reembedding(limit=REPOS_PER_RUN)
        logger.info("Embedding/indexing %d repos", len(repos))

        async def _run() -> Dict[str, int]:
            try:
                return await _index_all(repo_repo, repos, indexer)
            finally:
                await embeddings_client.close()

        result = asyncio.run(_run())
        repo_repo.record_embedding_budget(repos_refreshed=result["repos_indexed"], tokens_used=result["tokens"])
        session.commit()
        logger.info("Indexing complete: %d repos, %d chunks", result["repos_indexed"], result["chunks_indexed"])

    return {"repos_indexed": result["repos_indexed"], "chunks_indexed": result["chunks_indexed"]}
