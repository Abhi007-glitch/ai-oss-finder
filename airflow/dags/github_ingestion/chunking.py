"""Phase 2 — README parsing & chunking.

Reads repos whose README hasn't been chunked yet (`readme_processed == False`),
parses the markdown into heading-scoped sections, chunks along those boundaries,
stores the chunks, and flags the repo for Phase 3 re-embedding.

No GitHub API calls — operates purely on `readme_raw` already stored by the
enrichment/discovery pipeline, so it is independent of GitHub rate limits.
"""

import logging
from typing import Any, Dict

from github_ingestion.common import get_cached_services

from src.config import get_settings
from src.repositories.repo import RepoRepository
from src.services.indexing.markdown_parser import parse_readme_sections
from src.services.indexing.readme_chunker import ReadmeChunker
from src.services.indexing.readme_signals import extract_readme_signals

logger = logging.getLogger(__name__)


def chunk_unprocessed_readmes(**context: Any) -> Dict[str, Any]:
    _, _, _, db = get_cached_services()
    # Per-run volume comes from the capacity profile (see src/config.py).
    # Pure CPU/DB work, so this bounds run length, not API spend.
    limit = get_settings().capacity.chunk_batch_limit
    chunker = ReadmeChunker()

    with db.get_session() as session:
        repo_repo = RepoRepository(session)
        repos = repo_repo.get_repos_for_readme_chunking(limit=limit)
        logger.info("Chunking READMEs for %d repos (capacity limit=%d)", len(repos), limit)

        processed = 0
        total_chunks = 0
        for repo in repos:
            try:
                # Savepoint per repo: a failure rolls back only this repo's
                # delete+insert, never wiping chunks without replacing them and
                # never poisoning the shared transaction for the rest of the batch.
                with session.begin_nested():
                    # Parse once; reuse the structure for both signals and chunking.
                    structure = parse_readme_sections(repo.readme_raw, intro_title=repo.full_name)
                    signals = extract_readme_signals(repo.readme_raw, structure)
                    repo.readme_badge_info = signals.badge_info
                    repo.readme_has_demo_link = signals.has_demo_link
                    repo.readme_has_comparison = signals.has_comparison
                    repo.readme_detected_deps = signals.detected_deps

                    chunks = chunker.chunk_readme(repo.full_name, str(repo.id), repo.readme_raw)
                    written = repo_repo.replace_readme_chunks(repo.id, repo.full_name, chunks)
                    repo_repo.mark_readme_processed(repo.id)
                total_chunks += written
                processed += 1
            except Exception as e:
                logger.warning("Chunking failed for %s: %s", repo.full_name, e)

        session.commit()
        logger.info("Chunking complete: %d repos, %d chunks", processed, total_chunks)

    return {"repos_processed": processed, "chunks_created": total_chunks}
