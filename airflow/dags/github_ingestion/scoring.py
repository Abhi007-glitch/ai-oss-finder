import logging
from typing import Any, Dict

from github_ingestion.common import get_cached_services

from src.repositories.repo import RepoRepository

logger = logging.getLogger(__name__)


def recompute_all_scores(**context: Any) -> Dict[str, Any]:
    """Weekly score recompute from already-stored data (no API calls).

    Re-derives velocity, activity, maintenance, trust and combined scores from the
    fields persisted by discovery / snapshots / enrichment, keeping labels in sync
    after time-based decay (e.g. a repo going dormant) even when no new data arrived.
    """
    _, _, scorer, db = get_cached_services()

    with db.get_session() as session:
        repo_repo = RepoRepository(session)
        repos = repo_repo.get_all_active()
        logger.info("Recomputing scores for %d repos", len(repos))

        updated = 0
        for repo in repos:
            scores = scorer.score_repo(
                stars=repo.current_stars or 0,
                stars_7d_ago=repo.stars_at_7d_ago,
                stars_30d_ago=repo.stars_at_30d_ago,
                forks=repo.forks_count or 0,
                pushed_at=repo.pushed_at,
                created_at=repo.github_created_at,
                is_org_backed=repo.is_org_backed or False,
                is_org_verified=repo.is_org_verified or False,
                license_key=repo.license_key,
                latest_release_tag=repo.latest_release_tag,
                homepage=repo.homepage,
                issue_resolution_rate=float(repo.issue_resolution_rate or 0),
                contributors_count=repo.contributors_count,
                release_count=repo.release_count or 0,
                has_ci=repo.has_ci or False,
                is_archived=repo.is_archived or False,
            )
            repo_repo.update_scores(repo.id, scores)
            updated += 1

        session.commit()
        logger.info("Score recompute complete: %d repos updated", updated)

    # NOTE: OpenSearch score propagation (update_by_query) is wired in Phase 3+,
    # once the chunk index exists.
    return {"repos_rescored": updated}
