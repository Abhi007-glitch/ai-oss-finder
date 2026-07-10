import logging
from typing import Any, Dict

from github_ingestion.common import get_cached_services

from src.repositories.repo import RepoRepository
from sqlalchemy import func, select
from src.models.repo import GitHubRepo

logger = logging.getLogger(__name__)


def generate_pipeline_report(**context: Any) -> None:
    _, _, _, db = get_cached_services()
    ti = context.get("ti")

    with db.get_session() as session:
        total = session.scalar(select(func.count(GitHubRepo.id)))
        active = session.scalar(select(func.count(GitHubRepo.id)).where(GitHubRepo.is_active == True))
        needs_embed = session.scalar(select(func.count(GitHubRepo.id)).where(GitHubRepo.needs_reembedding == True))

        # Top 5 by combined_score
        top_repos = session.scalars(
            select(GitHubRepo)
            .where(GitHubRepo.combined_score.isnot(None))
            .order_by(GitHubRepo.combined_score.desc())
            .limit(5)
        ).all()

    summary: Dict[str, Any] = {
        "total_repos": total,
        "active_repos": active,
        "needs_reembedding": needs_embed,
        "top_repos": [
            {"full_name": r.full_name, "stars": r.current_stars, "score": round(r.combined_score or 0, 3)}
            for r in top_repos
        ],
    }

    # Pull XCom from upstream tasks if available
    if ti:
        disc = ti.xcom_pull(key="discovery_summary", include_prior_dates=False)
        snap = ti.xcom_pull(task_ids="collect_star_snapshots")
        chunked = ti.xcom_pull(task_ids="chunk_unprocessed_readmes")
        indexed = ti.xcom_pull(task_ids="embed_and_index_repos")
        if disc:
            summary["discovery"] = disc
        if snap:
            summary["snapshots"] = snap
        if chunked:
            summary["chunking"] = chunked
        if indexed:
            summary["indexing"] = indexed

    for line in [
        f"Total repos: {summary['total_repos']}",
        f"Active: {summary['active_repos']}",
        f"Needs re-embedding: {summary['needs_reembedding']}",
        "Top repos by score:",
        *[f"  {r['full_name']} — stars={r['stars']} score={r['score']}" for r in summary.get("top_repos", [])],
    ]:
        logger.info(line)
