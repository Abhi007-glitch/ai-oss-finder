import asyncio
import logging
from datetime import date, timedelta, timezone
from datetime import datetime as dt
from typing import Any, Dict

from github_ingestion.common import get_cached_services, split_owner_name

from src.config import get_settings
from src.repositories.repo import RepoRepository
from src.services.scoring.scorer import CombinedScorer

logger = logging.getLogger(__name__)


# GraphQL lets us read many repos per request. Each repo is an aliased
# `repository(...)` field; databaseId == the REST id we store as github_id.
GRAPHQL_BATCH_SIZE = 100      # aliased lookups per request


def _parse_dt(value: Any) -> dt | None:
    if not value:
        return None
    try:
        return dt.fromisoformat(str(value).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def _build_star_query(batch: list) -> str:
    """Build one aliased GraphQL query for a batch of repos.

    Owner/name only contain [A-Za-z0-9._-] (GitHub handle rules), so they need
    no GraphQL string escaping. Repos that can't be split are dropped here.

    `pushedAt` rides along free (a scalar on an already-batched query) and makes
    this DAG double as the change-detection feed for enrichment — see HLD C3.
    """
    fields = []
    for idx, repo in enumerate(batch):
        parts = split_owner_name(repo.full_name)
        if parts is None:
            logger.warning("Skipping malformed full_name: %s", repo.full_name)
            continue
        owner, name = parts
        fields.append(
            f'  r{idx}: repository(owner: "{owner}", name: "{name}") '
            f"{{ databaseId stargazerCount pushedAt }}"
        )
    return "query {\n" + "\n".join(fields) + "\n}"


async def _fetch_star_counts(client: Any, repos: list) -> Dict[int, Dict[str, Any]]:
    """Batch-fetch star counts + pushedAt via GraphQL (~100 repos/request).

    Returns {github_id: {"stars": int, "pushed_at": str|None}}. Repos that 404
    (renamed/deleted) come back as a null node plus a partial error and are
    simply omitted.
    """
    results: Dict[int, Dict[str, Any]] = {}
    batches = [repos[i : i + GRAPHQL_BATCH_SIZE] for i in range(0, len(repos), GRAPHQL_BATCH_SIZE)]
    sem = asyncio.Semaphore(get_settings().capacity.max_concurrent)

    async def _run_batch(batch: list) -> None:
        query = _build_star_query(batch)
        async with sem:
            try:
                payload = await client.graphql(query)
            except Exception as e:
                logger.warning("Star batch of %d repos failed: %s", len(batch), e)
                return
        for err in payload.get("errors", []):
            # Partial errors (e.g. a single renamed repo) — the rest still resolve.
            logger.debug("GraphQL star query partial error: %s", err.get("message"))
        for node in (payload.get("data") or {}).values():
            if not node:
                continue
            db_id = node.get("databaseId")
            stars = node.get("stargazerCount")
            if db_id is not None and stars is not None:
                results[db_id] = {"stars": stars, "pushed_at": node.get("pushedAt")}

    await asyncio.gather(*(_run_batch(batch) for batch in batches))
    logger.info("Fetched stars for %d/%d repos across %d GraphQL batches", len(results), len(repos), len(batches))
    return results


def collect_star_snapshots(**context: Any) -> Dict[str, Any]:
    client, _, scorer, db = get_cached_services()
    settings = get_settings()
    today = date.today()
    date_7d_ago = today - timedelta(days=7)
    date_30d_ago = today - timedelta(days=30)

    with db.get_session() as session:
        repo_repo = RepoRepository(session)
        # This DAG is the change-detection feed, so it must see the whole
        # catalog. The cap is profile-driven and truncation is logged loudly —
        # it used to be a silent default that would quietly stop covering
        # repos past 10,000.
        repo_cap = settings.capacity.snapshot_repo_limit
        repos = repo_repo.get_all_active(limit=repo_cap)
        if len(repos) >= repo_cap:
            logger.error(
                "Snapshot catalog TRUNCATED at %d repos — repos beyond this are not "
                "being snapshotted or change-detected. Raise CAPACITY__SNAPSHOT_REPO_LIMIT "
                "or move to a larger capacity profile.", repo_cap,
            )
        logger.info("Collecting star snapshots for %d repos (cap=%d)", len(repos), repo_cap)

        # Fetch current star counts + pushedAt (the change-detection feed)
        star_data = asyncio.run(_fetch_star_counts(client, repos))

        updated = 0
        for repo in repos:
            entry = star_data.get(repo.github_id)
            if entry is None:
                continue
            current_stars = entry["stars"]

            # Keep pushed_at fresh — enrichment's change gate reads it.
            pushed_at = _parse_dt(entry.get("pushed_at"))
            if pushed_at is not None:
                repo.pushed_at = pushed_at

            # Store today's snapshot
            repo_repo.insert_star_snapshot(repo.id, repo.full_name, current_stars, today)

            # Fetch historical snapshots for velocity
            snap_7d = repo_repo.get_star_snapshot(repo.id, date_7d_ago)
            snap_30d = repo_repo.get_star_snapshot(repo.id, date_30d_ago)

            stars_7d_ago = snap_7d.star_count if snap_7d else None
            stars_30d_ago = snap_30d.star_count if snap_30d else None

            # Update repo star fields and recompute scores
            repo.current_stars = current_stars
            repo.stars_at_7d_ago = stars_7d_ago
            repo.stars_at_30d_ago = stars_30d_ago

            scores = scorer.score_repo(
                stars=current_stars,
                stars_7d_ago=stars_7d_ago,
                stars_30d_ago=stars_30d_ago,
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
        logger.info("Star snapshots collected for %d repos", updated)

    return {"repos_updated": updated, "snapshot_date": str(today)}
