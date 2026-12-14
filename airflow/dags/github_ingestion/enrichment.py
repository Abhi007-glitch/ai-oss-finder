import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict

from github_ingestion.common import get_cached_services, split_owner_name

from src.config import get_settings
from src.repositories.repo import RepoRepository

logger = logging.getLogger(__name__)

# Repos per aliased GraphQL request. Smaller than the snapshot batch because each
# repo carries a richer sub-selection (releases/issues/languages), which raises
# the GraphQL point cost per node.
GRAPHQL_BATCH_SIZE = 20


def _max_concurrent() -> int:
    """Bounded concurrency from the capacity profile (see src/config.py)."""
    return get_settings().capacity.max_concurrent


def _needs_languages(repo: Any) -> bool:
    """True if this repo has no stored language breakdown yet.

    `languages(first: 20)` costs ~20 GraphQL nodes/repo — by far the most
    expensive part of the enrichment query — while a repo's language mix is
    near-static. So we fetch it once (on first enrichment) and never refresh it,
    rather than paying for it on every recurring pass. See docs/hld-ingestion-scalability.md (C4).
    """
    return not getattr(repo, "languages_breakdown", None)


def _build_enrich_query(batch: list) -> str:
    """Build one aliased GraphQL query covering 6 of the 7 enrichment fields.

    Everything except contributor count is available on the GraphQL Repository
    type; contributor count has no GraphQL equivalent and stays on REST.
    The `languages` block is included only for repos that don't have it yet.
    """
    fields = []
    for idx, repo in enumerate(batch):
        parts = split_owner_name(repo.full_name)
        if parts is None:
            logger.warning("Skipping malformed full_name: %s", repo.full_name)
            continue
        owner, name = parts
        languages_line = (
            f"    languages(first: 20) {{ edges {{ size node {{ name }} }} }}\n"
            if _needs_languages(repo)
            else ""
        )
        fields.append(
            f'  r{idx}: repository(owner: "{owner}", name: "{name}") {{\n'
            f"    databaseId\n"
            f"    releases(first: 1, orderBy: {{field: CREATED_AT, direction: DESC}}) "
            f"{{ totalCount nodes {{ tagName publishedAt }} }}\n"
            f"    openIssues: issues(states: OPEN) {{ totalCount }}\n"
            f"    closedIssues: issues(states: CLOSED) {{ totalCount }}\n"
            f"    mentionableUsers {{ totalCount }}\n"
            f"{languages_line}"
            f"    owner {{ __typename ... on Organization {{ isVerified }} }}\n"
            f'    ci: object(expression: "HEAD:.github/workflows") {{ __typename }}\n'
            f"  }}"
        )
    return "query {\n" + "\n".join(fields) + "\n}"


def _parse_enrich_node(node: Dict[str, Any]) -> Dict[str, Any]:
    """Map a GraphQL repository node onto the enrichment dict shape.

    readme_meta is left as None here and filled from REST by the caller.
    """
    releases = node.get("releases") or {}
    release_nodes = releases.get("nodes") or []
    latest = release_nodes[0] if release_nodes else {}

    open_count = (node.get("openIssues") or {}).get("totalCount", 0) or 0
    closed_count = (node.get("closedIssues") or {}).get("totalCount", 0) or 0
    total = open_count + closed_count

    # None => not requested this pass (already stored), so the caller must leave
    # the existing value alone. {} => requested but the repo genuinely has none.
    languages_node = node.get("languages")
    languages = (
        {
            edge["node"]["name"]: edge.get("size", 0)
            for edge in languages_node.get("edges", [])
            if edge.get("node")
        }
        if languages_node is not None
        else None
    )

    owner = node.get("owner") or {}

    return {
        # Proxy for contributor count (HLD C1): GitHub's GraphQL API has no
        # `contributors` field, and the REST equivalent cost 1 call/repo — half
        # the entire Core budget. mentionableUsers (contributors + participants)
        # is close enough for a signal that saturates at 20 and only feeds the
        # quality_tier label, never combined_score.
        "contributors_count": (node.get("mentionableUsers") or {}).get("totalCount"),
        "release_count": releases.get("totalCount", 0),
        "latest_release_tag": latest.get("tagName"),
        "latest_release_date": latest.get("publishedAt"),
        "open_issues": open_count,
        "closed_issues": closed_count,
        "total_issues": total,
        "issue_resolution_rate": closed_count / max(total, 1),
        "has_ci": node.get("ci") is not None,
        "languages_breakdown": languages,
        # isVerified only exists on Organization owners; absent → falsy → False.
        "is_org_verified": bool(owner.get("isVerified")),
        "readme_meta": None,  # filled from REST /readme (resolves any filename/case)
    }


async def _fetch_graph_fields(client: Any, repos: list) -> Dict[str, Dict[str, Any]]:
    """GraphQL-batch the 6 fields available via GraphQL (~20 repos/request)."""
    results: Dict[str, Dict[str, Any]] = {}
    batches = [repos[i : i + GRAPHQL_BATCH_SIZE] for i in range(0, len(repos), GRAPHQL_BATCH_SIZE)]
    sem = asyncio.Semaphore(_max_concurrent())

    async def _run_batch(batch: list) -> None:
        # Aliases are positional (r0..rN), so index back to the originating repo.
        indexed = {f"r{idx}": repo for idx, repo in enumerate(batch) if split_owner_name(repo.full_name)}
        async with sem:
            try:
                payload = await client.graphql(_build_enrich_query(batch))
            except Exception as e:
                logger.warning("Enrich GraphQL batch of %d repos failed: %s", len(batch), e)
                return
        for err in payload.get("errors", []):
            logger.debug("GraphQL enrich partial error: %s", err.get("message"))
        for alias, node in (payload.get("data") or {}).items():
            repo = indexed.get(alias)
            if repo and node:
                results[repo.full_name] = _parse_enrich_node(node)

    await asyncio.gather(*(_run_batch(batch) for batch in batches))
    return results


async def _fetch_readmes(client: Any, repos: list) -> Dict[str, Dict[str, Any]]:
    """Concurrent REST fan-out for canonical READMEs (any filename/case/location).

    GraphQL can only do an exact-path `HEAD:README.md` lookup, which misses
    readme.md / README.rst / docs/README.md etc., so README content comes from
    the dedicated /readme endpoint instead.

    Sends the stored ETag as `If-None-Match` (HLD C2): an unchanged README comes
    back `304`, which costs no rate-limit quota at all. This is the only
    remaining per-repo REST call, so making it conditional is what lifts the
    enrichment ceiling from ~2,500 to ~50,000 repos/hour.
    """
    sem = asyncio.Semaphore(_max_concurrent())

    async def _one(repo: Any) -> tuple:
        async with sem:
            etag = getattr(repo, "readme_etag", None)
            return repo.full_name, await client.get_readme(repo.full_name, etag=etag)

    return dict(await asyncio.gather(*(_one(repo) for repo in repos)))


async def _enrich_batch(client: Any, repos: list) -> Dict[str, Dict[str, Any]]:
    """Fetch all enrichment fields: GraphQL for everything it supports, plus one
    conditional REST call per repo for the README.

    The GraphQL point pool and the Core REST pool are independent, so both
    phases run concurrently. Returns {full_name: enrichment_dict}.
    """
    graph_data, readmes = await asyncio.gather(
        _fetch_graph_fields(client, repos),
        _fetch_readmes(client, repos),
    )
    for full_name, data in graph_data.items():
        data["readme_meta"] = readmes.get(full_name)
    return graph_data


def _parse_dt(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def enrich_all_repos(**context: Any) -> Dict[str, Any]:
    """Phase 1B: deep enrichment of tracked repos (contributors, releases, issues,
    CI, languages, org verification, README SHA) + full score recompute."""
    client, _, scorer, db = get_cached_services()
    settings = get_settings()
    limit = settings.capacity.enrichment_batch_limit

    with db.get_session() as session:
        repo_repo = RepoRepository(session)
        repos = repo_repo.get_needs_enrichment(limit=limit)
        logger.info("Enriching %d repos (limit=%d)", len(repos), limit)

        enriched = asyncio.run(_enrich_batch(client, repos))

        updated = 0
        now = datetime.now(timezone.utc)
        for repo in repos:
            data = enriched.get(repo.full_name)
            if data is None:
                continue

            repo.contributors_count = data["contributors_count"]
            repo.release_count = data["release_count"]
            repo.latest_release_tag = data["latest_release_tag"]
            repo.latest_release_date = _parse_dt(data["latest_release_date"])
            repo.open_issues_count = data["open_issues"]
            repo.closed_issues = data["closed_issues"]
            repo.total_issues = data["total_issues"]
            repo.issue_resolution_rate = data["issue_resolution_rate"]
            repo.has_ci = data["has_ci"]
            # Only written on first enrichment (None = not fetched this pass).
            if data["languages_breakdown"] is not None:
                repo.languages_breakdown = data["languages_breakdown"]
            repo.is_org_verified = data["is_org_verified"]

            # README SHA gate — flag for re-download/re-chunk when it changed (Phase 2).
            # A `not_modified` result is a 304: nothing changed and no quota was
            # spent, so there is nothing to update.
            readme_meta = data.get("readme_meta")
            if readme_meta and not readme_meta.get("not_modified"):
                repo.readme_etag = readme_meta.get("etag")
                new_sha = readme_meta.get("sha")
                repo.readme_size_bytes = readme_meta.get("size")
                repo.readme_check_date = now
                if new_sha and new_sha != repo.readme_sha:
                    repo.readme_sha = new_sha
                    # Store the raw README body so Phase 2 chunking has an input.
                    # GraphQL Blob.text is null for binary/oversized blobs — keep
                    # the old body in that case rather than wiping it.
                    readme_text = readme_meta.get("text")
                    if readme_text is not None:
                        repo.readme_raw = readme_text
                        repo.readme_processed = False

            # Recompute the full score set now that enrichment fields are populated.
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
            repo.last_crawled_at = now
            # Close the change-gate: this repo is enriched as of its current
            # pushed_at, so it won't be re-fetched until it's pushed to again.
            repo.last_enriched_push_at = repo.pushed_at
            updated += 1

        session.commit()
        logger.info("Enrichment complete: %d repos updated", updated)

    return {"repos_enriched": updated, "attempted": len(repos)}
