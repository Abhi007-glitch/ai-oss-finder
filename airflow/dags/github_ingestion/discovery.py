import asyncio
import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List

from github_ingestion.common import get_cached_services

from src.config import get_settings
from src.repositories.repo import RepoRepository
from src.schemas.github.repo import GitHubRepoRaw, RepoCreate

logger = logging.getLogger(__name__)


def setup_environment(**context: Any) -> None:
    settings = get_settings()
    logger.info("GitHub token configured: %s", "yes" if settings.github.token else "NO — rate limits apply")
    logger.info("Min stars threshold: %d", settings.github.min_stars_threshold)


def _build_discovery_query(topic: str, min_stars: int, since_date: date | None) -> str:
    # Qualifiers must be space-separated; httpx URL-encodes the spaces.
    parts = [f"topic:{topic}", f"stars:>{min_stars}", "archived:false", "fork:false", "is:public"]
    if since_date:
        parts.append(f"created:>{since_date.isoformat()}")
    return " ".join(parts)


def _build_pushed_sweep_query(topic: str, min_stars: int) -> str:
    since = (datetime.now(timezone.utc) - timedelta(days=7)).date().isoformat()
    return " ".join([f"topic:{topic}", f"stars:>{min_stars}", "archived:false", "fork:false", f"pushed:>{since}"])


def _build_threshold_query(topic: str, min_stars: int, multiplier: int) -> str:
    return " ".join([f"topic:{topic}", f"stars:{min_stars}..{min_stars * multiplier}", "archived:false", "fork:false"])


async def _run_topic_sweep(
    topic: str,
    query: str,
    known_ids: set,
    client: Any,
    classifier: Any,
    scorer: Any,
    settings: Any,
    sort: str = "stars",
) -> List[RepoCreate]:
    repos = []
    for page in range(1, 11):  # max 10 pages = 1000 results
        try:
            result = await client.search_repos(query, sort=sort, per_page=100, page=page)
        except Exception as e:
            logger.warning("Search error for topic %s page %d: %s", topic, page, e)
            break

        items = result.get("items", [])
        if not items:
            break

        for item in items:
            raw = GitHubRepoRaw(**item)

            # Hard filters
            if raw.id in known_ids:
                continue
            if raw.fork or raw.archived or raw.disabled:
                continue
            if raw.stargazers_count < settings.github.min_stars_threshold:
                continue

            # Classification
            domain_tags, use_case_tags = classifier.classify(raw.topics, raw.description, raw.language)
            commercial_equiv = classifier.detect_commercial_equiv(f"{raw.description or ''} {' '.join(raw.topics)}")

            repo = RepoCreate.from_raw(
                raw,
                domain_tags=domain_tags,
                use_case_tags=use_case_tags,
                commercial_equivalent=commercial_equiv,
            )
            repos.append(repo)
            known_ids.add(raw.id)

        total = result.get("total_count", 0)
        fetched = (page - 1) * 100 + len(items)
        if fetched >= min(total, settings.github.max_results_per_search):
            break

    return repos


def _store_candidates(candidates: List[RepoCreate], repo_repo: RepoRepository, scorer: Any) -> int:
    """Upsert candidates and compute their initial scores. Returns count stored."""
    stored = 0
    for repo_data in candidates:
        try:
            repo = repo_repo.upsert(repo_data)
            scores = scorer.score_repo(
                stars=repo.current_stars,
                stars_7d_ago=None,
                stars_30d_ago=None,
                forks=repo.forks_count or 0,
                pushed_at=repo.pushed_at,
                created_at=repo.github_created_at,
                is_org_backed=repo.is_org_backed or False,
                is_org_verified=repo.is_org_verified or False,
                license_key=repo.license_key,
                latest_release_tag=repo.latest_release_tag,
                homepage=repo.homepage,
                issue_resolution_rate=0.0,
                contributors_count=None,
                release_count=0,
                has_ci=False,
                is_archived=repo.is_archived or False,
            )
            repo_repo.update_scores(repo.id, scores)
            stored += 1
        except Exception as e:
            logger.warning("Failed to store %s: %s", repo_data.full_name, e)
    return stored


def _is_stale(ts: datetime | None, days: int = 6) -> bool:
    """True if a sweep timestamp is missing or older than `days`."""
    if ts is None:
        return True
    ts_aware = ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - ts_aware).days > days


def discover_and_store_repos(**context: Any) -> Dict[str, Any]:
    client, classifier, scorer, db = get_cached_services()
    settings = get_settings()
    min_stars = settings.github.min_stars_threshold
    multiplier = settings.github.threshold_multiplier
    weekday = datetime.now(timezone.utc).weekday()  # Mon=0 ... Sun=6

    with db.get_session() as session:
        repo_repo = RepoRepository(session)
        known_ids = repo_repo.get_known_github_ids()
        logger.info("Known repos in DB: %d (weekday=%d)", len(known_ids), weekday)

        total_new = 0
        topic_results = {}

        for topic in settings.github.ai_search_topics:
            state = repo_repo.get_topic_state(topic)
            since_date = state.last_discovery_date if state else None
            freq = state.sweep_frequency if state else "weekly"

            # Decision tree (plan §"Signal interaction"):
            #  Signal 1 — created:>date  : daily-frequency topics, every Monday, or first run
            #  Signal 2 — pushed:>7d     : Mondays when the pushed sweep is stale
            #  Signal 3 — stars band     : Wednesdays when the threshold sweep is stale
            #  Signal 4 — known_ids skip : always (applied inside _run_topic_sweep)
            run_signal1 = state is None or freq == "daily" or weekday == 0
            run_signal2 = weekday == 0 and _is_stale(state.last_pushed_sweep if state else None)
            run_signal3 = weekday == 2 and _is_stale(state.last_threshold_sweep if state else None)

            queries: List[tuple] = []
            if run_signal1:
                queries.append(("discovery", _build_discovery_query(topic, min_stars, since_date), "stars"))
            if run_signal2:
                queries.append(("pushed_sweep", _build_pushed_sweep_query(topic, min_stars), "updated"))
            if run_signal3:
                queries.append(("threshold_sweep", _build_threshold_query(topic, min_stars, multiplier), "stars"))

            if not queries:
                topic_results[topic] = {"skipped": True}
                continue

            topic_found = 0
            topic_new = 0
            errored = False
            for signal, query, sort in queries:
                logger.info("Topic '%s' [%s] query=%s", topic, signal, query)
                try:
                    candidates = asyncio.run(
                        _run_topic_sweep(topic, query, known_ids, client, classifier, scorer, settings, sort=sort)
                    )
                except Exception as e:
                    logger.error("Topic %s [%s] failed: %s", topic, signal, e)
                    errored = True
                    continue
                topic_found += len(candidates)
                topic_new += _store_candidates(candidates, repo_repo, scorer)

            # Advance cursors only for the signals that actually ran (and succeeded) this pass.
            repo_repo.upsert_topic_state(
                topic=topic,
                last_discovery_date=date.today() if (run_signal1 and topic_found) else None,
                last_run_type=queries[-1][0],
                repos_found=topic_found,
                mark_pushed_sweep=run_signal2 and not errored,
                mark_threshold_sweep=run_signal3 and not errored,
            )
            session.commit()
            topic_results[topic] = {"found": topic_found, "new": topic_new}
            total_new += topic_new
            logger.info("Topic '%s': found=%d new=%d", topic, topic_found, topic_new)

    context["ti"].xcom_push(key="discovery_summary", value={
        "total_new": total_new,
        "topics": topic_results,
    })
    return {"total_new": total_new}
