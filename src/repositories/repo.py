import hashlib
import json
import logging
from datetime import date, datetime, timezone
from typing import List, Optional, Set
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from src.models.repo import EmbeddingBudget, GitHubRepo, RepoReadmeChunk, RepoStarSnapshot, TopicCrawlState
from src.schemas.github.repo import RepoCreate
from src.schemas.indexing.models import ReadmeChunk
from src.schemas.scoring.models import ScoreComponents

logger = logging.getLogger(__name__)


def _clamp(value: str | None, limit: int) -> str | None:
    """Truncate a string to fit a varchar column (None passes through)."""
    return value[:limit] if value and len(value) > limit else value


def _compute_content_hash(description: str | None, topics: list, domain_tags: list, commercial_equiv: list, pushed_at) -> str:
    payload = json.dumps({
        "description": description or "",
        "topics": sorted(topics or []),
        "domain_tags": sorted(domain_tags or []),
        "commercial_equivalent": sorted(commercial_equiv or []),
        "pushed_at": str(pushed_at),
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class RepoRepository:
    def __init__(self, session: Session):
        self.session = session

    # ── Core upsert ──────────────────────────────────────────────────────────

    def upsert(self, data: RepoCreate) -> GitHubRepo:
        existing = self.session.scalars(
            select(GitHubRepo).where(GitHubRepo.github_id == data.github_id)
        ).first()

        new_hash = _compute_content_hash(
            data.description, data.topics, data.domain_tags,
            data.commercial_equivalent, data.pushed_at,
        )

        if existing:
            changed = existing.content_hash != new_hash
            existing.description = data.description
            existing.topics = data.topics
            existing.domain_tags = data.domain_tags
            existing.commercial_equivalent = data.commercial_equivalent
            existing.use_case_tags = data.use_case_tags
            existing.current_stars = data.current_stars
            existing.forks_count = data.forks_count
            existing.subscribers_count = data.subscribers_count
            existing.open_issues_count = data.open_issues_count
            existing.pushed_at = data.pushed_at
            existing.github_updated_at = data.github_updated_at
            existing.homepage = data.homepage
            existing.last_crawled_at = datetime.now(timezone.utc)
            if changed:
                existing.content_hash = new_hash
                existing.needs_reembedding = True
                existing.embedding_dirty_reason = "metadata_changed"
            self.session.flush()
            return existing

        repo = GitHubRepo(
            github_id=data.github_id,
            full_name=data.full_name,
            owner=data.owner,
            name=data.name,
            url=data.url,
            description=data.description,
            homepage=data.homepage,
            topics=data.topics,
            language=data.language,
            license_key=data.license_key,
            license_name=data.license_name,
            current_stars=data.current_stars,
            forks_count=data.forks_count,
            subscribers_count=data.subscribers_count,
            open_issues_count=data.open_issues_count,
            pushed_at=data.pushed_at,
            github_created_at=data.github_created_at,
            github_updated_at=data.github_updated_at,
            is_fork=data.is_fork,
            is_archived=data.is_archived,
            is_template=data.is_template,
            is_org_backed=data.is_org_backed,
            domain_tags=data.domain_tags,
            commercial_equivalent=data.commercial_equivalent,
            use_case_tags=data.use_case_tags,
            discovery_source=data.discovery_source,
            content_hash=new_hash,
            needs_reembedding=True,
            embedding_dirty_reason="new_repo",
            last_crawled_at=datetime.now(timezone.utc),
        )
        self.session.add(repo)
        self.session.flush()
        return repo

    def update_scores(self, repo_id: UUID, scores: ScoreComponents) -> None:
        repo = self.session.get(GitHubRepo, repo_id)
        if not repo:
            return
        repo.star_strength = scores.star_strength
        repo.star_velocity_7d = scores.star_velocity_7d
        repo.star_velocity_30d = scores.star_velocity_30d
        repo.stars_per_month = scores.stars_per_month
        repo.fork_ratio = scores.fork_ratio
        repo.activity_score = scores.activity_score
        repo.maintenance_health = scores.maintenance_health
        repo.trust_score = scores.trust_score
        repo.combined_score = scores.combined_score
        repo.quality_tier = scores.quality_tier.value
        repo.activity_status = scores.activity_status.value
        repo.trending_status = scores.trending_status.value
        self.session.flush()

    # ── Queries ───────────────────────────────────────────────────────────────

    def get_by_github_id(self, github_id: int) -> GitHubRepo | None:
        return self.session.scalars(
            select(GitHubRepo).where(GitHubRepo.github_id == github_id)
        ).first()

    def get_by_full_name(self, full_name: str) -> GitHubRepo | None:
        return self.session.scalars(
            select(GitHubRepo).where(GitHubRepo.full_name == full_name)
        ).first()

    def get_all_active(self, limit: int = 10000) -> List[GitHubRepo]:
        return list(self.session.scalars(
            select(GitHubRepo).where(GitHubRepo.is_active == True).limit(limit)
        ).all())

    def get_known_github_ids(self) -> Set[int]:
        rows = self.session.execute(select(GitHubRepo.github_id)).all()
        return {row[0] for row in rows}

    def get_needs_enrichment(self, limit: int = 300) -> List[GitHubRepo]:
        """Active repos ordered stalest-first — used by the monthly enrichment DAG."""
        return list(self.session.scalars(
            select(GitHubRepo)
            .where(GitHubRepo.is_active == True)
            .order_by(GitHubRepo.last_crawled_at.asc().nulls_first())
            .limit(limit)
        ).all())

    def get_needs_reembedding(self, limit: int = 50) -> List[GitHubRepo]:
        return list(self.session.scalars(
            select(GitHubRepo)
            .where(GitHubRepo.needs_reembedding == True)
            .order_by(GitHubRepo.combined_score.desc().nulls_last())
            .limit(limit)
        ).all())

    # ── Star snapshots ────────────────────────────────────────────────────────

    def insert_star_snapshot(self, repo_id: UUID, full_name: str, star_count: int, snapshot_date: date) -> None:
        stmt = insert(RepoStarSnapshot).values(
            repo_id=repo_id,
            full_name=full_name,
            star_count=star_count,
            snapshot_date=snapshot_date,
        ).on_conflict_do_update(
            constraint="uq_repo_snapshot_date",
            set_={"star_count": star_count},
        )
        self.session.execute(stmt)

    def get_star_snapshot(self, repo_id: UUID, snapshot_date: date) -> RepoStarSnapshot | None:
        return self.session.scalars(
            select(RepoStarSnapshot)
            .where(RepoStarSnapshot.repo_id == repo_id, RepoStarSnapshot.snapshot_date == snapshot_date)
        ).first()

    # ── README chunks (Phase 2) ───────────────────────────────────────────────

    def get_repos_for_readme_chunking(self, limit: int = 200) -> List[GitHubRepo]:
        """Repos with a README that hasn't been chunked yet, highest-value first."""
        return list(self.session.scalars(
            select(GitHubRepo)
            .where(GitHubRepo.readme_processed.isnot(True), GitHubRepo.readme_raw.isnot(None))
            .order_by(GitHubRepo.combined_score.desc().nulls_last())
            .limit(limit)
        ).all())

    def replace_readme_chunks(self, repo_id: UUID, full_name: str, chunks: List[ReadmeChunk]) -> int:
        """Replace all stored chunks for a repo with a fresh set. Returns count written."""
        self.session.execute(delete(RepoReadmeChunk).where(RepoReadmeChunk.repo_id == repo_id))
        rows = [
            {
                "repo_id": repo_id,
                "full_name": full_name,
                "chunk_index": c.metadata.chunk_index,
                "text": c.text,
                # Some READMEs use a whole sentence as a heading — clamp the label
                # columns to their varchar limits (the chunk text itself is TEXT).
                "section_title": _clamp(c.metadata.section_title, 512),
                "breadcrumb": _clamp(c.metadata.breadcrumb, 1024),
                "word_count": c.metadata.word_count,
                "start_char": c.metadata.start_char,
                "end_char": c.metadata.end_char,
                "overlap_with_previous": c.metadata.overlap_with_previous,
                "overlap_with_next": c.metadata.overlap_with_next,
            }
            for c in chunks
        ]
        if rows:
            self.session.execute(insert(RepoReadmeChunk), rows)
        return len(rows)

    def get_readme_chunks(self, repo_id: UUID) -> List[RepoReadmeChunk]:
        """Fetch a repo's stored chunks, ordered by chunk_index (for Phase 3)."""
        return list(self.session.scalars(
            select(RepoReadmeChunk)
            .where(RepoReadmeChunk.repo_id == repo_id)
            .order_by(RepoReadmeChunk.chunk_index.asc())
        ).all())

    def mark_embedded(self, repo_id: UUID) -> None:
        """Clear the re-embedding flag once a repo's chunks are indexed (Phase 3)."""
        repo = self.session.get(GitHubRepo, repo_id)
        if repo is None:
            return
        repo.needs_reembedding = False
        repo.embedding_dirty_reason = None
        repo.embedding_updated_at = datetime.now(timezone.utc)

    def record_embedding_budget(self, repos_refreshed: int, tokens_used: int = 0) -> None:
        """Accumulate today's embedding usage (best-effort budget tracking)."""
        stmt = insert(EmbeddingBudget).values(
            date=date.today(), tokens_used=tokens_used, repos_refreshed=repos_refreshed
        ).on_conflict_do_update(
            index_elements=["date"],
            set_={
                "tokens_used": EmbeddingBudget.tokens_used + tokens_used,
                "repos_refreshed": EmbeddingBudget.repos_refreshed + repos_refreshed,
            },
        )
        self.session.execute(stmt)

    def mark_readme_processed(self, repo_id: UUID) -> None:
        """Flag the README as chunked and mark it dirty for Phase 3 re-embedding."""
        repo = self.session.get(GitHubRepo, repo_id)
        if repo is None:
            return
        repo.readme_processed = True
        repo.readme_process_date = datetime.now(timezone.utc)
        repo.needs_reembedding = True
        repo.embedding_dirty_reason = "readme_rechunked"

    # ── Topic crawl state ─────────────────────────────────────────────────────

    def get_topic_state(self, topic: str) -> TopicCrawlState | None:
        return self.session.scalars(
            select(TopicCrawlState).where(TopicCrawlState.topic == topic)
        ).first()

    def upsert_topic_state(
        self,
        topic: str,
        last_discovery_date: date | None = None,
        last_run_type: str | None = None,
        repos_found: int = 0,
        sweep_frequency: str | None = None,
        mark_pushed_sweep: bool = False,
        mark_threshold_sweep: bool = False,
    ) -> None:
        state = self.get_topic_state(topic)
        now = datetime.now(timezone.utc)
        if state:
            if last_discovery_date:
                state.last_discovery_date = last_discovery_date
            if last_run_type:
                state.last_run_type = last_run_type
            if mark_pushed_sweep:
                state.last_pushed_sweep = now
            if mark_threshold_sweep:
                state.last_threshold_sweep = now
            state.repos_found_last_run = repos_found
            state.last_run_at = now
            if sweep_frequency:
                state.sweep_frequency = sweep_frequency
            else:
                # Auto-tune frequency based on repos found
                if repos_found > 20:
                    state.sweep_frequency = "daily"
                elif repos_found > 5:
                    state.sweep_frequency = "weekly"
                else:
                    state.sweep_frequency = "biweekly"
        else:
            freq = sweep_frequency or "weekly"
            self.session.add(TopicCrawlState(
                topic=topic,
                last_discovery_date=last_discovery_date,
                last_pushed_sweep=now if mark_pushed_sweep else None,
                last_threshold_sweep=now if mark_threshold_sweep else None,
                last_run_at=now,
                last_run_type=last_run_type,
                repos_found_last_run=repos_found,
                sweep_frequency=freq,
            ))
        self.session.flush()
