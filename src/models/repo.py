import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, BigInteger, Boolean, Column, Date, DateTime, Float, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB, UUID

from src.db.interfaces.postgresql import Base

# embedding_dirty_reason when only the LLM summaries changed: the README chunks
# are already indexed, so Phase 3 re-embeds just the summary docs.
SUMMARY_DIRTY_REASON = "summary_updated"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class GitHubRepo(Base):
    __tablename__ = "github_repos"

    # Primary key
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    github_id = Column(BigInteger, unique=True, nullable=False, index=True)

    # Identity
    full_name = Column(String(512), unique=True, nullable=False, index=True)
    owner = Column(String(255), nullable=False)
    name = Column(String(255), nullable=False)
    url = Column(String(512))
    description = Column(Text)
    homepage = Column(String(512))

    # Classification
    topics = Column(JSON, default=list)
    language = Column(String(100))
    languages_breakdown = Column(JSON, default=dict)
    license_key = Column(String(100))
    license_name = Column(String(200))
    domain_tags = Column(JSONB, default=list)
    commercial_equivalent = Column(JSON, default=list)
    use_case_tags = Column(JSON, default=list)

    # README
    readme_raw = Column(Text)
    readme_summary = Column(Text)
    readme_processed = Column(Boolean, default=False)
    readme_process_date = Column(DateTime)
    readme_sha = Column(String(40))
    # Sent as If-None-Match so an unchanged README returns 304 (no quota cost).
    readme_etag = Column(String(255))
    readme_size_bytes = Column(Integer)
    readme_check_date = Column(DateTime)
    readme_has_demo_link = Column(Boolean, default=False)
    readme_has_comparison = Column(Boolean, default=False)
    readme_detected_deps = Column(JSON, default=list)
    readme_badge_info = Column(JSON, default=dict)

    # LLM README profile, written by scripts/summarize_repos.py (synced from
    # github_repos_summarized). summary_readme_sha != readme_sha means stale.
    technical_summary = Column(Text)
    functional_summary = Column(Text)
    use_domain = Column(JSONB, default=list)
    summary_model = Column(String(100))
    summary_readme_sha = Column(String(40))
    summary_generated_at = Column(DateTime)

    # Popularity
    current_stars = Column(Integer, default=0)
    stars_at_7d_ago = Column(Integer)
    stars_at_30d_ago = Column(Integer)
    forks_count = Column(Integer, default=0)
    subscribers_count = Column(Integer, default=0)
    open_issues_count = Column(Integer, default=0)

    # Scores (populated by score_updater DAG)
    star_strength = Column(Float)
    star_velocity_7d = Column(Float)
    star_velocity_30d = Column(Float)
    stars_per_month = Column(Float)
    fork_ratio = Column(Float)
    activity_score = Column(Float)
    maintenance_health = Column(Float)
    trust_score = Column(Float)
    combined_score = Column(Float)

    # Status labels
    pushed_at = Column(DateTime)
    activity_status = Column(String(30))
    quality_tier = Column(String(20))
    trending_status = Column(String(20))

    # Contributor / release / issue enrichment
    contributors_count = Column(Integer)
    is_org_backed = Column(Boolean, default=False)
    is_org_verified = Column(Boolean, default=False)
    release_count = Column(Integer, default=0)
    latest_release_tag = Column(String(100))
    latest_release_date = Column(DateTime)
    has_ci = Column(Boolean, default=False)
    total_issues = Column(Integer, default=0)
    closed_issues = Column(Integer, default=0)
    issue_resolution_rate = Column(Float)

    # Filtering
    is_fork = Column(Boolean, default=False)
    is_archived = Column(Boolean, default=False)
    is_template = Column(Boolean, default=False)
    is_active = Column(Boolean, default=True)

    # Embedding freshness
    content_hash = Column(String(64))
    readme_hash = Column(String(64))
    needs_reembedding = Column(Boolean, default=False)
    embedding_dirty_reason = Column(String(100))
    embedding_updated_at = Column(DateTime)

    # Housekeeping
    discovery_source = Column(String(50), default="github_search")
    last_crawled_at = Column(DateTime)
    # pushed_at as of the last enrichment. A repo whose pushed_at hasn't advanced
    # past this can't have new releases/issues/CI/README, so enrichment skips it.
    last_enriched_push_at = Column(DateTime)
    github_created_at = Column(DateTime)
    github_updated_at = Column(DateTime)
    created_at = Column(DateTime, default=_now)
    updated_at = Column(DateTime, default=_now, onupdate=_now)

    __table_args__ = (
        Index("ix_github_repos_domain_tags", "domain_tags", postgresql_using="gin"),
        Index("ix_github_repos_use_domain", "use_domain", postgresql_using="gin"),
    )


class RepoStarSnapshot(Base):
    __tablename__ = "repo_star_snapshots"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    repo_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    full_name = Column(String(512), nullable=False)
    star_count = Column(Integer, nullable=False)
    snapshot_date = Column(Date, nullable=False)
    created_at = Column(DateTime, default=_now)

    __table_args__ = (UniqueConstraint("repo_id", "snapshot_date", name="uq_repo_snapshot_date"),)


class TopicCrawlState(Base):
    __tablename__ = "topic_crawl_state"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    topic = Column(String(100), unique=True, nullable=False)
    last_discovery_date = Column(Date)
    last_pushed_sweep = Column(DateTime)
    last_threshold_sweep = Column(DateTime)
    last_run_at = Column(DateTime)
    last_run_type = Column(String(20))
    repos_found_last_run = Column(Integer, default=0)
    sweep_frequency = Column(String(10), default="weekly")
    created_at = Column(DateTime, default=_now)
    updated_at = Column(DateTime, default=_now, onupdate=_now)


class EmbeddingBudget(Base):
    __tablename__ = "embedding_budget"

    date = Column(Date, primary_key=True)
    tokens_used = Column(Integer, default=0)
    repos_refreshed = Column(Integer, default=0)


class RepoReadmeChunk(Base):
    """Section-aware README chunks produced by the Phase 2 chunking DAG.

    One row per chunk; replaced wholesale when a repo's README is re-chunked.
    Phase 3 embeds these (repos are flagged needs_reembedding on (re)chunk).
    """

    __tablename__ = "repo_readme_chunks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    repo_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    full_name = Column(String(512), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    text = Column(Text, nullable=False)
    section_title = Column(String(512))
    breadcrumb = Column(String(1024))
    word_count = Column(Integer)
    start_char = Column(Integer)
    end_char = Column(Integer)
    overlap_with_previous = Column(Integer, default=0)
    overlap_with_next = Column(Integer, default=0)
    created_at = Column(DateTime, default=_now)

    __table_args__ = (UniqueConstraint("repo_id", "chunk_index", name="uq_repo_chunk_index"),)
