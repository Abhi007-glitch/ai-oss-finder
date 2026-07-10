from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class GitHubOwnerRaw(BaseModel):
    login: str
    type: str = "User"  # "User" or "Organization"
    followers: int | None = None

    model_config = {"extra": "ignore"}


class GitHubLicenseRaw(BaseModel):
    key: str = ""
    name: str = ""

    model_config = {"extra": "ignore"}


class GitHubRepoRaw(BaseModel):
    """Raw response from GitHub Search or /repos/{owner}/{repo} endpoints."""
    id: int
    full_name: str
    name: str
    owner: GitHubOwnerRaw
    description: str | None = None
    homepage: str | None = None
    html_url: str = ""
    topics: list[str] = Field(default_factory=list)
    language: str | None = None
    license: GitHubLicenseRaw | None = None
    stargazers_count: int = 0
    forks_count: int = 0
    subscribers_count: int = 0
    open_issues_count: int = 0
    pushed_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    archived: bool = False
    fork: bool = False
    disabled: bool = False
    is_template: bool = False

    model_config = {"extra": "ignore"}


class RepoCreate(BaseModel):
    """Validated data ready for DB insertion."""
    github_id: int
    full_name: str
    owner: str
    name: str
    url: str
    description: str | None
    homepage: str | None
    topics: list[str]
    language: str | None
    license_key: str | None
    license_name: str | None
    current_stars: int
    forks_count: int
    subscribers_count: int
    open_issues_count: int
    pushed_at: datetime | None
    github_created_at: datetime | None
    github_updated_at: datetime | None
    is_fork: bool
    is_archived: bool
    is_template: bool
    is_org_backed: bool
    domain_tags: list[str] = Field(default_factory=list)
    commercial_equivalent: list[str] = Field(default_factory=list)
    use_case_tags: list[str] = Field(default_factory=list)
    discovery_source: str = "github_search"

    @classmethod
    def from_raw(cls, raw: GitHubRepoRaw, **extra: Any) -> "RepoCreate":
        return cls(
            github_id=raw.id,
            full_name=raw.full_name,
            owner=raw.owner.login,
            name=raw.name,
            url=raw.html_url,
            description=raw.description,
            homepage=raw.homepage,
            topics=raw.topics,
            language=raw.language,
            license_key=raw.license.key if raw.license else None,
            license_name=raw.license.name if raw.license else None,
            current_stars=raw.stargazers_count,
            forks_count=raw.forks_count,
            subscribers_count=raw.subscribers_count,
            open_issues_count=raw.open_issues_count,
            pushed_at=raw.pushed_at,
            github_created_at=raw.created_at,
            github_updated_at=raw.updated_at,
            is_fork=raw.fork,
            is_archived=raw.archived,
            is_template=raw.is_template,
            is_org_backed=(raw.owner.type == "Organization"),
            **extra,
        )


class RepoResponse(BaseModel):
    """Outward-facing repo representation."""
    id: str
    github_id: int
    full_name: str
    description: str | None
    url: str
    language: str | None
    topics: list[str]
    domain_tags: list[str]
    commercial_equivalent: list[str]
    current_stars: int
    star_strength: float | None
    star_velocity_7d: float | None
    activity_score: float | None
    trust_score: float | None
    combined_score: float | None
    quality_tier: str | None
    activity_status: str | None
    trending_status: str | None
    pushed_at: datetime | None
    github_created_at: datetime | None
