import math
from datetime import datetime, timezone

from src.config import ScoringSettings
from src.schemas.scoring.models import ActivityStatus, QualityTier, ScoreComponents, TrendingStatus


class CombinedScorer:
    def __init__(self, settings: ScoringSettings):
        self.settings = settings

    # ── Individual score components ──────────────────────────────────────────

    @staticmethod
    def compute_star_strength(stars: int) -> float:
        return math.log10(max(stars, 1))

    @staticmethod
    def compute_star_velocity(stars_now: int, stars_ago: int | None) -> float | None:
        if stars_ago is None:
            return None
        return min((stars_now - stars_ago) / max(stars_ago, 1) * 100, 100.0)

    @staticmethod
    def compute_stars_per_month(stars: int, created_at: datetime | None) -> float:
        if not created_at:
            return 0.0
        created_at_aware = created_at if created_at.tzinfo else created_at.replace(tzinfo=timezone.utc)
        months_alive = max((datetime.now(timezone.utc) - created_at_aware).days / 30, 1)
        return stars / months_alive

    @staticmethod
    def compute_fork_ratio(forks: int, stars: int) -> float:
        return forks / max(stars, 1)

    @staticmethod
    def compute_activity_score(pushed_at: datetime | None) -> float:
        if not pushed_at:
            return 0.0
        pushed_at_aware = pushed_at if pushed_at.tzinfo else pushed_at.replace(tzinfo=timezone.utc)
        days = (datetime.now(timezone.utc) - pushed_at_aware).days
        if days <= 7:
            return 100.0
        if days <= 30:
            return 80.0
        if days <= 90:
            return 50.0
        if days <= 180:
            return 25.0
        if days <= 365:
            return 10.0
        return 0.0

    @staticmethod
    def compute_maintenance_health(
        issue_resolution_rate: float,
        contributors_count: int | None,
        release_count: int,
        has_ci: bool,
    ) -> float:
        contributor_score = min((contributors_count or 0) / 20, 1.0)
        release_score = min(release_count / 10, 1.0)
        ci_bonus = 1.0 if has_ci else 0.6
        return (
            issue_resolution_rate * 30
            + contributor_score * 25
            + release_score * 25
            + ci_bonus * 20
        )

    @staticmethod
    def compute_trust_score(
        is_org_backed: bool,
        is_org_verified: bool,
        license_key: str | None,
        latest_release_tag: str | None,
        homepage: str | None,
    ) -> float:
        org_backing = 30 if is_org_backed else 0
        verified_org = 20 if is_org_verified else 0
        permissive = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause"}
        copyleft = {"gpl-3.0", "lgpl-3.0", "agpl-3.0"}
        lk = (license_key or "").lower()
        license_score = 25 if lk in permissive else 15 if lk in copyleft else 5 if lk else 0
        major_version = 15 if latest_release_tag and any(
            latest_release_tag.startswith(f"v{i}") or latest_release_tag.startswith(str(i))
            for i in range(1, 100)
        ) else 0
        has_homepage = 10 if homepage else 0
        return float(org_backing + verified_org + license_score + major_version + has_homepage)

    def compute_combined_score(
        self,
        star_strength: float,
        star_velocity_7d: float | None,
        semantic_sim_0to100: float,
        activity_score: float,
        trust_score: float,
    ) -> float:
        s = self.settings
        velocity = star_velocity_7d if star_velocity_7d is not None else 0.0
        return (
            star_strength * s.weight_star_strength
            + velocity * s.weight_star_velocity
            + semantic_sim_0to100 * s.weight_semantic
            + (activity_score / 100) * 6 * s.weight_activity
            + (trust_score / 100) * 6 * s.weight_trust
        )

    # ── Derived labels ────────────────────────────────────────────────────────

    @staticmethod
    def derive_activity_status(pushed_at: datetime | None) -> ActivityStatus:
        if not pushed_at:
            return ActivityStatus.ABANDONED
        pushed_at_aware = pushed_at if pushed_at.tzinfo else pushed_at.replace(tzinfo=timezone.utc)
        days = (datetime.now(timezone.utc) - pushed_at_aware).days
        if days <= 7:
            return ActivityStatus.ACTIVELY_DEVELOPED
        if days <= 30:
            return ActivityStatus.MAINTAINED
        if days <= 180:
            return ActivityStatus.OCCASIONAL
        if days <= 365:
            return ActivityStatus.DORMANT
        return ActivityStatus.ABANDONED

    @staticmethod
    def derive_trending_status(star_velocity_7d: float | None) -> TrendingStatus:
        if star_velocity_7d is None:
            return TrendingStatus.CALCULATING
        if star_velocity_7d > 50:
            return TrendingStatus.RAPIDLY_TRENDING
        if star_velocity_7d > 20:
            return TrendingStatus.TRENDING
        if star_velocity_7d > 5:
            return TrendingStatus.GROWING
        return TrendingStatus.STABLE

    @staticmethod
    def derive_quality_tier(
        trust_score: float,
        maintenance_health: float,
        stars: int,
        activity_score: float,
        is_archived: bool,
    ) -> QualityTier:
        if is_archived:
            return QualityTier.ARCHIVED
        if trust_score > 70 and maintenance_health > 70 and stars > 1000:
            return QualityTier.ENTERPRISE
        if trust_score > 50 and maintenance_health > 50:
            return QualityTier.STABLE
        if activity_score > 50:
            return QualityTier.ACTIVE
        return QualityTier.EXPERIMENTAL

    # ── Full score computation ────────────────────────────────────────────────

    def score_repo(
        self,
        stars: int,
        stars_7d_ago: int | None,
        stars_30d_ago: int | None,
        forks: int,
        pushed_at: datetime | None,
        created_at: datetime | None,
        is_org_backed: bool,
        is_org_verified: bool,
        license_key: str | None,
        latest_release_tag: str | None,
        homepage: str | None,
        issue_resolution_rate: float,
        contributors_count: int | None,
        release_count: int,
        has_ci: bool,
        is_archived: bool,
    ) -> ScoreComponents:
        star_strength = self.compute_star_strength(stars)
        vel_7d = self.compute_star_velocity(stars, stars_7d_ago)
        vel_30d = self.compute_star_velocity(stars, stars_30d_ago)
        activity = self.compute_activity_score(pushed_at)
        trust = self.compute_trust_score(is_org_backed, is_org_verified, license_key, latest_release_tag, homepage)
        maintenance = self.compute_maintenance_health(issue_resolution_rate, contributors_count, release_count, has_ci)
        combined = self.compute_combined_score(star_strength, vel_7d, 0.0, activity, trust)
        return ScoreComponents(
            star_strength=star_strength,
            star_velocity_7d=vel_7d,
            star_velocity_30d=vel_30d,
            stars_per_month=self.compute_stars_per_month(stars, created_at),
            fork_ratio=self.compute_fork_ratio(forks, stars),
            activity_score=activity,
            maintenance_health=maintenance,
            trust_score=trust,
            combined_score=combined,
            quality_tier=self.derive_quality_tier(trust, maintenance, stars, activity, is_archived),
            activity_status=self.derive_activity_status(pushed_at),
            trending_status=self.derive_trending_status(vel_7d),
        )
