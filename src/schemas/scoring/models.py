from enum import Enum

from pydantic import BaseModel


class QualityTier(str, Enum):
    ENTERPRISE = "enterprise"      # trust > 70 AND maintenance > 70 AND stars > 1000
    STABLE = "stable"              # trust > 50 AND maintenance > 50
    ACTIVE = "active"              # activity_score > 50
    EXPERIMENTAL = "experimental"  # activity_score > 0
    ARCHIVED = "archived"          # archived == true


class ActivityStatus(str, Enum):
    ACTIVELY_DEVELOPED = "actively_developed"  # pushed_at < 7 days
    MAINTAINED = "maintained"                  # pushed_at < 30 days
    OCCASIONAL = "occasional"                  # pushed_at < 6 months
    DORMANT = "dormant"                        # pushed_at < 1 year
    ABANDONED = "abandoned"                    # pushed_at >= 1 year


class TrendingStatus(str, Enum):
    RAPIDLY_TRENDING = "rapidly_trending"  # star_velocity_7d > 50
    TRENDING = "trending"                  # star_velocity_7d > 20
    GROWING = "growing"                    # star_velocity_7d > 5
    STABLE = "stable"                      # star_velocity_7d <= 5
    CALCULATING = "calculating"            # < 7 days of snapshot data


class ScoreComponents(BaseModel):
    star_strength: float = 0.0
    star_velocity_7d: float | None = None
    star_velocity_30d: float | None = None
    stars_per_month: float = 0.0
    fork_ratio: float = 0.0
    activity_score: float = 0.0
    maintenance_health: float = 0.0
    trust_score: float = 0.0
    combined_score: float = 0.0
    quality_tier: QualityTier = QualityTier.EXPERIMENTAL
    activity_status: ActivityStatus = ActivityStatus.DORMANT
    trending_status: TrendingStatus = TrendingStatus.CALCULATING
