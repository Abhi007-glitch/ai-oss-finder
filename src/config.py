from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"


class BaseConfigSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        extra="ignore",
        frozen=True,
        env_nested_delimiter="__",
        case_sensitive=False,
    )


class GitHubSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="GITHUB__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    token: str = ""
    base_url: str = "https://api.github.com"
    min_stars_threshold: int = 1000
    max_results_per_search: int = 100
    rate_limit_delay: float = 1.0
    threshold_multiplier: int = 5
    timeout_seconds: int = 30
    # Max repos enriched per monthly enrichment run (rate-limit budget guard)
    enrichment_batch_limit: int = 300

    # Topics to search — covers all major AI domains
    ai_search_topics: list[str] = Field(
        default=[
            "llm", "large-language-model", "gpt", "llama", "chatbot",
            "agent", "autonomous-agent", "ai-agent", "multi-agent",
            "rag", "retrieval-augmented-generation",
            "stable-diffusion", "image-generation", "text-to-image",
            "text-to-speech", "speech-recognition",
            "code-assistant", "code-completion", "code-generation",
            "vector-database", "vector-search",
            "fine-tuning", "lora", "model-training",
            "ai-automation", "workflow-automation",
            "computer-vision", "object-detection",
        ]
    )

    # Topics swept daily; others weekly
    fast_topics: list[str] = Field(
        default=["llm", "agent", "rag", "code-assistant", "ai-agent"]
    )


class ScoringSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="SCORING__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    weight_star_strength: float = 0.30
    weight_star_velocity: float = 0.25
    weight_semantic: float = 0.25
    weight_activity: float = 0.10
    weight_trust: float = 0.10
    velocity_cap: float = 100.0
    candidate_multiplier: int = 3


class OpenSearchSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="OPENSEARCH__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    host: str = "http://localhost:9200"
    index_name: str = "ai-oss-repos"
    chunk_index_suffix: str = "chunks"  # hybrid index: {index_name}-{suffix}

    vector_dimension: int = 1024  # Jina v3 embeddings dimension
    vector_space_type: str = "cosinesimil"
    rrf_pipeline_name: str = "hybrid-rrf-pipeline"


class Settings(BaseConfigSettings):
    app_version: str = "0.1.0"
    debug: bool = True
    environment: Literal["development", "staging", "production"] = "development"
    service_name: str = "oss-finder-api"

    postgres_database_url: str = "postgresql+psycopg2://oss_user:oss_password@localhost:5432/oss_db"
    postgres_echo_sql: bool = False
    postgres_pool_size: int = 20
    postgres_max_overflow: int = 0

    jina_api_key: str = ""

    github: GitHubSettings = Field(default_factory=GitHubSettings)
    scoring: ScoringSettings = Field(default_factory=ScoringSettings)
    opensearch: OpenSearchSettings = Field(default_factory=OpenSearchSettings)

    @field_validator("postgres_database_url")
    @classmethod
    def validate_database_url(cls, v: str) -> str:
        if not (v.startswith("postgresql://") or v.startswith("postgresql+psycopg2://")):
            raise ValueError("Database URL must start with 'postgresql://' or 'postgresql+psycopg2://'")
        return v


def get_settings() -> Settings:
    return Settings()
