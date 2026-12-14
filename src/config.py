from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator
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
    # GitHub Search API hard-caps any single query at 1000 results (10 pages x
    # 100/page) — this was previously defaulted to 100, which silently
    # truncated topic sweeps (see _run_topic_sweep's `truncated` return value).
    max_results_per_search: int = 1000
    # Per-pool pacing. GitHub's three pools have wildly different limits, so one
    # shared delay either throttles REST needlessly or overruns Search's 30/min
    # cap. Delays pace the steady state; _RateLimitGuard handles the hard stop.
    search_delay: float = 2.2      # Search: 30 req/min -> ~27/min with headroom
    rest_delay: float = 0.75       # Core REST: 5,000 req/hr
    graphql_delay: float = 0.75    # GraphQL: 5,000 points/hr
    threshold_multiplier: int = 5
    timeout_seconds: int = 30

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

    # Vector width is a DATA-FORMAT decision, deliberately NOT part of the
    # capacity profile: a knn_vector dimension is fixed at index creation, so
    # varying it per profile would turn a profile switch into a destructive
    # reindex + full re-embed. Changing this value at all requires a reindex.
    vector_dimension: int = 1024  # Jina v3 native width
    vector_space_type: str = "cosinesimil"
    rrf_pipeline_name: str = "hybrid-rrf-pipeline"


class JinaSettings(BaseConfigSettings):
    """Jina embeddings API rate limits (the key itself is JINA_API_KEY).

    Defaults are the free-key limits from https://jina.ai/embeddings/
    (100 RPM / 100K TPM over a rolling 60s window). Rate limits belong to the
    key's plan, not to our capacity profile, so they are set here, e.g. for a
    paid key: JINA__RPM=500, JINA__TPM=2000000.
    """

    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="JINA__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    rpm: int = 100
    tpm: int = 100_000
    # Fraction of the published limits we actually use. Our token count is an
    # estimate until Jina reports real usage, so leave room for the error.
    headroom: float = 0.8
    # Largest single request we send (estimated tokens), so one big repo is
    # split into several requests instead of one that eats the whole window.
    max_tokens_per_request: int = 20_000
    # Retries for 429 / 5xx / network errors, with exponential backoff.
    max_retries: int = 6


class LLMSettings(BaseConfigSettings):
    """Answer-generation LLM.

    provider=groq (default): Groq API, key in GROQ_API_KEY; uses model/max_tokens/
      reasoning_effort/temperature/timeout below.
    provider=claude_code: Claude via the Claude Agent SDK on a Pro/Max plan (no API
      key; host login, or CLAUDE_CODE_OAUTH_TOKEN in docker); uses the claude_* fields.
    """

    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="LLM__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    provider: Literal["groq", "claude_code"] = "groq"

    # ── provider=claude_code ──
    # Alias (sonnet | opus | haiku) or a full model ID.
    claude_model: str = "sonnet"
    claude_effort: Literal["low", "medium", "high"] = "medium"
    # Covers CLI start-up + thinking + answer.
    claude_timeout: float = 180.0
    # Parallel CLI subprocesses; all draw on one plan's usage limits.
    claude_max_concurrency: int = Field(default=2, ge=1)

    # ── provider=groq ──

    # Production model with strict JSON-schema output, available on the free plan.
    # openai/gpt-oss-20b is the lighter drop-in if free-tier token limits bite.
    model: str = "openai/gpt-oss-120b"
    # Covers reasoning + answer tokens. Note free-tier TPM counts output too.
    max_tokens: int = 4000
    # low | medium | high. Answering from a few retrieved repos is routine work,
    # and low keeps tokens (and free-tier TPM usage) down.
    reasoning_effort: Literal["low", "medium", "high"] = "low"
    # Groq recommends 0.5-0.7 for reasoning models; low end for grounded answers.
    temperature: float = Field(default=0.5, ge=0.0, le=2.0)
    timeout: float = 60.0


class RAGSettings(BaseConfigSettings):
    """Query-time retrieval and ranking knobs."""

    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="RAG__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    # Chunk hits fetched from OpenSearch before grouping them into repos.
    candidate_chunks: int = 100
    # Repos handed to the LLM by /ask.
    top_repos: int = 5
    # Evidence chunks kept per repo (shown in /search, sent to the LLM in /ask).
    chunks_per_repo: int = 3
    # α in final = α·relevance + (1−α)·quality, both normalized over the candidates.
    relevance_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    # Multiplier on hit scores by doc_type before computing repo relevance, so
    # summary matches outrank single README-section matches. Unlisted types = 1.0.
    # Env override is JSON, e.g. RAG__DOC_TYPE_WEIGHTS='{"functional_summary": 2.0}'.
    doc_type_weights: dict[str, float] = Field(
        default_factory=lambda: {"functional_summary": 1.5, "technical_summary": 1.25}
    )
    # Prompt size caps per repo for /ask (see llm.prompts.ContextBudget): both
    # summaries are kept but shortened; README excerpts are cut hardest.
    llm_summary_chars: int = 900
    llm_excerpts_per_repo: int = 1
    llm_excerpt_chars: int = 400


class CapacityProfile(str, Enum):
    """How much throughput (and spend) the deployment is willing to sustain."""

    FREE = "free"          # stays inside free tiers and a laptop-sized OpenSearch
    STANDARD = "standard"  # modest paid usage
    SCALE = "scale"        # large paid usage


# Each profile is a *complete, coherent* constraint set — the knobs are
# interdependent (embedding throughput drives index size drives RAM), so they
# move together. Any individual knob can still be overridden by its own env var
# (e.g. CAPACITY__EMBED_BATCH_LIMIT=500), which wins over the profile.
CAPACITY_PROFILES: dict[str, dict[str, Any]] = {
    CapacityProfile.FREE.value: {
        "enrichment_batch_limit": 300,
        "chunk_batch_limit": 200,
        "embed_batch_limit": 50,
        # Hard stop so a free embedding tier can never be overrun. Set this to
        # your provider's actual monthly allowance, minus a safety margin.
        "embedding_monthly_token_budget": 900_000,
        # Soft cap protecting a small OpenSearch (~4.6KB/chunk resident).
        "max_indexed_chunks": 150_000,
        "snapshot_repo_limit": 25_000,
        "max_concurrent": 5,
    },
    CapacityProfile.STANDARD.value: {
        "enrichment_batch_limit": 2_000,
        "chunk_batch_limit": 2_000,
        "embed_batch_limit": 300,
        "embedding_monthly_token_budget": 50_000_000,
        "max_indexed_chunks": 2_000_000,
        "snapshot_repo_limit": 100_000,
        "max_concurrent": 10,
    },
    CapacityProfile.SCALE.value: {
        "enrichment_batch_limit": 10_000,
        "chunk_batch_limit": 10_000,
        "embed_batch_limit": 2_000,
        "embedding_monthly_token_budget": 0,  # 0 = unlimited
        "max_indexed_chunks": 0,              # 0 = unlimited
        "snapshot_repo_limit": 1_000_000,
        "max_concurrent": 20,
    },
}


class CapacitySettings(BaseConfigSettings):
    """Throughput/spend constraints, selected as a profile.

    Switch the whole deployment with one env var::

        CAPACITY__PROFILE=free       # default — no paid usage
        CAPACITY__PROFILE=standard
        CAPACITY__PROFILE=scale

    Every field below defaults to ``None`` meaning "inherit from the profile";
    after validation they are always populated. Setting a field's env var
    overrides just that knob, leaving the rest of the profile intact.
    """

    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        env_prefix="CAPACITY__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    profile: CapacityProfile = CapacityProfile.FREE

    enrichment_batch_limit: int | None = None
    chunk_batch_limit: int | None = None
    embed_batch_limit: int | None = None
    embedding_monthly_token_budget: int | None = None
    max_indexed_chunks: int | None = None
    snapshot_repo_limit: int | None = None
    max_concurrent: int | None = None

    @model_validator(mode="before")
    @classmethod
    def _inherit_from_profile(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        # Env keys arrive case-insensitively; normalise before reading `profile`.
        lowered = {str(k).lower(): v for k, v in data.items()}
        raw = lowered.get("profile") or CapacityProfile.FREE.value
        name = getattr(raw, "value", str(raw)).lower()
        defaults = CAPACITY_PROFILES.get(name, CAPACITY_PROFILES[CapacityProfile.FREE.value])
        for key, value in defaults.items():
            if lowered.get(key) is None:
                data[key] = value
        return data

    @property
    def unlimited_tokens(self) -> bool:
        return not self.embedding_monthly_token_budget

    @property
    def unlimited_chunks(self) -> bool:
        return not self.max_indexed_chunks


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
    groq_api_key: str = ""

    github: GitHubSettings = Field(default_factory=GitHubSettings)
    scoring: ScoringSettings = Field(default_factory=ScoringSettings)
    opensearch: OpenSearchSettings = Field(default_factory=OpenSearchSettings)
    jina: JinaSettings = Field(default_factory=JinaSettings)
    capacity: CapacitySettings = Field(default_factory=CapacitySettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    rag: RAGSettings = Field(default_factory=RAGSettings)

    @field_validator("postgres_database_url")
    @classmethod
    def validate_database_url(cls, v: str) -> str:
        if not (v.startswith("postgresql://") or v.startswith("postgresql+psycopg2://")):
            raise ValueError("Database URL must start with 'postgresql://' or 'postgresql+psycopg2://'")
        return v


def get_settings() -> Settings:
    return Settings()
