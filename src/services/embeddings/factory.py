import os
from typing import Optional

from src.config import Settings, get_settings

from .jina_client import JinaEmbeddingsClient
from .rate_limiter import SlidingWindowRateLimiter


def _build_client(settings: Settings) -> JinaEmbeddingsClient:
    # EMBEDDINGS_BACKEND=local runs jina-embeddings-v3 on this machine (free, same vector space).
    if os.getenv("EMBEDDINGS_BACKEND", "api").lower() == "local":
        from .local_client import LocalJinaEmbeddingsClient

        return LocalJinaEmbeddingsClient(dimensions=settings.opensearch.vector_dimension)  # type: ignore[return-value]
    jina = settings.jina
    limiter = SlidingWindowRateLimiter(
        rpm=max(1, int(jina.rpm * jina.headroom)),
        tpm=max(1, int(jina.tpm * jina.headroom)),
    )
    return JinaEmbeddingsClient(
        api_key=settings.jina_api_key,
        dimensions=settings.opensearch.vector_dimension,
        rate_limiter=limiter,
        max_tokens_per_request=jina.max_tokens_per_request,
        max_retries=jina.max_retries,
    )


def make_embeddings_service(settings: Optional[Settings] = None) -> JinaEmbeddingsClient:
    """Factory function to create embeddings service.

    Creates a new client instance each time to avoid closed client issues.

    :param settings: Optional settings instance
    :returns: JinaEmbeddingsClient instance
    """
    if settings is None:
        settings = get_settings()

    return _build_client(settings)


def make_embeddings_client(settings: Optional[Settings] = None) -> JinaEmbeddingsClient:
    """Factory function to create embeddings client.

    Creates a new client instance each time to avoid closed client issues.

    :param settings: Optional settings instance
    :returns: JinaEmbeddingsClient instance
    """
    if settings is None:
        settings = get_settings()

    return _build_client(settings)
