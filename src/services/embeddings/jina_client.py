import asyncio
import logging
import random
from typing import Dict, List, Optional

import httpx
from src.schemas.embeddings.jina import JinaEmbeddingRequest, JinaEmbeddingResponse

from .rate_limiter import SlidingWindowRateLimiter

logger = logging.getLogger(__name__)

# Free-key limits from https://jina.ai/embeddings/; production values come from
# JinaSettings via the factory.
FREE_RPM = 100
FREE_TPM = 100_000

# 429 = rate limited; 5xx = transient server trouble. Anything else (401 bad
# key, 400 input too long) won't succeed on retry.
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
BACKOFF_BASE_SECONDS = 2.0
BACKOFF_MAX_SECONDS = 60.0


def estimate_tokens(text: str) -> int:
    """Conservative pre-request token estimate for Jina's XLM-RoBERTa tokenizer.

    English/code runs ~3-4 chars per token; CJK and other non-ASCII scripts are
    close to one token per character, and READMEs here are often non-English.
    Over-estimating only makes us wait slightly longer; under-estimating gets 429s.
    """
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    return int((len(text) - non_ascii) / 3) + non_ascii + 1


class JinaEmbeddingsClient:
    """Client for Jina AI embeddings API.

    Uses Jina embeddings v3 model with 1024 dimensions optimized for retrieval.
    Documentation: https://jina.ai/embeddings

    Every request goes through a sliding-window RPM/TPM limiter and is retried
    with exponential backoff on 429 / 5xx / network errors.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.jina.ai/v1",
        dimensions: int = 1024,
        rate_limiter: Optional[SlidingWindowRateLimiter] = None,
        max_tokens_per_request: int = 20_000,
        max_retries: int = 6,
    ):
        """Initialize Jina embeddings client.

        :param api_key: Jina API key
        :param base_url: API base URL
        :param rate_limiter: shared RPM/TPM limiter; defaults to free-key limits
        :param max_tokens_per_request: split batches so no request exceeds this estimate
        :param max_retries: retries for 429 / 5xx / network errors
        """
        self.api_key = api_key
        self.base_url = base_url
        # Jina v3 uses Matryoshka embeddings, so a smaller value truncates
        # near-losslessly and proportionally shrinks OpenSearch memory.
        self.dimensions = dimensions
        self.rate_limiter = rate_limiter or SlidingWindowRateLimiter(rpm=FREE_RPM, tpm=FREE_TPM)
        self.max_tokens_per_request = max_tokens_per_request
        self.max_retries = max_retries
        # Real tokens Jina billed through this client (from response `usage`).
        self.tokens_used = 0
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self.client = httpx.AsyncClient(timeout=30.0)
        logger.info("Jina embeddings client initialized")

    def _batches(self, texts: List[str], batch_size: int) -> List[List[str]]:
        """Split texts by count *and* estimated tokens per request."""
        batches: List[List[str]] = []
        current: List[str] = []
        current_tokens = 0
        for text in texts:
            tokens = estimate_tokens(text)
            if current and (len(current) >= batch_size or current_tokens + tokens > self.max_tokens_per_request):
                batches.append(current)
                current, current_tokens = [], 0
            current.append(text)
            current_tokens += tokens
        if current:
            batches.append(current)
        return batches

    @staticmethod
    def _backoff_seconds(attempt: int, response: Optional[httpx.Response]) -> float:
        # Jina doesn't document Retry-After, but honour it if it ever appears.
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    return min(float(retry_after), BACKOFF_MAX_SECONDS)
                except ValueError:
                    pass
        delay = min(BACKOFF_BASE_SECONDS * (2 ** attempt), BACKOFF_MAX_SECONDS)
        return delay * random.uniform(0.75, 1.25)

    async def _post_embeddings(self, request_data: JinaEmbeddingRequest) -> JinaEmbeddingResponse:
        """POST one embeddings request under the rate limiter, retrying transient failures."""
        estimated = sum(estimate_tokens(t) for t in request_data.input)
        attempt = 0
        while True:
            slot = await self.rate_limiter.acquire(estimated)
            response: Optional[httpx.Response] = None
            try:
                response = await self.client.post(
                    f"{self.base_url}/embeddings", headers=self.headers, json=request_data.model_dump()
                )
                response.raise_for_status()
                result = JinaEmbeddingResponse(**response.json())
                actual = self._usage_tokens(result.usage, estimated)
                self.rate_limiter.settle(slot, actual)
                self.tokens_used += actual
                return result
            except (httpx.HTTPStatusError, httpx.TransportError) as e:
                # Jina doesn't count tokens for failed requests; the request
                # itself still occupies its RPM slot.
                self.rate_limiter.settle(slot, 0)
                retryable = isinstance(e, httpx.TransportError) or e.response.status_code in RETRYABLE_STATUS
                if not retryable or attempt >= self.max_retries:
                    raise
                delay = self._backoff_seconds(attempt, response)
                attempt += 1
                logger.warning(
                    "Jina request failed (%s); retry %d/%d in %.1fs", e, attempt, self.max_retries, delay
                )
                await asyncio.sleep(delay)

    @staticmethod
    def _usage_tokens(usage: Dict[str, int], fallback: int) -> int:
        return usage.get("total_tokens") or usage.get("prompt_tokens") or fallback

    async def embed_passages(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """Embed text passages for indexing.

        :param texts: List of text passages to embed
        :param batch_size: Max number of texts per API call (also capped by max_tokens_per_request)
        :returns: List of embedding vectors
        """
        embeddings = []

        for batch in self._batches(texts, batch_size):
            request_data = JinaEmbeddingRequest(
                model="jina-embeddings-v3", task="retrieval.passage", dimensions=self.dimensions, input=batch
            )

            try:
                result = await self._post_embeddings(request_data)
                batch_embeddings = [item["embedding"] for item in result.data]
                embeddings.extend(batch_embeddings)

                logger.debug(f"Embedded batch of {len(batch)} passages")

            except httpx.HTTPError as e:
                logger.error(f"Error embedding passages: {e}")
                raise
            except Exception as e:
                logger.error(f"Unexpected error in embed_passages: {e}")
                raise

        logger.info(f"Successfully embedded {len(texts)} passages")
        return embeddings

    async def embed_query(self, query: str) -> List[float]:
        """Embed a search query.

        :param query: Query text to embed
        :returns: Embedding vector for the query
        """
        request_data = JinaEmbeddingRequest(model="jina-embeddings-v3", task="retrieval.query", dimensions=self.dimensions, input=[query])

        try:
            result = await self._post_embeddings(request_data)
            embedding = result.data[0]["embedding"]

            logger.debug(f"Embedded query: '{query[:50]}...'")
            return embedding

        except httpx.HTTPError as e:
            logger.error(f"Error embedding query: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in embed_query: {e}")
            raise

    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()
