"""Local (GPU/CPU) drop-in for JinaEmbeddingsClient.

Runs the open-weights ``jinaai/jina-embeddings-v3`` on this machine, so it
produces vectors in the same space as the Jina API (same model, same task
adapters, same Matryoshka truncation) at zero API cost.

Weights are CC BY-NC: fine for personal/research use, check before commercial use.
"""

import asyncio
import logging
from typing import List

logger = logging.getLogger(__name__)

MODEL_NAME = "jinaai/jina-embeddings-v3"
# Texts longer than this (tokens) are embedded alone to stay within VRAM.
LONG_TEXT_TOKENS = 2048


class LocalJinaEmbeddingsClient:
    """Same public surface as JinaEmbeddingsClient (embed_passages / embed_query / tokens_used / close)."""

    # Lets callers skip API budget accounting for free local inference.
    is_local = True

    def __init__(self, dimensions: int = 1024, device: str | None = None, batch_size: int = 16):
        # Imported lazily so API-only deployments (e.g. the Airflow image) don't need torch.
        import torch
        from sentence_transformers import SentenceTransformer

        self.dimensions = dimensions
        self.batch_size = batch_size
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(MODEL_NAME, trust_remote_code=True, device=device)
        if device == "cuda":
            self.model.half()
        # Local inference is free; kept so callers that bill a budget see 0.
        self.tokens_used = 0
        logger.info("Local Jina v3 embeddings loaded on %s (dim=%d)", device, dimensions)

    def _encode_batch(self, texts: List[str], task: str, batch_size: int) -> List[List[float]]:
        vectors = self.model.encode(
            texts,
            task=task,
            truncate_dim=self.dimensions,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def _encode(self, texts: List[str], task: str) -> List[List[float]]:
        # Attention memory grows with batch × seq_len², and without flash-attn a
        # batch of several ~8K-token chunks exceeds a 12 GB GPU. A CUDA OOM also
        # poisons the context for the rest of the process, so it can't be retried;
        # avoid it up front: long texts go one at a time, short ones batched.
        lengths = [len(ids) for ids in self.model.tokenizer(texts, add_special_tokens=False)["input_ids"]]
        long_idx = [i for i, n in enumerate(lengths) if n > LONG_TEXT_TOKENS]
        short_idx = [i for i, n in enumerate(lengths) if n <= LONG_TEXT_TOKENS]
        out: List[List[float]] = [[] for _ in texts]
        if short_idx:
            for i, v in zip(short_idx, self._encode_batch([texts[i] for i in short_idx], task, self.batch_size)):
                out[i] = v
        for i in long_idx:
            out[i] = self._encode_batch([texts[i]], task, 1)[0]
        return out

    async def embed_passages(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._encode, texts, "retrieval.passage")

    async def embed_query(self, query: str) -> List[float]:
        return (await asyncio.to_thread(self._encode, [query], "retrieval.query"))[0]

    async def close(self) -> None:
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
