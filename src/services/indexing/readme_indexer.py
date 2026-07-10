"""Phase 3 — embed README chunks and index them into OpenSearch.

Per repo: embed the (breadcrumb-prefixed) chunk texts via Jina, build one
OpenSearch document per chunk with denormalized repo metadata, then replace the
repo's existing docs with the fresh set.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.opensearch.client import OpenSearchClient

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "jina-embeddings-v3"


class ReadmeIndexingService:
    def __init__(
        self,
        embeddings_client: JinaEmbeddingsClient,
        opensearch_client: OpenSearchClient,
        embed_batch_size: int = 50,
    ):
        self.embeddings_client = embeddings_client
        self.opensearch_client = opensearch_client
        self.embed_batch_size = embed_batch_size

    async def index_repo(self, repo_meta: Dict[str, Any], chunks: List[Dict[str, Any]]) -> Dict[str, int]:
        """Embed and index one repo's chunks. Returns per-repo stats.

        :param repo_meta: repo_id, full_name + denormalized metadata fields.
        :param chunks: dicts with chunk_index, text, section_title, breadcrumb, word_count.
        """
        repo_id = str(repo_meta["repo_id"])

        if not chunks:
            # No chunks (e.g. empty README) — clear any stale docs, nothing to add.
            self.opensearch_client.delete_repo_chunks(repo_id)
            return {"chunks_indexed": 0, "embeddings_generated": 0, "errors": 0}

        texts = [c["text"] for c in chunks]
        embeddings = await self.embeddings_client.embed_passages(texts, batch_size=self.embed_batch_size)
        if len(embeddings) != len(chunks):
            logger.error(
                "Embedding count mismatch for %s: %d != %d", repo_meta.get("full_name"), len(embeddings), len(chunks)
            )
            return {"chunks_indexed": 0, "embeddings_generated": len(embeddings), "errors": 1}

        indexed_at = datetime.now(timezone.utc).isoformat()
        docs = [
            {
                "repo_id": repo_id,
                "full_name": repo_meta.get("full_name"),
                "chunk_index": c["chunk_index"],
                "chunk_text": c["text"],
                "section_title": c.get("section_title"),
                "breadcrumb": c.get("breadcrumb"),
                "word_count": c.get("word_count"),
                "embedding": emb,
                "embedding_model": EMBEDDING_MODEL,
                "description": repo_meta.get("description"),
                "domain_tags": repo_meta.get("domain_tags") or [],
                "language": repo_meta.get("language"),
                "quality_tier": repo_meta.get("quality_tier"),
                "combined_score": repo_meta.get("combined_score"),
                "current_stars": repo_meta.get("current_stars"),
                "indexed_at": indexed_at,
            }
            for c, emb in zip(chunks, embeddings)
        ]

        # Replace existing docs for this repo, then index the fresh set.
        self.opensearch_client.delete_repo_chunks(repo_id)
        result = self.opensearch_client.bulk_index_chunks(docs)
        return {
            "chunks_indexed": result["success"],
            "embeddings_generated": len(embeddings),
            "errors": result["failed"],
        }
