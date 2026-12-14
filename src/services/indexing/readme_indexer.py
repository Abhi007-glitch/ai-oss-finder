"""Phase 3 — embed README chunks (and LLM summaries) and index them into OpenSearch.

Per repo: embed the chunk texts plus the technical/functional summaries via Jina,
build one OpenSearch document per chunk and per summary (told apart by
`doc_type`) with denormalized repo metadata, then replace the repo's existing
docs with the fresh set.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.opensearch.client import OpenSearchClient
from src.services.opensearch.index_config import (
    DOC_TYPE_FUNCTIONAL_SUMMARY,
    DOC_TYPE_README_CHUNK,
    DOC_TYPE_TECHNICAL_SUMMARY,
    SUMMARY_DOC_TYPES,
)

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "jina-embeddings-v3"
SUMMARY_TITLES = {
    DOC_TYPE_TECHNICAL_SUMMARY: "Technical summary",
    DOC_TYPE_FUNCTIONAL_SUMMARY: "Functional summary",
}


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

    async def index_repo(
        self,
        repo_meta: Dict[str, Any],
        chunks: List[Dict[str, Any]],
        summaries: Optional[Dict[str, Optional[str]]] = None,
        summaries_only: bool = False,
    ) -> Dict[str, int]:
        """Embed and index one repo's docs. Returns per-repo stats.

        :param repo_meta: repo_id, full_name + denormalized metadata fields.
        :param chunks: dicts with chunk_index, text, section_title, breadcrumb, word_count.
        :param summaries: {doc_type: text} for the LLM summaries (technical/functional);
            each non-empty one is embedded as its own document.
        :param summaries_only: the repo's README chunks are already indexed and
            unchanged — replace only its summary docs and refresh plain metadata
            (use_domain) on the chunk docs, without re-embedding the chunks.
        """
        repo_id = str(repo_meta["repo_id"])
        entries = [] if summaries_only else [dict(c, doc_type=DOC_TYPE_README_CHUNK) for c in chunks]
        entries += self._summary_entries(repo_meta, summaries or {})

        if summaries_only:
            # Chunk docs keep their embeddings; only their plain fields change.
            self.opensearch_client.update_repo_fields(repo_id, {"use_domain": repo_meta.get("use_domain") or []})

        if not entries:
            if not summaries_only:
                # No chunks (e.g. empty README) — clear any stale docs, nothing to add.
                self.opensearch_client.delete_repo_chunks(repo_id)
            return {"chunks_indexed": 0, "embeddings_generated": 0, "errors": 0}

        texts = [e["text"] for e in entries]
        embeddings = await self.embeddings_client.embed_passages(texts, batch_size=self.embed_batch_size)
        if len(embeddings) != len(entries):
            logger.error(
                "Embedding count mismatch for %s: %d != %d", repo_meta.get("full_name"), len(embeddings), len(entries)
            )
            return {"chunks_indexed": 0, "embeddings_generated": len(embeddings), "errors": 1}

        indexed_at = datetime.now(timezone.utc).isoformat()
        docs = [
            {
                "repo_id": repo_id,
                "full_name": repo_meta.get("full_name"),
                "doc_type": e["doc_type"],
                "chunk_index": e["chunk_index"],
                "chunk_text": e["text"],
                "section_title": e.get("section_title"),
                "breadcrumb": e.get("breadcrumb"),
                "word_count": e.get("word_count"),
                "embedding": emb,
                "embedding_model": EMBEDDING_MODEL,
                "description": repo_meta.get("description"),
                "domain_tags": repo_meta.get("domain_tags") or [],
                "use_domain": repo_meta.get("use_domain") or [],
                "language": repo_meta.get("language"),
                "quality_tier": repo_meta.get("quality_tier"),
                "combined_score": repo_meta.get("combined_score"),
                "current_stars": repo_meta.get("current_stars"),
                "indexed_at": indexed_at,
            }
            for e, emb in zip(entries, embeddings)
        ]

        # Replace this repo's existing docs (only its summary docs when the
        # chunks are untouched), then index the fresh set.
        if summaries_only:
            self.opensearch_client.delete_repo_chunks(repo_id, doc_types=SUMMARY_DOC_TYPES)
        else:
            self.opensearch_client.delete_repo_chunks(repo_id)
        result = self.opensearch_client.bulk_index_chunks(docs)
        return {
            "chunks_indexed": result["success"],
            "embeddings_generated": len(embeddings),
            "errors": result["failed"],
        }

    @staticmethod
    def _summary_entries(repo_meta: Dict[str, Any], summaries: Dict[str, Optional[str]]) -> List[Dict[str, Any]]:
        entries = []
        for doc_type in SUMMARY_DOC_TYPES:
            text = (summaries.get(doc_type) or "").strip()
            if not text:
                continue
            title = SUMMARY_TITLES[doc_type]
            entries.append({
                "doc_type": doc_type,
                "chunk_index": None,  # not part of the README's chunk sequence
                "text": text,
                "section_title": title,
                "breadcrumb": f"{repo_meta.get('full_name')} > {title}",
                "word_count": len(text.split()),
            })
        return entries
