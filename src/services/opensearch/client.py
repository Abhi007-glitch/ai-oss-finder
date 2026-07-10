"""OpenSearch client for indexing repo README chunks (Phase 3).

Scope is the indexing pipeline: index/pipeline setup, bulk indexing, and
per-repo deletion. Hybrid-search query methods are intentionally out of scope
for now (Phase 3 = indexing only).
"""

import logging
from typing import Any, Dict, List

from opensearchpy import OpenSearch, helpers

from src.config import Settings

from .index_config import HYBRID_RRF_PIPELINE, REPO_CHUNKS_MAPPING

logger = logging.getLogger(__name__)


class OpenSearchClient:
    def __init__(self, host: str, settings: Settings):
        self.host = host
        self.settings = settings
        self.index_name = f"{settings.opensearch.index_name}-{settings.opensearch.chunk_index_suffix}"
        self.client = OpenSearch(hosts=[host], use_ssl=False, verify_certs=False, ssl_show_warn=False)
        logger.info("OpenSearch client initialized with host: %s (index=%s)", host, self.index_name)

    def health_check(self) -> bool:
        try:
            return self.client.cluster.health()["status"] in ("green", "yellow")
        except Exception as e:
            logger.error("Health check failed: %s", e)
            return False

    def get_index_stats(self) -> Dict[str, Any]:
        try:
            if not self.client.indices.exists(index=self.index_name):
                return {"index_name": self.index_name, "exists": False, "document_count": 0}
            stats = self.client.indices.stats(index=self.index_name)["indices"][self.index_name]["total"]
            return {
                "index_name": self.index_name,
                "exists": True,
                "document_count": stats["docs"]["count"],
                "size_in_bytes": stats["store"]["size_in_bytes"],
            }
        except Exception as e:
            logger.error("Error getting index stats: %s", e)
            return {"index_name": self.index_name, "exists": False, "document_count": 0, "error": str(e)}

    # ── Setup ──────────────────────────────────────────────────────────────────

    def setup_indices(self, force: bool = False) -> Dict[str, bool]:
        """Create the chunk index and the RRF search pipeline (idempotent)."""
        return {
            "index": self._create_index(force),
            "rrf_pipeline": self._create_rrf_pipeline(force),
        }

    def _create_index(self, force: bool = False) -> bool:
        if force and self.client.indices.exists(index=self.index_name):
            self.client.indices.delete(index=self.index_name)
            logger.info("Deleted existing index: %s", self.index_name)
        if not self.client.indices.exists(index=self.index_name):
            self.client.indices.create(index=self.index_name, body=REPO_CHUNKS_MAPPING)
            logger.info("Created index: %s", self.index_name)
            return True
        logger.info("Index already exists: %s", self.index_name)
        return False

    def _create_rrf_pipeline(self, force: bool = False) -> bool:
        pipeline_id = HYBRID_RRF_PIPELINE["id"]
        try:
            self.client.ingest.get_pipeline(id=pipeline_id)
            exists = True
        except Exception:
            exists = False
        if exists and not force:
            logger.info("RRF pipeline already exists: %s", pipeline_id)
            return False
        body = {
            "description": HYBRID_RRF_PIPELINE["description"],
            "phase_results_processors": HYBRID_RRF_PIPELINE["phase_results_processors"],
        }
        self.client.transport.perform_request("PUT", f"/_search/pipeline/{pipeline_id}", body=body)
        logger.info("Created RRF search pipeline: %s", pipeline_id)
        return True

    # ── Indexing ───────────────────────────────────────────────────────────────

    def delete_repo_chunks(self, repo_id: str) -> int:
        """Delete all indexed chunks for a repo. Returns number deleted."""
        try:
            resp = self.client.delete_by_query(
                index=self.index_name, body={"query": {"term": {"repo_id": repo_id}}}, refresh=True
            )
            return resp.get("deleted", 0)
        except Exception as e:
            logger.error("Error deleting chunks for %s: %s", repo_id, e)
            return 0

    def bulk_index_chunks(self, docs: List[Dict[str, Any]]) -> Dict[str, int]:
        """Bulk index chunk documents (each already includes its 'embedding')."""
        if not docs:
            return {"success": 0, "failed": 0}
        actions = [{"_index": self.index_name, "_source": doc} for doc in docs]
        success, failed = helpers.bulk(self.client, actions, refresh=True, raise_on_error=False)
        failed_count = len(failed) if isinstance(failed, list) else failed
        logger.info("Bulk indexed %d chunks, %d failed", success, failed_count)
        return {"success": success, "failed": failed_count}
