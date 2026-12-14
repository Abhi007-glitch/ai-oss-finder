"""OpenSearch client for repo README chunks.

Indexing side: index/pipeline setup, bulk indexing, per-repo deletion.
Query side: hybrid (BM25 + kNN, RRF-fused) chunk search used by the RAG API.
"""

import logging
from typing import Any, Dict, List, Optional, Sequence

from opensearchpy import OpenSearch, helpers

from src.config import Settings

from .index_config import ADDED_FIELDS, DOC_TYPE_README_CHUNK, HYBRID_RRF_PIPELINE, build_repo_chunks_mapping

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
        dimensions = self.settings.opensearch.vector_dimension
        if force and self.client.indices.exists(index=self.index_name):
            self.client.indices.delete(index=self.index_name)
            logger.info("Deleted existing index: %s", self.index_name)
        if not self.client.indices.exists(index=self.index_name):
            self.client.indices.create(index=self.index_name, body=build_repo_chunks_mapping(dimensions))
            logger.info("Created index: %s (%d-dim vectors)", self.index_name, dimensions)
            return True

        # A knn_vector dimension is fixed at creation. If the configured width
        # changed, every new embedding would be rejected (or silently mismatched)
        # against the existing mapping — fail loudly instead.
        existing = self._existing_vector_dimension()
        if existing is not None and existing != dimensions:
            raise ValueError(
                f"Index '{self.index_name}' was created with {existing}-dim vectors but the "
                f"config now asks for {dimensions}. A vector dimension cannot be "
                f"changed in place — reindex with setup_indices(force=True) (this DROPS the "
                f"index; chunks are regenerable from Postgres), or restore the previous "
                f"OPENSEARCH__VECTOR_DIMENSION."
            )
        self._add_missing_fields(dimensions)
        logger.info("Index already exists: %s (%d-dim vectors)", self.index_name, dimensions)
        return False

    def _add_missing_fields(self, dimensions: int) -> None:
        """Put fields added since index creation onto the live (strict) mapping."""
        try:
            mapping = self.client.indices.get_mapping(index=self.index_name)
            existing = mapping[self.index_name]["mappings"]["properties"]
        except Exception as e:
            logger.warning("Could not read mapping for %s: %s", self.index_name, e)
            return
        wanted = build_repo_chunks_mapping(dimensions)["mappings"]["properties"]
        missing = {f: wanted[f] for f in ADDED_FIELDS if f not in existing}
        if not missing:
            return
        self.client.indices.put_mapping(index=self.index_name, body={"properties": missing})
        logger.info("Added fields to %s mapping: %s", self.index_name, ", ".join(missing))
        if "doc_type" in missing:
            # Every document indexed before doc_type existed is a README chunk.
            resp = self.client.update_by_query(
                index=self.index_name,
                body={
                    "query": {"bool": {"must_not": {"exists": {"field": "doc_type"}}}},
                    "script": {"source": "ctx._source.doc_type = params.t", "params": {"t": DOC_TYPE_README_CHUNK}},
                },
                refresh=True,
                conflicts="proceed",
            )
            logger.info("Backfilled doc_type=%s on %d existing docs", DOC_TYPE_README_CHUNK, resp.get("updated", 0))

    def _existing_vector_dimension(self) -> int | None:
        try:
            mapping = self.client.indices.get_mapping(index=self.index_name)
            props = mapping[self.index_name]["mappings"]["properties"]
            return props["embedding"]["dimension"]
        except Exception:
            return None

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

    # ── Search ─────────────────────────────────────────────────────────────────

    # Fields matched by the BM25 half of the hybrid query.
    TEXT_FIELDS = ("chunk_text", "breadcrumb^2", "description^1.5")
    SOURCE_EXCLUDES = ("embedding",)

    @staticmethod
    def build_filter_clauses(
        language: Optional[str] = None,
        use_domain: Optional[Sequence[str]] = None,
        quality_tier: Optional[Sequence[str]] = None,
        min_stars: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Filter clauses shared by the BM25 and kNN halves of a hybrid query."""
        clauses: List[Dict[str, Any]] = []
        if language:
            clauses.append({"term": {"language": language}})
        if use_domain:
            clauses.append({"terms": {"use_domain": list(use_domain)}})
        if quality_tier:
            clauses.append({"terms": {"quality_tier": list(quality_tier)}})
        if min_stars:
            clauses.append({"range": {"current_stars": {"gte": min_stars}}})
        return clauses

    def build_search_body(
        self,
        query: str,
        query_vector: Optional[List[float]],
        filters: Sequence[Dict[str, Any]],
        size: int,
    ) -> Dict[str, Any]:
        """Hybrid (BM25 + kNN) body when a vector is given, BM25-only otherwise.

        The index's HNSW uses the nmslib engine, which rejects filters inside a
        `knn` clause. So in hybrid mode the filters go into `post_filter`
        (applied after fusion), and the kNN half oversamples to make up for
        candidates the filter will drop.
        """
        multi_match = {"multi_match": {"query": query, "fields": list(self.TEXT_FIELDS), "type": "best_fields"}}
        body: Dict[str, Any] = {"size": size, "_source": {"excludes": list(self.SOURCE_EXCLUDES)}}
        if query_vector is None:
            body["query"] = {"bool": {"must": multi_match, "filter": list(filters)}}
            return body
        k = size * 3 if filters else size
        body["query"] = {"hybrid": {"queries": [{"bool": {"must": multi_match}}, {"knn": {"embedding": {"vector": query_vector, "k": k}}}]}}
        if filters:
            body["post_filter"] = {"bool": {"filter": list(filters)}}
        return body

    def search_component_repo_order(
        self,
        query: str,
        query_vector: Optional[List[float]],
        filters: Sequence[Dict[str, Any]] = (),
        size: int = 100,
    ) -> Dict[str, List[str]]:
        """Run the BM25 and kNN halves of the hybrid query separately (one msearch)
        and return each one's repo_ids in rank order (a repo placed by its best chunk).

        Diagnostic only, for showing per-method ranks; ranking uses search_hybrid.
        """
        multi_match = {"multi_match": {"query": query, "fields": list(self.TEXT_FIELDS), "type": "best_fields"}}
        source = {"includes": ["repo_id"]}
        bodies = {"keyword": {"size": size, "_source": source, "query": {"bool": {"must": multi_match, "filter": list(filters)}}}}
        if query_vector is not None:
            k = size * 3 if filters else size
            knn_body: Dict[str, Any] = {"size": size, "_source": source, "query": {"knn": {"embedding": {"vector": query_vector, "k": k}}}}
            if filters:
                knn_body["post_filter"] = {"bool": {"filter": list(filters)}}
            bodies["semantic"] = knn_body

        msearch: List[Dict[str, Any]] = []
        for body in bodies.values():
            msearch += [{"index": self.index_name}, body]
        responses = self.client.msearch(body=msearch)["responses"]

        out: Dict[str, List[str]] = {}
        for name, resp in zip(bodies, responses):
            if "error" in resp:
                logger.warning("%s component search failed: %s", name, resp["error"])
                continue
            order: List[str] = []
            for hit in resp["hits"]["hits"]:
                rid = str(hit["_source"].get("repo_id"))
                if rid not in order:
                    order.append(rid)
            out[name] = order
        return out

    def search_hybrid(
        self,
        query: str,
        query_vector: Optional[List[float]] = None,
        filters: Sequence[Dict[str, Any]] = (),
        size: int = 100,
    ) -> List[Dict[str, Any]]:
        """Search chunk docs. With a vector, BM25 and kNN results are fused by the
        RRF search pipeline; without one, plain BM25. Returns hits as
        `_source` dicts with `score` added, best first."""
        body = self.build_search_body(query, query_vector, filters, size)
        params = {"search_pipeline": self.settings.opensearch.rrf_pipeline_name} if query_vector is not None else {}
        resp = self.client.search(index=self.index_name, body=body, params=params)
        return [dict(hit["_source"], score=hit.get("_score") or 0.0) for hit in resp["hits"]["hits"]]

    # ── Indexing ───────────────────────────────────────────────────────────────

    def delete_repo_chunks(self, repo_id: str, doc_types: Optional[Sequence[str]] = None) -> int:
        """Delete a repo's indexed docs — all of them, or only the given doc_types.
        Returns number deleted."""
        query: Dict[str, Any] = {"term": {"repo_id": repo_id}}
        if doc_types:
            query = {"bool": {"filter": [query, {"terms": {"doc_type": list(doc_types)}}]}}
        try:
            resp = self.client.delete_by_query(index=self.index_name, body={"query": query}, refresh=True)
            return resp.get("deleted", 0)
        except Exception as e:
            logger.error("Error deleting chunks for %s: %s", repo_id, e)
            return 0

    def update_repo_fields(self, repo_id: str, fields: Dict[str, Any]) -> int:
        """Overwrite plain (non-vector) fields on every doc of a repo, without
        re-embedding anything. Returns number updated."""
        resp = self.client.update_by_query(
            index=self.index_name,
            body={
                "query": {"term": {"repo_id": repo_id}},
                "script": {
                    "source": "for (e in params.f.entrySet()) { ctx._source[e.getKey()] = e.getValue(); }",
                    "params": {"f": fields},
                },
            },
            refresh=True,
            conflicts="proceed",
        )
        return resp.get("updated", 0)

    def bulk_index_chunks(self, docs: List[Dict[str, Any]]) -> Dict[str, int]:
        """Bulk index chunk documents (each already includes its 'embedding')."""
        if not docs:
            return {"success": 0, "failed": 0}
        actions = [{"_index": self.index_name, "_source": doc} for doc in docs]
        success, failed = helpers.bulk(self.client, actions, refresh=True, raise_on_error=False)
        failed_count = len(failed) if isinstance(failed, list) else failed
        logger.info("Bulk indexed %d chunks, %d failed", success, failed_count)
        return {"success": success, "failed": failed_count}
