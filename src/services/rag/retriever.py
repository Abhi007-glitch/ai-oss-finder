"""Query-time retrieval: hybrid chunk search -> one ranked result per repo.

OpenSearch returns README chunks and LLM summaries, but users want repos, and a
single well-documented repo can fill most of the top hits on its own. So hits
are grouped by repo, each repo gets a relevance score from its hits, and that
is blended with the repo's query-independent quality (`combined_score`):

    final = α · norm(relevance) + (1 − α) · norm(combined_score)

Both terms are min-max normalized over the candidate set, because RRF scores
are tiny (~1/60) and `combined_score` is unbounded.
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

from src.db.interfaces.base import BaseDatabase
from src.repositories.repo import RepoRepository
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.opensearch.client import OpenSearchClient
from src.services.opensearch.index_config import DOC_TYPE_FUNCTIONAL_SUMMARY, DOC_TYPE_TECHNICAL_SUMMARY

logger = logging.getLogger(__name__)

# Each extra matching hit beyond a repo's best adds this fraction of the best
# score, up to MAX_EXTRA_HITS. Rewards repos whose README matches the query in
# several places, without letting long READMEs dominate.
EXTRA_HIT_BONUS = 0.1
MAX_EXTRA_HITS = 3

# Multiplier on a hit's fused (RRF) score before it counts toward its repo's
# relevance. LLM summaries describe the whole repo in a few dense sentences, so
# a summary match is stronger evidence of fit than one README section matching.
# The functional summary ("what it does / who it's for") is weighted highest.
# Doc types not listed here weigh 1.0. Overridable via RAG__DOC_TYPE_WEIGHTS.
DEFAULT_DOC_TYPE_WEIGHTS: Dict[str, float] = {
    DOC_TYPE_FUNCTIONAL_SUMMARY: 1.5,
    DOC_TYPE_TECHNICAL_SUMMARY: 1.25,
}


@dataclass
class Evidence:
    doc_type: str
    section_title: Optional[str]
    text: str
    score: float


@dataclass
class RankedRepo:
    repo_id: str
    full_name: str
    relevance: float = 0.0  # raw: best hit score + extra-hit bonus
    relevance_norm: float = 0.0  # relevance min-max normalized over the candidates
    quality: float = 0.0  # combined_score min-max normalized over the candidates
    final_score: float = 0.0
    combined_score: Optional[float] = None
    evidence: List[Evidence] = field(default_factory=list)
    # Display-only diagnostics (1 = best; None = not in that method's top candidates).
    # They do not feed final_score.
    hybrid_score: float = 0.0  # best raw fused (RRF) chunk score, before doc_type weights
    hybrid_rank: Optional[int] = None
    keyword_rank: Optional[int] = None
    semantic_rank: Optional[int] = None
    # Filled from Postgres after ranking.
    url: Optional[str] = None
    description: Optional[str] = None
    functional_summary: Optional[str] = None
    technical_summary: Optional[str] = None
    stars: Optional[int] = None
    language: Optional[str] = None
    license_name: Optional[str] = None
    pushed_at: Optional[datetime] = None
    activity_status: Optional[str] = None
    latest_release_tag: Optional[str] = None
    quality_tier: Optional[str] = None
    is_archived: bool = False


@dataclass
class RetrievalResult:
    repos: List[RankedRepo]
    search_mode: str  # "hybrid" | "bm25"


def _normalize(values: Sequence[float]) -> List[float]:
    lo, hi = min(values), max(values)
    if hi == lo:
        return [1.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def _pick_evidence(hits: List[Dict[str, Any]], n: int) -> List[Evidence]:
    """Top-n hits by score, making sure the functional summary (the best
    one-paragraph description of the repo) is included when it matched."""
    ordered = sorted(hits, key=lambda h: h["score"], reverse=True)
    chosen = ordered[:n]
    summary = next((h for h in ordered if h.get("doc_type") == DOC_TYPE_FUNCTIONAL_SUMMARY), None)
    if summary is not None and summary not in chosen and n > 0:
        chosen = chosen[: n - 1] + [summary]
    return [
        Evidence(doc_type=h.get("doc_type") or "", section_title=h.get("section_title"), text=h.get("chunk_text") or "", score=h["score"])
        for h in chosen
    ]


def group_and_rank(
    hits: List[Dict[str, Any]],
    alpha: float,
    chunks_per_repo: int,
    doc_type_weights: Optional[Dict[str, float]] = None,
) -> List[RankedRepo]:
    """Group chunk hits by repo and rank repos by blended relevance + quality.

    :param doc_type_weights: per-doc_type multiplier on hit scores for relevance
        (defaults to DEFAULT_DOC_TYPE_WEIGHTS). Evidence ordering uses raw scores.
    """
    weights = DEFAULT_DOC_TYPE_WEIGHTS if doc_type_weights is None else doc_type_weights
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for hit in hits:
        groups.setdefault(str(hit["repo_id"]), []).append(hit)
    if not groups:
        return []

    repos: List[RankedRepo] = []
    for repo_id, repo_hits in groups.items():
        best = max(h["score"] * weights.get(h.get("doc_type") or "", 1.0) for h in repo_hits)
        extra = min(len(repo_hits) - 1, MAX_EXTRA_HITS)
        first = repo_hits[0]
        repos.append(
            RankedRepo(
                repo_id=repo_id,
                full_name=first.get("full_name") or repo_id,
                relevance=best * (1 + EXTRA_HIT_BONUS * extra),
                combined_score=first.get("combined_score"),
                evidence=_pick_evidence(repo_hits, chunks_per_repo),
                hybrid_score=max(h["score"] for h in repo_hits),
            )
        )
    # Hybrid rank: repo order by its best raw fused chunk score.
    for rank, repo in enumerate(sorted(repos, key=lambda r: r.hybrid_score, reverse=True), 1):
        repo.hybrid_rank = rank

    rel_norm = _normalize([r.relevance for r in repos])
    # A repo with no score yet is treated as the weakest candidate.
    raw_quality = [r.combined_score for r in repos if r.combined_score is not None]
    floor = min(raw_quality) if raw_quality else 0.0
    qual_norm = _normalize([r.combined_score if r.combined_score is not None else floor for r in repos])
    for repo, rel, qual in zip(repos, rel_norm, qual_norm):
        repo.relevance_norm = rel
        repo.quality = qual
        repo.final_score = alpha * rel + (1 - alpha) * qual
    repos.sort(key=lambda r: r.final_score, reverse=True)
    return repos


class RepoRetriever:
    def __init__(
        self,
        opensearch: OpenSearchClient,
        embeddings: JinaEmbeddingsClient,
        database: BaseDatabase,
        candidate_chunks: int = 100,
        chunks_per_repo: int = 3,
        relevance_weight: float = 0.7,
        doc_type_weights: Optional[Dict[str, float]] = None,
    ):
        self.opensearch = opensearch
        self.embeddings = embeddings
        self.database = database
        self.candidate_chunks = candidate_chunks
        self.chunks_per_repo = chunks_per_repo
        self.relevance_weight = relevance_weight
        self.doc_type_weights = doc_type_weights

    async def retrieve(
        self,
        query: str,
        top_k: int,
        language: Optional[str] = None,
        use_domain: Optional[Sequence[str]] = None,
        quality_tier: Optional[Sequence[str]] = None,
        min_stars: Optional[int] = None,
        include_archived: bool = False,
    ) -> RetrievalResult:
        query_vector: Optional[List[float]] = None
        try:
            query_vector = await self.embeddings.embed_query(query)
        except Exception as e:  # keyword search still gives usable results
            logger.warning("Query embedding failed, falling back to BM25: %s", e)
        search_mode = "hybrid" if query_vector is not None else "bm25"

        filters = self.opensearch.build_filter_clauses(language, use_domain, quality_tier, min_stars)
        # Both clients are synchronous: run them off the event loop.
        hits, component_order = await asyncio.gather(
            asyncio.to_thread(self.opensearch.search_hybrid, query, query_vector, filters, self.candidate_chunks),
            self._component_order(query, query_vector, filters),
        )
        ranked = group_and_rank(hits, self.relevance_weight, self.chunks_per_repo, self.doc_type_weights)
        keyword_pos = {rid: i for i, rid in enumerate(component_order.get("keyword", []), 1)}
        semantic_pos = {rid: i for i, rid in enumerate(component_order.get("semantic", []), 1)}
        for r in ranked:
            r.keyword_rank = keyword_pos.get(r.repo_id)
            r.semantic_rank = semantic_pos.get(r.repo_id)
        repos = await asyncio.to_thread(self._attach_metadata, ranked, include_archived)
        return RetrievalResult(repos=repos[:top_k], search_mode=search_mode)

    async def _component_order(self, query: str, query_vector: Optional[List[float]], filters: Any) -> Dict[str, List[str]]:
        """Per-method (keyword / semantic) repo order, for display only. Never fails the search."""
        try:
            return await asyncio.to_thread(
                self.opensearch.search_component_repo_order, query, query_vector, filters, self.candidate_chunks
            )
        except Exception as e:
            logger.warning("Component rank searches failed (ranks left empty): %s", e)
            return {}

    def _attach_metadata(self, ranked: List[RankedRepo], include_archived: bool) -> List[RankedRepo]:
        if not ranked:
            return []
        ids = []
        for r in ranked:
            try:
                ids.append(uuid.UUID(r.repo_id))
            except ValueError:
                logger.warning("Skipping non-UUID repo_id from index: %s", r.repo_id)
        with self.database.get_session() as session:
            rows = {str(row.id): row for row in RepoRepository(session).get_by_ids(ids)}
            out: List[RankedRepo] = []
            for r in ranked:
                row = rows.get(r.repo_id)
                if row is None:
                    # Indexed but deleted from Postgres: stale index doc, skip it.
                    continue
                if row.is_archived and not include_archived:
                    continue
                r.url = row.url or f"https://github.com/{row.full_name}"
                r.description = row.description
                r.functional_summary = row.functional_summary
                r.technical_summary = row.technical_summary
                r.stars = row.current_stars
                r.language = row.language
                r.license_name = row.license_name
                r.pushed_at = row.pushed_at
                r.activity_status = row.activity_status
                r.latest_release_tag = row.latest_release_tag
                r.quality_tier = row.quality_tier
                r.is_archived = bool(row.is_archived)
                out.append(r)
        return out
