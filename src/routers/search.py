import logging

from fastapi import APIRouter, HTTPException

from src.dependencies import RetrieverDep
from src.schemas.api.search import EvidenceOut, RepoResult, SearchFilters, SearchRequest, SearchResponse
from src.services.rag.retriever import RankedRepo, RepoRetriever, RetrievalResult

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Search"])

SNIPPET_CHARS = 400


def to_repo_result(repo: RankedRepo) -> RepoResult:
    return RepoResult(
        full_name=repo.full_name,
        url=repo.url,
        description=repo.description,
        summary=repo.functional_summary,
        language=repo.language,
        stars=repo.stars,
        last_push=repo.pushed_at,
        latest_release=repo.latest_release_tag,
        quality_tier=repo.quality_tier,
        final_score=round(repo.final_score, 4),
        relevance=round(repo.relevance_norm, 4),
        quality=round(repo.quality, 4),
        hybrid_score=round(repo.hybrid_score, 5),
        hybrid_rank=repo.hybrid_rank,
        keyword_rank=repo.keyword_rank,
        semantic_rank=repo.semantic_rank,
        evidence=[
            EvidenceOut(
                doc_type=ev.doc_type,
                section_title=ev.section_title,
                snippet=ev.text if len(ev.text) <= SNIPPET_CHARS else ev.text[:SNIPPET_CHARS].rstrip() + "…",
            )
            for ev in repo.evidence
        ],
    )


async def run_retrieval(retriever: RepoRetriever, query: str, top_k: int, filters: SearchFilters) -> RetrievalResult:
    """Shared by /search and /ask. Maps search-backend failures to 503."""
    try:
        return await retriever.retrieve(
            query,
            top_k=top_k,
            language=filters.language,
            use_domain=filters.use_domain,
            quality_tier=filters.quality_tier,
            min_stars=filters.min_stars,
            include_archived=filters.include_archived,
        )
    except Exception as e:
        logger.exception("Retrieval failed for query %r", query)
        raise HTTPException(status_code=503, detail=f"Search backend unavailable: {e}") from e


@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest, retriever: RetrieverDep) -> SearchResponse:
    """Hybrid search over README chunks and summaries, one ranked result per repo."""
    result = await run_retrieval(retriever, request.query, request.top_k, request.filters)
    repos = [to_repo_result(r) for r in result.repos]
    return SearchResponse(query=request.query, search_mode=result.search_mode, total=len(repos), repos=repos)
