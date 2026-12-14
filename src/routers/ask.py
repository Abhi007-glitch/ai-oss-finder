import logging

from fastapi import APIRouter, HTTPException

from src.dependencies import LLMDep, RetrieverDep, SettingsDep
from src.schemas.api.ask import AskRequest, AskResponse, RecommendationOut
from src.services.llm.base import LLMError

from .search import run_retrieval, to_repo_result

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Ask"])

NO_MATCH_ANSWER = (
    "I couldn't find any repositories in the catalog that match this request. "
    "Try rephrasing it, or loosen the filters."
)


@router.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest, retriever: RetrieverDep, llm: LLMDep, settings: SettingsDep) -> AskResponse:
    """Retrieve candidate repos, then have the LLM recommend among them with citations."""
    top_k = request.top_k or settings.rag.top_repos
    result = await run_retrieval(retriever, request.query, top_k, request.filters)
    considered = [to_repo_result(r) for r in result.repos]

    if not result.repos:
        return AskResponse(
            query=request.query,
            answer=NO_MATCH_ANSWER,
            recommendations=[],
            confidence="low",
            search_mode=result.search_mode,
            repos_considered=[],
        )

    try:
        answer = await llm.answer(request.query, result.repos)
    except LLMError as e:
        logger.error("Answer generation failed: %s", e)
        # Retrieval worked, so hand back what was found alongside the error.
        raise HTTPException(
            status_code=502,
            detail={
                "error": f"Answer generation failed: {e}",
                "search_mode": result.search_mode,
                "repos_considered": [r.model_dump(mode="json") for r in considered],
            },
        ) from e

    urls = {r.full_name: r.url for r in result.repos}
    return AskResponse(
        query=request.query,
        answer=answer.answer,
        recommendations=[
            RecommendationOut(full_name=rec.full_name, url=urls.get(rec.full_name), reason=rec.reason)
            for rec in answer.recommendations
        ],
        confidence=answer.confidence,
        search_mode=result.search_mode,
        model=answer.model,
        repos_considered=considered,
    )
