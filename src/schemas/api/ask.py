from typing import List, Optional

from pydantic import BaseModel, Field

from .search import RepoResult, SearchFilters


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000, examples=["Which tool should I use to serve Llama models locally behind an OpenAI-compatible API?"])
    top_k: Optional[int] = Field(None, ge=1, le=10, description="Repos given to the LLM (default RAG__TOP_REPOS)")
    filters: SearchFilters = Field(default_factory=SearchFilters)


class RecommendationOut(BaseModel):
    full_name: str
    url: Optional[str] = None
    reason: str


class AskResponse(BaseModel):
    query: str
    answer: str
    recommendations: List[RecommendationOut]
    confidence: str
    search_mode: str
    model: Optional[str] = None
    repos_considered: List[RepoResult] = Field(description="The retrieved repos the answer was grounded on")
