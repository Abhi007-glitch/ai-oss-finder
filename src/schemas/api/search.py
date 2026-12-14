from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class SearchFilters(BaseModel):
    language: Optional[str] = Field(None, description="Primary language, exact match (e.g. 'Python')")
    use_domain: Optional[List[str]] = Field(None, description="Any of these LLM-assigned application domains")
    quality_tier: Optional[List[str]] = Field(None, description="Any of these quality tiers")
    min_stars: Optional[int] = Field(None, ge=0)
    include_archived: bool = False


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000, examples=["local LLM inference server with an OpenAI-compatible API"])
    top_k: int = Field(10, ge=1, le=50, description="Number of repos to return")
    filters: SearchFilters = Field(default_factory=SearchFilters)


class EvidenceOut(BaseModel):
    doc_type: str
    section_title: Optional[str] = None
    snippet: str


class RepoResult(BaseModel):
    full_name: str
    url: Optional[str] = None
    description: Optional[str] = None
    summary: Optional[str] = None
    language: Optional[str] = None
    stars: Optional[int] = None
    last_push: Optional[datetime] = None
    latest_release: Optional[str] = None
    quality_tier: Optional[str] = None
    final_score: float
    relevance: float = Field(description="Query relevance, normalized 0-1 over this result set")
    quality: float = Field(description="combined_score, normalized 0-1 over this result set")
    # Display-only diagnostics; they don't affect final_score.
    hybrid_score: Optional[float] = Field(None, description="Best raw fused (RRF) chunk score, before doc_type weights")
    hybrid_rank: Optional[int] = Field(None, description="Repo rank by fused BM25+vector score (1 = best)")
    keyword_rank: Optional[int] = Field(None, description="Repo rank in keyword-only (BM25) search; null = outside its top candidates")
    semantic_rank: Optional[int] = Field(None, description="Repo rank in vector-only (kNN) search; null = outside its top candidates")
    evidence: List[EvidenceOut] = []


class SearchResponse(BaseModel):
    query: str
    search_mode: str = Field(description="'hybrid' (BM25 + vector) or 'bm25' if query embedding failed")
    total: int
    repos: List[RepoResult]
