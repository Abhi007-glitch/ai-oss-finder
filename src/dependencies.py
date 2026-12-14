"""FastAPI dependencies: shared clients live on app.state, created in the lifespan."""

from typing import Annotated

from fastapi import Depends, Request

from src.config import Settings, get_settings
from src.services.llm.base import AnswerLLM
from src.services.rag.retriever import RepoRetriever


def get_app_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def get_retriever(request: Request) -> RepoRetriever:
    return request.app.state.retriever


def get_llm(request: Request) -> AnswerLLM:
    return request.app.state.llm


SettingsDep = Annotated[Settings, Depends(get_app_settings)]
RetrieverDep = Annotated[RepoRetriever, Depends(get_retriever)]
LLMDep = Annotated[AnswerLLM, Depends(get_llm)]
