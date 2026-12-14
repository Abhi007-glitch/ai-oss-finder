from typing import Optional

from src.config import Settings, get_settings

from .base import AnswerLLM
from .groq_client import GroqClient
from .prompts import ContextBudget


def make_llm_client(settings: Optional[Settings] = None) -> AnswerLLM:
    settings = settings or get_settings()
    llm = settings.llm
    budget = ContextBudget(
        summary_chars=settings.rag.llm_summary_chars,
        excerpts_per_repo=settings.rag.llm_excerpts_per_repo,
        excerpt_chars=settings.rag.llm_excerpt_chars,
    )
    if llm.provider == "claude_code":
        from .claude_code_client import ClaudeCodeClient

        return ClaudeCodeClient(
            model=llm.claude_model,
            effort=llm.claude_effort,
            timeout=llm.claude_timeout,
            max_concurrency=llm.claude_max_concurrency,
            budget=budget,
        )
    return GroqClient(
        api_key=settings.groq_api_key,
        model=llm.model,
        max_tokens=llm.max_tokens,
        reasoning_effort=llm.reasoning_effort,
        temperature=llm.temperature,
        timeout=llm.timeout,
        budget=budget,
    )
