"""Groq-hosted LLM (default: openai/gpt-oss-120b) for grounded repo recommendations."""

import logging
from typing import List, Optional

import groq
from pydantic import ValidationError

from src.services.rag.retriever import RankedRepo

from .base import ANSWER_JSON_SCHEMA, AnswerOutput, AskResult, LLMError, keep_known_recommendations
from .prompts import SYSTEM_PROMPT, ContextBudget, build_user_message

logger = logging.getLogger(__name__)


class GroqClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int,
        reasoning_effort: str,
        temperature: float,
        timeout: float,
        budget: ContextBudget = ContextBudget(),
    ):
        # AsyncGroq refuses to construct without a key; build it only when one is
        # configured so the API (and /search) still start without Groq.
        self.client: Optional[groq.AsyncGroq] = groq.AsyncGroq(api_key=api_key, timeout=timeout) if api_key else None
        self.model = model
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.budget = budget

    async def answer(self, query: str, repos: List[RankedRepo]) -> AskResult:
        if self.client is None:
            raise LLMError("No Groq credentials configured; set GROQ_API_KEY")
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_message(query, repos, self.budget)},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "repo_answer", "strict": True, "schema": ANSWER_JSON_SCHEMA},
                },
                reasoning_effort=self.reasoning_effort,
                include_reasoning=False,  # we only need the final JSON
                temperature=self.temperature,
                # For reasoning models this budget covers reasoning + answer tokens.
                max_completion_tokens=self.max_tokens,
            )
        except groq.RateLimitError as e:
            raise LLMError(f"Groq rate limit hit (free tier is tight on tokens/min); retry shortly: {e}") from e
        except groq.APIError as e:
            raise LLMError(f"Groq request failed: {e}") from e

        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise LLMError("Answer was cut off at max tokens; raise LLM__MAX_TOKENS")
        content = choice.message.content
        if not content:
            raise LLMError("Groq returned an empty answer")
        try:
            output = AnswerOutput.model_validate_json(content)
        except ValidationError as e:
            raise LLMError(f"Groq returned output that doesn't match the answer schema: {e}") from e

        if response.usage:
            logger.info(
                "Groq usage: prompt=%s completion=%s total=%s",
                response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens,
            )
        result = keep_known_recommendations(output, repos)
        result.model = response.model
        return result

    async def close(self) -> None:
        if self.client is not None:
            await self.client.close()
