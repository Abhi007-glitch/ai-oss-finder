"""Provider-neutral answer types, output schema, and post-validation."""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Protocol

from pydantic import BaseModel

from src.services.rag.retriever import RankedRepo

logger = logging.getLogger(__name__)


class Recommendation(BaseModel):
    full_name: str
    reason: str


class AnswerOutput(BaseModel):
    """What the LLM must return; validated after parsing."""

    answer: str
    recommendations: List[Recommendation]
    confidence: Literal["high", "medium", "low"]


# Hand-written (not AnswerOutput.model_json_schema()) because strict JSON-schema
# mode wants every object inlined with all fields required and
# additionalProperties: false, and no $ref/$defs indirection.
ANSWER_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "Markdown answer citing repos as [owner/name]"},
        "recommendations": {
            "type": "array",
            "description": "Repos actually recommended, best fit first; empty if none fit",
            "items": {
                "type": "object",
                "properties": {
                    "full_name": {"type": "string", "description": "owner/name exactly as in the <repo> block"},
                    "reason": {"type": "string", "description": "One sentence on why it fits the request"},
                },
                "required": ["full_name", "reason"],
                "additionalProperties": False,
            },
        },
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["answer", "recommendations", "confidence"],
    "additionalProperties": False,
}


@dataclass
class AskResult:
    answer: str
    recommendations: List[Recommendation] = field(default_factory=list)
    confidence: str = "low"
    model: str = ""
    dropped_recommendations: List[str] = field(default_factory=list)


class LLMError(Exception):
    """Answer generation failed (no credentials, API error, rate limit, unusable output)."""


class AnswerLLM(Protocol):
    async def answer(self, query: str, repos: List[RankedRepo]) -> AskResult: ...

    async def close(self) -> None: ...


def keep_known_recommendations(output: AnswerOutput, repos: List[RankedRepo]) -> AskResult:
    """Drop recommendations naming repos that weren't in the context, so a
    hallucinated project can never reach the response."""
    known = {r.full_name.lower(): r.full_name for r in repos}
    kept, dropped = [], []
    for rec in output.recommendations:
        canonical = known.get(rec.full_name.strip().lower())
        if canonical is None:
            dropped.append(rec.full_name)
        else:
            kept.append(Recommendation(full_name=canonical, reason=rec.reason))
    if dropped:
        logger.warning("Dropped recommendations not in context: %s", dropped)
    return AskResult(
        answer=output.answer, recommendations=kept, confidence=output.confidence, dropped_recommendations=dropped
    )
