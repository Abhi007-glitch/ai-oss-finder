"""Claude (Sonnet/Opus/Haiku) via the Claude Agent SDK, billed to a Claude Pro/Max plan.

The SDK drives a bundled Claude Code CLI in headless mode, so answers count
against the logged-in subscription's usage limits instead of an API key:
  * on the host: whatever `claude` is logged in as;
  * in docker: set CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`).

The call is locked down to a pure text-in/JSON-out completion: no tools, no MCP
servers, no filesystem settings/CLAUDE.md, a neutral cwd, no saved session.

Subscription plans are for individual use; use an Anthropic API key for anything
that serves other people.
"""

import asyncio
import logging
import tempfile
from typing import Any, List, Optional

from pydantic import ValidationError

from src.services.rag.retriever import RankedRepo

from .base import ANSWER_JSON_SCHEMA, AnswerOutput, AskResult, LLMError, keep_known_recommendations
from .prompts import SYSTEM_PROMPT, ContextBudget, build_user_message

logger = logging.getLogger(__name__)


class ClaudeCodeClient:
    def __init__(
        self,
        model: str = "sonnet",
        effort: str = "medium",
        timeout: float = 180.0,
        max_concurrency: int = 2,
        budget: ContextBudget = ContextBudget(),
    ):
        self.model = model
        self.effort = effort
        self.timeout = timeout
        self.budget = budget
        # Each call runs a CLI subprocess and draws on one plan's usage limits.
        self._slots = asyncio.Semaphore(max_concurrency)
        # Neutral cwd so no project CLAUDE.md / .claude settings leak into the prompt.
        self._workdir = tempfile.TemporaryDirectory(prefix="claude_llm_")

    def _options(self) -> Any:
        from claude_agent_sdk import ClaudeAgentOptions

        return ClaudeAgentOptions(
            model=self.model,
            system_prompt=SYSTEM_PROMPT,
            output_format={"type": "json_schema", "schema": ANSWER_JSON_SCHEMA},
            effort=self.effort,  # type: ignore[arg-type]
            tools=[],
            mcp_servers={},
            strict_mcp_config=True,
            setting_sources=[],
            cwd=self._workdir.name,
            extra_args={"no-session-persistence": None},
        )

    async def _run(self, prompt: str) -> Any:
        from claude_agent_sdk import ResultMessage, query

        result: Optional[ResultMessage] = None
        async for message in query(prompt=prompt, options=self._options()):
            if isinstance(message, ResultMessage):
                result = message
        return result

    async def answer(self, query: str, repos: List[RankedRepo]) -> AskResult:
        try:
            import claude_agent_sdk  # noqa: F401
        except ImportError as e:
            raise LLMError("claude-agent-sdk is not installed; `uv add claude-agent-sdk`") from e

        prompt = build_user_message(query, repos, self.budget)
        try:
            async with self._slots:
                result = await asyncio.wait_for(self._run(prompt), timeout=self.timeout)
        except asyncio.TimeoutError as e:
            raise LLMError(f"Claude Code did not answer within {self.timeout:.0f}s; raise LLM__CLAUDE_TIMEOUT") from e
        except LLMError:
            raise
        except Exception as e:  # CLI missing, not logged in, process crash...
            raise LLMError(f"Claude Code request failed: {e}") from e

        if result is None:
            raise LLMError("Claude Code returned no result")
        if result.is_error or result.structured_output is None:
            status = f" (HTTP {result.api_error_status})" if result.api_error_status else ""
            detail = result.errors or result.result or result.subtype
            hint = " — plan usage limit reached? retry later or switch LLM__PROVIDER=groq" if result.api_error_status == 429 else ""
            raise LLMError(f"Claude Code error{status}: {str(detail)[:300]}{hint}")

        try:
            output = AnswerOutput.model_validate(result.structured_output)
        except ValidationError as e:
            raise LLMError(f"Claude returned output that doesn't match the answer schema: {e}") from e

        # Claude Code also makes a tiny internal Haiku call; the answering model is
        # the one that produced the most output.
        usage_by_model = result.model_usage or {}
        model = max(usage_by_model, key=lambda m: usage_by_model[m].get("outputTokens", 0), default=self.model)
        logger.info(
            "Claude Code answer: model=%s turns=%s duration=%sms usage=%s",
            model, result.num_turns, result.duration_ms, result.usage,
        )
        answer = keep_known_recommendations(output, repos)
        answer.model = model
        return answer

    async def close(self) -> None:
        self._workdir.cleanup()
