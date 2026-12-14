from types import SimpleNamespace

import pytest
from src.services.llm import claude_code_client as mod
from src.services.llm.base import LLMError
from src.services.llm.claude_code_client import ClaudeCodeClient
from src.services.rag.retriever import RankedRepo

REPOS = [RankedRepo(repo_id="1", full_name="hiyouga/LlamaFactory"), RankedRepo(repo_id="2", full_name="ollama/ollama")]


def result(**kw):
    base = dict(
        is_error=False, structured_output=None, api_error_status=None, errors=None, result=None,
        subtype="success", model_usage={}, num_turns=2, duration_ms=10, usage={},
    )
    return SimpleNamespace(**{**base, **kw})


@pytest.fixture
def client(monkeypatch):
    c = ClaudeCodeClient(model="sonnet")

    def use(res):
        async def fake_run(prompt):
            return res

        monkeypatch.setattr(c, "_run", fake_run)

    c.use = use
    yield c
    c._workdir.cleanup()


async def test_parses_structured_output_and_drops_unknown_repos(client):
    client.use(result(
        structured_output={
            "answer": "Use [hiyouga/LlamaFactory].",
            "recommendations": [
                {"full_name": "HIYOUGA/llamafactory", "reason": "QLoRA"},
                {"full_name": "made/up", "reason": "x"},
            ],
            "confidence": "high",
        },
        model_usage={"claude-haiku-5-5": {"outputTokens": 13}, "claude-sonnet-5-5": {"outputTokens": 160}},
    ))
    out = await client.answer("fine-tune", REPOS)
    assert [r.full_name for r in out.recommendations] == ["hiyouga/LlamaFactory"]
    assert out.dropped_recommendations == ["made/up"]
    assert out.model == "claude-sonnet-5-5"  # not the internal Haiku call


async def test_rate_limit_error_mentions_usage_limit(client):
    client.use(result(is_error=True, api_error_status=429, errors=["rate_limit_error"], subtype="error_during_execution"))
    with pytest.raises(LLMError, match="usage limit"):
        await client.answer("q", REPOS)


async def test_missing_structured_output_is_an_error(client):
    client.use(result(result="plain text"))
    with pytest.raises(LLMError, match="plain text"):
        await client.answer("q", REPOS)


async def test_no_result_message(client):
    client.use(None)
    with pytest.raises(LLMError, match="no result"):
        await client.answer("q", REPOS)


async def test_timeout(monkeypatch):
    c = ClaudeCodeClient(timeout=0.01)

    async def slow(prompt):
        import asyncio

        await asyncio.sleep(1)

    monkeypatch.setattr(c, "_run", slow)
    with pytest.raises(LLMError, match="did not answer"):
        await c.answer("q", REPOS)
    await c.close()


def test_options_are_locked_down():
    c = ClaudeCodeClient(model="opus", effort="high")
    opts = c._options()
    assert opts.tools == [] and opts.setting_sources == [] and opts.strict_mcp_config
    assert opts.model == "opus" and opts.output_format["type"] == "json_schema"
    assert mod.SYSTEM_PROMPT == opts.system_prompt
    c._workdir.cleanup()
