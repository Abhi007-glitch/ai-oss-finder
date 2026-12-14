import json
from datetime import datetime
from types import SimpleNamespace

import groq
import httpx
import pytest
from src.services.llm.base import (
    ANSWER_JSON_SCHEMA,
    AnswerOutput,
    LLMError,
    Recommendation,
    keep_known_recommendations,
)
from src.services.llm.groq_client import GroqClient
from src.services.llm.prompts import ContextBudget, build_user_message, truncate
from src.services.rag.retriever import Evidence, RankedRepo


def repo(name, **kw):
    return RankedRepo(repo_id=name, full_name=name, **kw)


# ── post-validation ───────────────────────────────────────────────────────────


def test_keep_known_recommendations_drops_hallucinated_repos():
    output = AnswerOutput(
        answer="Use [qdrant/qdrant].",
        recommendations=[
            Recommendation(full_name="Qdrant/Qdrant", reason="fits"),  # case differs: kept, canonicalized
            Recommendation(full_name="pinecone-io/not-in-context", reason="made up"),
        ],
        confidence="high",
    )
    result = keep_known_recommendations(output, [repo("qdrant/qdrant"), repo("milvus-io/milvus")])
    assert [r.full_name for r in result.recommendations] == ["qdrant/qdrant"]
    assert result.dropped_recommendations == ["pinecone-io/not-in-context"]


def test_schema_is_strict_mode_compatible():
    # Strict JSON-schema mode: every object closed and every property required.
    def check(node):
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])
            for child in node["properties"].values():
                check(child)
        if node.get("type") == "array":
            check(node["items"])

    check(ANSWER_JSON_SCHEMA)
    assert "$ref" not in json.dumps(ANSWER_JSON_SCHEMA)


# ── prompt building ───────────────────────────────────────────────────────────


def test_truncate_prefers_sentence_boundary():
    text = "First sentence here. Second sentence is much longer and goes on and on."
    assert truncate(text, 36) == "First sentence here."  # sentence end past the halfway mark
    assert truncate("short", 40) == "short"
    assert truncate("word " * 50, 30).endswith(" …")


def test_user_message_has_facts_both_summaries_and_capped_excerpts():
    r = repo(
        "qdrant/qdrant",
        stars=34761,
        language="Rust",
        pushed_at=datetime(2026, 9, 23),
        latest_release_tag="v1.15",
        functional_summary="A vector database. " * 100,
        technical_summary="Written in Rust with HNSW. " * 100,
        evidence=[
            Evidence(doc_type="technical_summary", section_title="Technical summary", text="dup", score=0.2),
            Evidence(doc_type="readme_chunk", section_title="Features", text="Payload filtering. " * 100, score=0.1),
            Evidence(doc_type="readme_chunk", section_title="Install", text="docker run", score=0.05),
        ],
    )
    budget = ContextBudget(summary_chars=200, excerpts_per_repo=1, excerpt_chars=100)
    msg = build_user_message("vector db in rust", [r], budget)

    assert '<repo name="qdrant/qdrant">' in msg
    assert "stars: 34,761" in msg and "last push: 2026-09-23" in msg and "latest release: v1.15" in msg
    assert "What it does: A vector database." in msg
    assert "How it works: Written in Rust" in msg
    # Summary-type evidence is not repeated as an excerpt; only 1 README excerpt kept.
    assert '<excerpt section="Features">' in msg
    assert "Technical summary" not in msg and "Install" not in msg
    assert len(msg) < 1000  # caps applied
    assert msg.rstrip().endswith("vector db in rust\n</request>")


def test_archived_repo_is_flagged_in_context():
    assert "ARCHIVED" in build_user_message("q", [repo("old/thing", is_archived=True)])


# ── GroqClient.answer ─────────────────────────────────────────────────────────


def completion(content, finish_reason="stop"):
    return SimpleNamespace(
        model="openai/gpt-oss-120b",
        choices=[SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=3000, completion_tokens=500, total_tokens=3500),
    )


class FakeCompletions:
    def __init__(self, result):
        self.result = result
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def client_with(result):
    c = GroqClient(
        api_key="test-key", model="openai/gpt-oss-120b", max_tokens=4000,
        reasoning_effort="low", temperature=0.5, timeout=10,
    )
    fake = FakeCompletions(result)
    c.client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return c, fake


GOOD = json.dumps({
    "answer": "Use [a/b].",
    "recommendations": [{"full_name": "a/b", "reason": "fits"}, {"full_name": "x/hallucinated", "reason": "?"}],
    "confidence": "medium",
})


async def test_answer_sends_strict_schema_and_returns_validated_result():
    c, fake = client_with(completion(GOOD))
    result = await c.answer("q", [repo("a/b")])

    assert result.answer == "Use [a/b]." and result.model == "openai/gpt-oss-120b"
    assert [r.full_name for r in result.recommendations] == ["a/b"]
    assert result.dropped_recommendations == ["x/hallucinated"]
    rf = fake.kwargs["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert fake.kwargs["reasoning_effort"] == "low"
    assert fake.kwargs["include_reasoning"] is False
    assert fake.kwargs["max_completion_tokens"] == 4000


async def test_answer_without_key_raises_llm_error():
    c = GroqClient(api_key="", model="m", max_tokens=1, reasoning_effort="low", temperature=0.5, timeout=1)
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        await c.answer("q", [repo("a/b")])


@pytest.mark.parametrize(
    "result",
    [
        completion(GOOD, finish_reason="length"),
        completion(""),
        completion('{"answer": "missing fields"}'),
    ],
    ids=["truncated", "empty", "schema-mismatch"],
)
async def test_answer_rejects_unusable_output(result):
    c, _ = client_with(result)
    with pytest.raises(LLMError):
        await c.answer("q", [repo("a/b")])


async def test_rate_limit_becomes_llm_error():
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    err = groq.RateLimitError("rate limited", response=httpx.Response(429, request=request), body=None)
    c, _ = client_with(err)
    with pytest.raises(LLMError, match="rate limit"):
        await c.answer("q", [repo("a/b")])
