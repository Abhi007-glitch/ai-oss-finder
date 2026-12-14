"""/search and /ask with the retriever and LLM replaced by fakes (no services needed)."""

import pytest
from fastapi.testclient import TestClient
from src.config import Settings
from src.dependencies import get_app_settings, get_llm, get_retriever
from src.main import app
from src.services.llm.base import AskResult, LLMError, Recommendation
from src.services.rag.retriever import Evidence, RankedRepo, RetrievalResult


def ranked(name, score=0.9):
    return RankedRepo(
        repo_id=name, full_name=name, final_score=score, relevance_norm=1.0, quality=0.5,
        url=f"https://github.com/{name}", stars=1000, language="Python",
        evidence=[Evidence(doc_type="readme_chunk", section_title="Intro", text="x" * 1000, score=0.03)],
    )


class FakeRetriever:
    def __init__(self, repos=None, fail=False):
        self.repos = repos or []
        self.fail = fail
        self.kwargs = None

    async def retrieve(self, query, top_k, **kwargs):
        if self.fail:
            raise ConnectionError("opensearch down")
        self.kwargs = dict(kwargs, top_k=top_k)
        return RetrievalResult(repos=self.repos[:top_k], search_mode="hybrid")


class FakeLLM:
    def __init__(self, fail=False):
        self.fail = fail
        self.called = False

    async def answer(self, query, repos):
        self.called = True
        if self.fail:
            raise LLMError("no credentials")
        return AskResult(
            answer=f"Use [{repos[0].full_name}].",
            recommendations=[Recommendation(full_name=repos[0].full_name, reason="best fit")],
            confidence="high",
            model="openai/gpt-oss-120b",
        )


@pytest.fixture
def client():
    # No `with`: the lifespan (real DB/OpenSearch clients) does not run.
    yield TestClient(app)
    app.dependency_overrides.clear()


def use(retriever=None, llm=None):
    app.dependency_overrides[get_retriever] = lambda: retriever or FakeRetriever()
    app.dependency_overrides[get_llm] = lambda: llm or FakeLLM()
    app.dependency_overrides[get_app_settings] = lambda: Settings()


def test_search_returns_ranked_repos_with_trimmed_snippets(client):
    fake = FakeRetriever([ranked("a/one"), ranked("b/two", 0.5)])
    use(retriever=fake)
    resp = client.post("/api/v1/search", json={"query": "vector db", "top_k": 5, "filters": {"language": "Rust", "min_stars": 10}})
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 2 and data["search_mode"] == "hybrid"
    assert [r["full_name"] for r in data["repos"]] == ["a/one", "b/two"]
    assert len(data["repos"][0]["evidence"][0]["snippet"]) <= 401
    assert fake.kwargs["language"] == "Rust" and fake.kwargs["min_stars"] == 10 and fake.kwargs["top_k"] == 5


def test_search_validates_query(client):
    use()
    assert client.post("/api/v1/search", json={"query": ""}).status_code == 422


def test_search_backend_down_is_503(client):
    use(retriever=FakeRetriever(fail=True))
    assert client.post("/api/v1/search", json={"query": "anything"}).status_code == 503


def test_ask_happy_path(client):
    use(retriever=FakeRetriever([ranked("a/one"), ranked("b/two")]))
    resp = client.post("/api/v1/ask", json={"query": "what should I use?"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["answer"] == "Use [a/one]."
    assert data["recommendations"] == [{"full_name": "a/one", "url": "https://github.com/a/one", "reason": "best fit"}]
    assert len(data["repos_considered"]) == 2 and data["model"] == "openai/gpt-oss-120b"


def test_ask_with_no_hits_skips_llm(client):
    llm = FakeLLM()
    use(retriever=FakeRetriever([]), llm=llm)
    resp = client.post("/api/v1/ask", json={"query": "best pizza recipe"})
    assert resp.status_code == 200
    assert resp.json()["recommendations"] == []
    assert not llm.called


def test_ask_llm_failure_is_502_with_retrieved_repos(client):
    use(retriever=FakeRetriever([ranked("a/one")]), llm=FakeLLM(fail=True))
    resp = client.post("/api/v1/ask", json={"query": "q?"})
    assert resp.status_code == 502
    detail = resp.json()["detail"]
    assert "no credentials" in detail["error"]
    assert [r["full_name"] for r in detail["repos_considered"]] == ["a/one"]
