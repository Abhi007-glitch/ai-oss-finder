import uuid
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from src.services.rag import retriever as retriever_mod
from src.services.rag.retriever import (
    EXTRA_HIT_BONUS,
    MAX_EXTRA_HITS,
    RepoRetriever,
    _pick_evidence,
    group_and_rank,
)

A, B, C = (str(uuid.uuid4()) for _ in range(3))


def hit(repo_id, score, name=None, doc_type="readme_chunk", combined=1.0, title="Intro", text="text"):
    return {
        "repo_id": repo_id,
        "full_name": name or f"owner/{repo_id[:6]}",
        "score": score,
        "doc_type": doc_type,
        "combined_score": combined,
        "section_title": title,
        "chunk_text": text,
    }


# ── group_and_rank ────────────────────────────────────────────────────────────


def test_groups_hits_into_one_result_per_repo():
    hits = [hit(A, 0.03), hit(A, 0.02), hit(B, 0.025), hit(A, 0.01)]
    repos = group_and_rank(hits, alpha=1.0, chunks_per_repo=3)
    assert sorted(r.repo_id for r in repos) == sorted([A, B])


def test_extra_hit_bonus_is_capped():
    many = [hit(A, 0.02)] + [hit(A, 0.001) for _ in range(10)]
    (repo,) = group_and_rank(many, alpha=1.0, chunks_per_repo=3)
    assert repo.relevance == pytest.approx(0.02 * (1 + EXTRA_HIT_BONUS * MAX_EXTRA_HITS))


def test_alpha_one_ranks_by_relevance_only():
    hits = [hit(A, 0.03, combined=0.1), hit(B, 0.01, combined=50.0)]
    repos = group_and_rank(hits, alpha=1.0, chunks_per_repo=1)
    assert [r.repo_id for r in repos] == [A, B]


def test_alpha_zero_ranks_by_quality_only():
    hits = [hit(A, 0.03, combined=0.1), hit(B, 0.01, combined=50.0)]
    repos = group_and_rank(hits, alpha=0.0, chunks_per_repo=1)
    assert [r.repo_id for r in repos] == [B, A]


def test_blend_normalizes_both_terms():
    # combined_score is unbounded; without normalization B's 50.0 would swamp relevance.
    hits = [hit(A, 0.03, combined=0.1), hit(B, 0.01, combined=50.0), hit(C, 0.02, combined=25.0)]
    repos = {r.repo_id: r for r in group_and_rank(hits, alpha=0.7, chunks_per_repo=1)}
    assert repos[A].final_score == pytest.approx(0.7 * 1.0 + 0.3 * 0.0)
    assert repos[B].final_score == pytest.approx(0.7 * 0.0 + 0.3 * 1.0)
    assert all(0.0 <= r.final_score <= 1.0 for r in repos.values())


def test_single_repo_and_equal_scores_normalize_to_one():
    (only,) = group_and_rank([hit(A, 0.02)], alpha=0.7, chunks_per_repo=1)
    assert only.final_score == pytest.approx(1.0)
    tied = group_and_rank([hit(A, 0.02, combined=3.0), hit(B, 0.02, combined=3.0)], alpha=0.5, chunks_per_repo=1)
    assert all(r.final_score == pytest.approx(1.0) for r in tied)


def test_missing_combined_score_counts_as_weakest():
    hits = [hit(A, 0.02, combined=None), hit(B, 0.02, combined=5.0), hit(C, 0.02, combined=10.0)]
    repos = {r.repo_id: r for r in group_and_rank(hits, alpha=0.0, chunks_per_repo=1)}
    assert repos[A].quality == pytest.approx(0.0)


def test_functional_summary_hit_outranks_equal_readme_hit():
    hits = [hit(A, 0.02, doc_type="readme_chunk"), hit(B, 0.02, doc_type="functional_summary")]
    repos = group_and_rank(hits, alpha=1.0, chunks_per_repo=1)
    assert [r.repo_id for r in repos] == [B, A]


def test_summary_weights_order_functional_over_technical_over_readme():
    hits = [
        hit(A, 0.02, doc_type="readme_chunk"),
        hit(B, 0.02, doc_type="technical_summary"),
        hit(C, 0.02, doc_type="functional_summary"),
    ]
    repos = group_and_rank(hits, alpha=1.0, chunks_per_repo=1)
    assert [r.repo_id for r in repos] == [C, B, A]


def test_doc_type_weights_override_and_disable():
    hits = [hit(A, 0.021, doc_type="readme_chunk"), hit(B, 0.02, doc_type="functional_summary")]
    # Weighted by default: 0.02 * 1.5 beats 0.021.
    assert group_and_rank(hits, alpha=1.0, chunks_per_repo=1)[0].repo_id == B
    # Empty mapping = no weighting: raw scores decide.
    assert group_and_rank(hits, alpha=1.0, chunks_per_repo=1, doc_type_weights={})[0].repo_id == A


def test_weighting_does_not_reorder_evidence():
    hits = [hit(A, 0.03, doc_type="readme_chunk", title="R"), hit(A, 0.025, doc_type="technical_summary", title="T")]
    (repo,) = group_and_rank(hits, alpha=1.0, chunks_per_repo=2)
    assert [e.section_title for e in repo.evidence] == ["R", "T"]


def test_empty_hits():
    assert group_and_rank([], alpha=0.7, chunks_per_repo=3) == []


# ── _pick_evidence ────────────────────────────────────────────────────────────


def test_evidence_keeps_top_n_by_score():
    hits = [hit(A, s, title=f"s{s}") for s in (0.01, 0.04, 0.02, 0.03)]
    ev = _pick_evidence(hits, 2)
    assert [e.section_title for e in ev] == ["s0.04", "s0.03"]


def test_evidence_includes_functional_summary_when_it_matched():
    hits = [hit(A, 0.04), hit(A, 0.03), hit(A, 0.02), hit(A, 0.001, doc_type="functional_summary", title="Functional summary")]
    ev = _pick_evidence(hits, 3)
    assert len(ev) == 3
    assert ev[-1].doc_type == "functional_summary"


# ── RepoRetriever.retrieve ────────────────────────────────────────────────────


class FakeOpenSearch:
    build_filter_clauses = staticmethod(lambda *a, **k: [])

    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search_hybrid(self, query, query_vector, filters, size):
        self.calls.append({"query_vector": query_vector, "size": size})
        return self.hits


class FakeEmbeddings:
    def __init__(self, fail=False):
        self.fail = fail

    async def embed_query(self, query):
        if self.fail:
            raise RuntimeError("jina down")
        return [0.1] * 4


class FakeDB:
    @contextmanager
    def get_session(self):
        yield object()


def row(repo_id, name, archived=False):
    return SimpleNamespace(
        id=uuid.UUID(repo_id), full_name=name, url=f"https://github.com/{name}", description="d",
        functional_summary="fs", technical_summary="ts", current_stars=100, language="Python", license_name="MIT",
        pushed_at=None, activity_status="active", latest_release_tag="v1", quality_tier="STABLE",
        is_archived=archived,
    )


@pytest.fixture
def fake_repo_rows(monkeypatch):
    rows = {}

    class FakeRepoRepository:
        def __init__(self, session):
            pass

        def get_by_ids(self, ids):
            return [rows[str(i)] for i in ids if str(i) in rows]

    monkeypatch.setattr(retriever_mod, "RepoRepository", FakeRepoRepository)
    return rows


async def test_retrieve_hybrid_attaches_metadata_and_skips_archived(fake_repo_rows):
    fake_repo_rows[A] = row(A, "o/a")
    fake_repo_rows[B] = row(B, "o/b", archived=True)
    os_ = FakeOpenSearch([hit(A, 0.03, name="o/a"), hit(B, 0.02, name="o/b")])
    r = RepoRetriever(os_, FakeEmbeddings(), FakeDB(), candidate_chunks=50)

    result = await r.retrieve("q", top_k=5)

    assert result.search_mode == "hybrid"
    assert os_.calls[0]["query_vector"] is not None and os_.calls[0]["size"] == 50
    assert [x.full_name for x in result.repos] == ["o/a"]
    assert result.repos[0].url == "https://github.com/o/a"

    with_archived = await r.retrieve("q", top_k=5, include_archived=True)
    assert {x.full_name for x in with_archived.repos} == {"o/a", "o/b"}


async def test_retrieve_falls_back_to_bm25_when_embedding_fails(fake_repo_rows):
    fake_repo_rows[A] = row(A, "o/a")
    os_ = FakeOpenSearch([hit(A, 5.0, name="o/a")])
    result = await RepoRetriever(os_, FakeEmbeddings(fail=True), FakeDB()).retrieve("q", top_k=5)
    assert result.search_mode == "bm25"
    assert os_.calls[0]["query_vector"] is None
    assert len(result.repos) == 1


async def test_retrieve_skips_repos_missing_from_postgres(fake_repo_rows):
    fake_repo_rows[A] = row(A, "o/a")
    os_ = FakeOpenSearch([hit(A, 0.03), hit(B, 0.04)])  # B is a stale index doc
    result = await RepoRetriever(os_, FakeEmbeddings(), FakeDB()).retrieve("q", top_k=5)
    assert [x.repo_id for x in result.repos] == [A]


async def test_retrieve_truncates_to_top_k(fake_repo_rows):
    ids = [str(uuid.uuid4()) for _ in range(6)]
    for i in ids:
        fake_repo_rows[i] = row(i, f"o/{i[:4]}")
    os_ = FakeOpenSearch([hit(i, 0.01 * (n + 1)) for n, i in enumerate(ids)])
    result = await RepoRetriever(os_, FakeEmbeddings(), FakeDB()).retrieve("q", top_k=2)
    assert len(result.repos) == 2


def test_hybrid_rank_uses_raw_fused_score_not_weighted_relevance():
    # B wins on final score (summary weight) but A has the higher raw fused score.
    hits = [hit(A, 0.021, doc_type="readme_chunk"), hit(B, 0.02, doc_type="functional_summary")]
    repos = {r.repo_id: r for r in group_and_rank(hits, alpha=1.0, chunks_per_repo=1)}
    assert (repos[A].hybrid_rank, repos[B].hybrid_rank) == (1, 2)
    assert repos[B].final_score > repos[A].final_score
    assert repos[A].hybrid_score == 0.021
