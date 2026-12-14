"""Language breakdown is fetched once (first enrichment) and never refreshed.

`languages(first: 20)` is the most expensive block in the enrichment query
(~20 GraphQL nodes/repo), while a repo's language mix is near-static — so it
rides the first enrichment batch only. See docs/hld-ingestion-scalability.md (C4).
"""

from types import SimpleNamespace

from github_ingestion.enrichment import _build_enrich_query, _parse_enrich_node


def _repo(full_name="owner/repo", languages_breakdown=None):
    return SimpleNamespace(full_name=full_name, languages_breakdown=languages_breakdown)


# ── Query construction ───────────────────────────────────────────────────────

def test_languages_requested_when_missing():
    query = _build_enrich_query([_repo(languages_breakdown=None)])
    assert "languages(first: 20)" in query


def test_languages_requested_when_empty_dict():
    # An empty dict means "never successfully fetched", so retry it.
    query = _build_enrich_query([_repo(languages_breakdown={})])
    assert "languages(first: 20)" in query


def test_languages_skipped_when_already_stored():
    query = _build_enrich_query([_repo(languages_breakdown={"Python": 123})])
    assert "languages(first: 20)" not in query
    # The rest of the enrichment fields must still be requested.
    assert "releases(first: 1" in query
    assert "closedIssues" in query


def test_mixed_batch_requests_languages_only_where_needed():
    query = _build_enrich_query([
        _repo("a/one", languages_breakdown={"Go": 1}),   # r0 — has it
        _repo("b/two", languages_breakdown=None),        # r1 — needs it
    ])
    r0, r1 = query.split("r1:")[0], "r1:" + query.split("r1:")[1]
    assert "languages(first: 20)" not in r0
    assert "languages(first: 20)" in r1


# ── Parsing ──────────────────────────────────────────────────────────────────

def test_parse_returns_none_when_languages_absent():
    # Not requested this pass -> None, so the caller leaves stored data alone.
    assert _parse_enrich_node({"databaseId": 1})["languages_breakdown"] is None


def test_parse_returns_dict_when_languages_present():
    node = {
        "databaseId": 1,
        "languages": {"edges": [
            {"size": 900, "node": {"name": "Python"}},
            {"size": 100, "node": {"name": "Cuda"}},
        ]},
    }
    assert _parse_enrich_node(node)["languages_breakdown"] == {"Python": 900, "Cuda": 100}


def test_parse_returns_empty_dict_when_repo_has_no_languages():
    # Requested and genuinely empty -> {} (distinct from None).
    node = {"databaseId": 1, "languages": {"edges": []}}
    assert _parse_enrich_node(node)["languages_breakdown"] == {}
