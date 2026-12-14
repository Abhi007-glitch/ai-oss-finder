"""Contributor count now comes from GraphQL `mentionableUsers` (HLD C1).

The REST `/contributors` call cost 1 request/repo — half the entire Core REST
budget — for a signal that saturates at 20 and only feeds the `quality_tier`
label, never `combined_score`. `mentionableUsers` rides the existing batch free.
"""

from types import SimpleNamespace

from github_ingestion.enrichment import _build_enrich_query, _parse_enrich_node


def _repo(full_name="owner/repo"):
    return SimpleNamespace(full_name=full_name, languages_breakdown={"Go": 1})


def test_query_requests_mentionable_users():
    query = _build_enrich_query([_repo()])
    assert "mentionableUsers { totalCount }" in query


def test_parses_mentionable_users_into_contributors_count():
    node = {"databaseId": 1, "mentionableUsers": {"totalCount": 42}}
    assert _parse_enrich_node(node)["contributors_count"] == 42


def test_missing_mentionable_users_yields_none():
    # Absent (e.g. partial GraphQL error) must not become 0 — that would look
    # like a real "no contributors" signal to the scorer.
    assert _parse_enrich_node({"databaseId": 1})["contributors_count"] is None


def test_no_contributors_rest_fanout_remains():
    """The REST fan-out is gone; only the README fan-out should be left."""
    import github_ingestion.enrichment as enrichment

    assert not hasattr(enrichment, "_fetch_contributor_counts")
    assert hasattr(enrichment, "_fetch_readmes")
