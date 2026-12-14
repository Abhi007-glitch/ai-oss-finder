from src.config import Settings
from src.services.opensearch.client import OpenSearchClient

VEC = [0.1, 0.2, 0.3]


def make_client():
    return OpenSearchClient(host="http://localhost:9200", settings=Settings())


def test_filter_clauses():
    clauses = OpenSearchClient.build_filter_clauses(
        language="Rust", use_domain=["search"], quality_tier=["STABLE"], min_stars=1000
    )
    assert {"term": {"language": "Rust"}} in clauses
    assert {"terms": {"use_domain": ["search"]}} in clauses
    assert {"terms": {"quality_tier": ["STABLE"]}} in clauses
    assert {"range": {"current_stars": {"gte": 1000}}} in clauses
    assert OpenSearchClient.build_filter_clauses() == []


def test_bm25_body_filters_inside_bool():
    filters = [{"term": {"language": "Go"}}]
    body = make_client().build_search_body("vector db", None, filters, size=20)
    assert body["size"] == 20
    assert body["query"]["bool"]["filter"] == filters
    assert body["query"]["bool"]["must"]["multi_match"]["query"] == "vector db"
    assert "post_filter" not in body
    assert body["_source"] == {"excludes": ["embedding"]}


def test_hybrid_body_without_filters():
    body = make_client().build_search_body("q", VEC, [], size=50)
    bm25, knn = body["query"]["hybrid"]["queries"]
    assert "multi_match" in bm25["bool"]["must"]
    assert knn["knn"]["embedding"] == {"vector": VEC, "k": 50}
    assert "post_filter" not in body


def test_hybrid_body_puts_filters_in_post_filter_and_oversamples():
    # nmslib rejects filters inside knn, so they must not appear there.
    filters = [{"range": {"current_stars": {"gte": 5}}}]
    body = make_client().build_search_body("q", VEC, filters, size=50)
    knn = body["query"]["hybrid"]["queries"][1]["knn"]["embedding"]
    assert "filter" not in knn
    assert knn["k"] == 150
    assert body["post_filter"] == {"bool": {"filter": filters}}


class FakeOS:
    def __init__(self):
        self.calls = []

    def search(self, index, body, params):
        self.calls.append(params)
        return {"hits": {"hits": [{"_source": {"repo_id": "r", "chunk_text": "t"}, "_score": 0.5}]}}


def test_search_hybrid_uses_rrf_pipeline_only_with_vector():
    client = make_client()
    client.client = FakeOS()

    hits = client.search_hybrid("q", VEC)
    assert client.client.calls[-1] == {"search_pipeline": client.settings.opensearch.rrf_pipeline_name}
    assert hits == [{"repo_id": "r", "chunk_text": "t", "score": 0.5}]

    client.search_hybrid("q", None)
    assert client.client.calls[-1] == {}
