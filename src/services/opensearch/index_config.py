"""OpenSearch index configuration for repo README chunks (hybrid BM25 + vector)."""

from typing import Any, Dict


def build_repo_chunks_mapping(dimensions: int = 1024) -> Dict[str, Any]:
    """Index mapping for a given vector width.

    Width comes from `OpenSearchSettings.vector_dimension` — a single global
    value, deliberately independent of the capacity profile. A knn_vector
    dimension is baked into the mapping at creation and **cannot be changed in
    place**, so tying it to a profile would make switching profiles a
    destructive reindex + full re-embed rather than a safe toggle.
    """
    mapping = dict(REPO_CHUNKS_MAPPING)
    mapping["mappings"] = dict(mapping["mappings"])
    props = dict(mapping["mappings"]["properties"])
    embedding = dict(props["embedding"])
    embedding["dimension"] = dimensions
    props["embedding"] = embedding
    mapping["mappings"]["properties"] = props
    return mapping


# Mapping for one document per README chunk, with denormalized repo metadata for
# filtering/boosting and a knn_vector field for semantic search.
REPO_CHUNKS_MAPPING = {
    "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0,
        "index.knn": True,
        "index.knn.space_type": "cosinesimil",
        "analysis": {
            "analyzer": {
                "standard_analyzer": {"type": "standard", "stopwords": "_english_"},
                "text_analyzer": {"type": "custom", "tokenizer": "standard", "filter": ["lowercase", "stop", "snowball"]},
            }
        },
    },
    "mappings": {
        "dynamic": "strict",
        "properties": {
            # Chunk identity / content
            "repo_id": {"type": "keyword"},
            "full_name": {"type": "keyword"},
            "chunk_index": {"type": "integer"},
            "chunk_text": {
                "type": "text",
                "analyzer": "text_analyzer",
                "fields": {"keyword": {"type": "keyword", "ignore_above": 256}},
            },
            # What this document embeds: a README chunk or one of the LLM
            # summaries (see DOC_TYPE_* below). Lets search target or weight them.
            "doc_type": {"type": "keyword"},
            "section_title": {"type": "keyword"},
            "breadcrumb": {"type": "text", "analyzer": "text_analyzer"},
            "word_count": {"type": "integer"},
            "embedding": {
                "type": "knn_vector",
                "dimension": 1024,  # Jina v3
                "method": {
                    "name": "hnsw",
                    "space_type": "cosinesimil",
                    "engine": "nmslib",
                    "parameters": {"ef_construction": 512, "m": 16},
                },
            },
            "embedding_model": {"type": "keyword"},
            # Denormalized repo metadata (for filters / boosting at query time)
            "description": {"type": "text", "analyzer": "text_analyzer"},
            "domain_tags": {"type": "keyword"},
            # LLM-assigned application domains (github_repos.use_domain), for filtering.
            "use_domain": {"type": "keyword"},
            "language": {"type": "keyword"},
            "quality_tier": {"type": "keyword"},
            "combined_score": {"type": "float"},
            "current_stars": {"type": "integer"},
            "indexed_at": {"type": "date"},
        },
    },
}

DOC_TYPE_README_CHUNK = "readme_chunk"
DOC_TYPE_TECHNICAL_SUMMARY = "technical_summary"
DOC_TYPE_FUNCTIONAL_SUMMARY = "functional_summary"
SUMMARY_DOC_TYPES = (DOC_TYPE_TECHNICAL_SUMMARY, DOC_TYPE_FUNCTIONAL_SUMMARY)

# Fields added after the index was first created. The mapping is "strict", so
# these must be put onto an existing index before any document can carry them;
# adding plain fields is allowed in place (unlike changing the vector dimension).
ADDED_FIELDS = ("doc_type", "use_domain")

HYBRID_RRF_PIPELINE = {
    "id": "hybrid-rrf-pipeline",
    "description": "Post processor for hybrid RRF search over repo chunks",
    "phase_results_processors": [
        {
            "score-ranker-processor": {
                "combination": {
                    "technique": "rrf",  # Reciprocal Rank Fusion
                    "rank_constant": 60,  # RRF formula: 1/(k+rank)
                }
            }
        }
    ],
}
