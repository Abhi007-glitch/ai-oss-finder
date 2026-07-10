"""OpenSearch index configuration for repo README chunks (hybrid BM25 + vector)."""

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
            "language": {"type": "keyword"},
            "quality_tier": {"type": "keyword"},
            "combined_score": {"type": "float"},
            "current_stars": {"type": "integer"},
            "indexed_at": {"type": "date"},
        },
    },
}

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
