"""Tests for the Phase 3 embed-and-index service (mocked Jina + OpenSearch)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from src.services.indexing.readme_indexer import ReadmeIndexingService

REPO_META = {
    "repo_id": "id-1",
    "full_name": "owner/repo",
    "description": "a tool",
    "domain_tags": ["llm"],
    "language": "Python",
    "quality_tier": "STABLE",
    "combined_score": 12.5,
    "current_stars": 100,
}
CHUNKS = [
    {"chunk_index": 0, "text": "intro", "section_title": "Overview", "breadcrumb": "owner/repo", "word_count": 1},
    {"chunk_index": 1, "text": "install", "section_title": "Install", "breadcrumb": "Install", "word_count": 1},
]


def _service(embeddings):
    emb = AsyncMock()
    emb.embed_passages = AsyncMock(return_value=embeddings)
    os_client = MagicMock()
    os_client.delete_repo_chunks.return_value = 0
    os_client.bulk_index_chunks.return_value = {"success": len(embeddings), "failed": 0}
    return ReadmeIndexingService(emb, os_client), emb, os_client


def test_index_repo_builds_docs_and_indexes():
    svc, emb, os_client = _service([[0.1] * 1024, [0.2] * 1024])
    stats = asyncio.run(svc.index_repo(REPO_META, CHUNKS))

    assert stats == {"chunks_indexed": 2, "embeddings_generated": 2, "errors": 0}
    os_client.delete_repo_chunks.assert_called_once_with("id-1")     # replace-before-index
    docs = os_client.bulk_index_chunks.call_args[0][0]
    assert len(docs) == 2
    assert docs[0]["repo_id"] == "id-1" and docs[0]["full_name"] == "owner/repo"
    assert docs[0]["domain_tags"] == ["llm"]
    assert len(docs[0]["embedding"]) == 1024
    assert docs[0]["embedding_model"] == "jina-embeddings-v3"


def test_empty_chunks_clears_index_no_embed():
    svc, emb, os_client = _service([])
    stats = asyncio.run(svc.index_repo(REPO_META, []))

    assert stats == {"chunks_indexed": 0, "embeddings_generated": 0, "errors": 0}
    emb.embed_passages.assert_not_called()            # don't call Jina with nothing
    os_client.delete_repo_chunks.assert_called_once_with("id-1")
    os_client.bulk_index_chunks.assert_not_called()


def test_embedding_count_mismatch_is_an_error():
    svc, emb, os_client = _service([[0.1] * 1024])     # 1 embedding for 2 chunks
    stats = asyncio.run(svc.index_repo(REPO_META, CHUNKS))

    assert stats["errors"] == 1
    assert stats["chunks_indexed"] == 0
    os_client.bulk_index_chunks.assert_not_called()    # never index a mismatch
