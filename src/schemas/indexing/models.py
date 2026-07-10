from typing import Optional

from pydantic import BaseModel


class ChunkMetadata(BaseModel):
    """Metadata for a text chunk."""

    chunk_index: int
    start_char: int
    end_char: int
    word_count: int
    overlap_with_previous: int
    overlap_with_next: int
    section_title: Optional[str] = None
    # Full heading path, e.g. "Get Started > Install requirements > conda".
    # section_title holds the leaf heading; breadcrumb holds the whole path.
    breadcrumb: Optional[str] = None


class TextChunk(BaseModel):
    """A chunk of text with metadata."""

    text: str
    metadata: ChunkMetadata
    arxiv_id: str
    paper_id: str


class ReadmeChunk(BaseModel):
    """A chunk of a repository README with metadata."""

    text: str
    metadata: ChunkMetadata
    repo_id: str
    full_name: str
