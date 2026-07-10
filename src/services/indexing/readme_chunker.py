"""Section-aware README chunker.

Adapts the hybrid section strategy from the arxiv ``TextChunker`` to repository
READMEs. Two differences from the original:

1. The size *band* that decides "merge / keep / split" is now configurable via
   constructor params (``min_section_words`` / ``max_section_words``) instead of
   the hardcoded 100 / 800 literals buried in the method.
2. Chunks carry the heading **breadcrumb** as both a text prefix (for embedding
   context) and metadata, and identity is repo-based (repo_id / full_name).
"""

import logging
import re
from typing import List

from src.schemas.indexing.models import ChunkMetadata, ReadmeChunk
from src.services.indexing.markdown_parser import ReadmeSection, parse_readme_sections

logger = logging.getLogger(__name__)


class ReadmeChunker:
    """Chunk a README along heading boundaries with a tunable size band."""

    def __init__(
        self,
        chunk_size: int = 600,
        overlap_size: int = 100,
        min_section_words: int = 100,
        max_section_words: int = 800,
    ):
        """Initialise the chunker.

        :param chunk_size: target words per chunk when *splitting* an oversize section.
        :param overlap_size: overlapping words between split sub-chunks.
        :param min_section_words: sections smaller than this are merged with siblings.
        :param max_section_words: sections larger than this are word-split.
        """
        if overlap_size >= chunk_size:
            raise ValueError("overlap_size must be less than chunk_size")
        if min_section_words >= max_section_words:
            raise ValueError("min_section_words must be less than max_section_words")
        # Splitting emits windows of `chunk_size`; a band ceiling below that would
        # let split chunks exceed the very ceiling that defines "too large".
        if max_section_words < chunk_size:
            raise ValueError("max_section_words must be >= chunk_size")

        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.min_section_words = min_section_words
        self.max_section_words = max_section_words
        logger.info(
            "ReadmeChunker initialised: chunk_size=%d overlap=%d band=[%d, %d]",
            chunk_size, overlap_size, min_section_words, max_section_words,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def chunk_readme(self, full_name: str, repo_id: str, markdown: str) -> List[ReadmeChunk]:
        """Parse `markdown` into sections and chunk along their boundaries.

        Falls back to flat word-based chunking when the README has no usable
        heading structure (e.g. a single long preamble).
        """
        structure = parse_readme_sections(markdown, intro_title=full_name)
        if not structure.sections:
            logger.info("No sections for %s — flat word-based fallback", full_name)
            return self._chunk_flat(full_name, repo_id, markdown)

        chunks: List[ReadmeChunk] = []
        pending_small: List[ReadmeSection] = []

        sections = structure.sections
        for i, section in enumerate(sections):
            words = self._count(section.body)

            if words < self.min_section_words:
                pending_small.append(section)
                next_is_large = (
                    i == len(sections) - 1
                    or self._count(sections[i + 1].body) >= self.min_section_words
                )
                if next_is_large:
                    chunks.extend(self._flush_small(pending_small, repo_id, full_name, len(chunks)))
                    pending_small = []
            elif words <= self.max_section_words:
                chunks.append(self._make_chunk(section.breadcrumb, section.body, section.title,
                                               repo_id, full_name, len(chunks)))
            else:
                chunks.extend(self._split_large(section, repo_id, full_name, len(chunks)))

        if pending_small:
            chunks.extend(self._flush_small(pending_small, repo_id, full_name, len(chunks)))

        logger.info("Chunked README %s -> %d chunks", full_name, len(chunks))
        return chunks

    # ── Internals ─────────────────────────────────────────────────────────────

    # CJK / Hiragana-Katakana / Hangul are not space-delimited, so whitespace
    # splitting undercounts them by orders of magnitude (a 5k-char Chinese section
    # would read as ~1 "word" and never split). Treat each such char as its own
    # token so size thresholds and splitting work for non-Latin READMEs.
    _CJK = "一-鿿぀-ヿ가-힯"
    _TOKEN_RE = re.compile(rf"[{_CJK}]|[^\s{_CJK}]+")
    _CJK_RE = re.compile(rf"[{_CJK}]")

    @classmethod
    def _tokenize(cls, text: str) -> List[str]:
        """Split into size units: one token per CJK char, whitespace-runs for the rest."""
        return cls._TOKEN_RE.findall(text)

    @classmethod
    def _count(cls, text: str) -> int:
        return len(cls._tokenize(text))

    @classmethod
    def _join(cls, tokens: List[str]) -> str:
        """Rejoin tokens: single space between Latin tokens, none around CJK chars."""
        out: List[str] = []
        for i, tok in enumerate(tokens):
            if i and not cls._CJK_RE.match(tok) and not cls._CJK_RE.match(tokens[i - 1]):
                out.append(" ")
            out.append(tok)
        return "".join(out)

    def _make_chunk(
        self, breadcrumb: str, body: str, title: str, repo_id: str, full_name: str,
        index: int, overlap_prev: int = 0, overlap_next: int = 0,
    ) -> ReadmeChunk:
        """Build one chunk, prefixing the breadcrumb onto the embedded text."""
        text = f"{breadcrumb}\n\n{body}" if breadcrumb else body
        return ReadmeChunk(
            text=text,
            metadata=ChunkMetadata(
                chunk_index=index,
                start_char=0,
                end_char=len(text),
                word_count=self._count(text),
                overlap_with_previous=overlap_prev,
                overlap_with_next=overlap_next,
                section_title=title,
                breadcrumb=breadcrumb,
            ),
            repo_id=repo_id,
            full_name=full_name,
        )

    def _flush_small(
        self, small: List[ReadmeSection], repo_id: str, full_name: str, index: int
    ) -> List[ReadmeChunk]:
        """Combine a run of below-floor sections into a single chunk."""
        if not small:
            return []
        body = "\n\n".join(f"{s.breadcrumb}\n\n{s.body}" for s in small)
        titles = [s.title for s in small]
        combined_title = " + ".join(titles[:3]) + (f" + {len(titles) - 3} more" if len(titles) > 3 else "")
        # Breadcrumb already inlined per section above, so pass empty to avoid duplication.
        return [self._make_chunk("", body, combined_title, repo_id, full_name, index)]

    def _split_large(
        self, section: ReadmeSection, repo_id: str, full_name: str, base_index: int
    ) -> List[ReadmeChunk]:
        """Word-split an above-ceiling section into overlapping sub-chunks."""
        tokens = self._tokenize(section.body)
        chunks: List[ReadmeChunk] = []
        step = self.chunk_size - self.overlap_size
        part = 0
        pos = 0
        while pos < len(tokens):
            end = min(pos + self.chunk_size, len(tokens))
            body = self._join(tokens[pos:end])
            chunks.append(self._make_chunk(
                section.breadcrumb, body, f"{section.title} (Part {part + 1})",
                repo_id, full_name, base_index + part,
                overlap_prev=self.overlap_size if pos > 0 else 0,
                overlap_next=self.overlap_size if end < len(tokens) else 0,
            ))
            part += 1
            if end >= len(tokens):
                break
            pos += step
        return chunks

    def _chunk_flat(self, full_name: str, repo_id: str, text: str) -> List[ReadmeChunk]:
        """Fallback: structure-free overlapping word windows over the whole README."""
        flat = ReadmeSection(title=full_name, breadcrumb=full_name, level=0, body=text.strip())
        if not flat.body:
            return []
        return self._split_large(flat, repo_id, full_name, 0)
