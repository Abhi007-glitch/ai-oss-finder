"""Tests for the markdown->sections parser and the section-aware ReadmeChunker."""

from src.services.indexing.markdown_parser import parse_readme_sections
from src.services.indexing.readme_chunker import ReadmeChunker

# A README that exercises: preamble, badge, nested headings, and a fenced code
# block whose leading '#' must NOT be read as a heading.
SAMPLE = """\
# ChatTTS

[![PyPI](https://img.shields.io/pypi/v/ChatTTS.svg)](https://pypi.org/project/ChatTTS)

A text-to-speech model.

## Get Started
### Install requirements
#### Install from conda
```bash
# this is a comment, not a heading
conda create -n chattts python=3.11
```
"""


def _section(structure, breadcrumb):
    return next((s for s in structure.sections if s.breadcrumb == breadcrumb), None)


# ── Parser ───────────────────────────────────────────────────────────────────

def test_parser_builds_breadcrumb_path():
    structure = parse_readme_sections(SAMPLE)
    leaf = _section(structure, "ChatTTS > Get Started > Install requirements > Install from conda")
    assert leaf is not None
    assert leaf.title == "Install from conda"
    assert leaf.level == 4


def test_parser_ignores_hash_inside_code_fence():
    structure = parse_readme_sections(SAMPLE)
    # The '# this is a comment' line must not have produced its own section.
    assert all("comment" not in s.title for s in structure.sections)
    leaf = _section(structure, "ChatTTS > Get Started > Install requirements > Install from conda")
    assert "conda create" in leaf.body  # fenced body preserved on its owning section


def test_parser_strips_badges_but_harvests_them():
    structure = parse_readme_sections(SAMPLE)
    intro = _section(structure, "ChatTTS")
    assert "A text-to-speech model." in intro.body
    assert "img.shields.io" not in intro.body          # stripped from prose
    assert any("shields.io" in url for _, url in structure.badges)  # harvested


def test_parser_empty_returns_no_sections():
    assert parse_readme_sections("   ").sections == []


# ── Chunker band (the configurable-threshold refactor) ───────────────────────

def _md(small_w, mid_w, big_w):
    return (
        f"## Tiny\n{' '.join(['w'] * small_w)}\n\n"
        f"## Medium\n{' '.join(['w'] * mid_w)}\n\n"
        f"## Big\n{' '.join(['w'] * big_w)}\n"
    )


def test_band_thresholds_drive_merge_keep_split():
    chunker = ReadmeChunker(chunk_size=10, overlap_size=2, min_section_words=5, max_section_words=20)
    chunks = chunker.chunk_readme("o/r", "id-1", _md(small_w=3, mid_w=10, big_w=40))

    titles = [c.metadata.section_title for c in chunks]
    assert "Tiny" in titles                              # below floor -> merged chunk kept
    assert "Medium" in titles                            # within band -> single chunk
    assert sum(t.startswith("Big (Part") for t in titles) >= 2  # above ceiling -> split


def test_band_is_configurable_same_input_different_shape():
    md = _md(small_w=8, mid_w=8, big_w=8)  # every section is 8 words

    keep_whole = ReadmeChunker(chunk_size=10, overlap_size=2, min_section_words=1, max_section_words=100)
    split_all = ReadmeChunker(chunk_size=4, overlap_size=1, min_section_words=1, max_section_words=5)

    # With a wide band, each 8-word section stays a single chunk (3 total).
    assert len(keep_whole.chunk_readme("o/r", "id", md)) == 3
    # With a low ceiling, the same sections get word-split into more chunks.
    assert len(split_all.chunk_readme("o/r", "id", md)) > 3


def test_breadcrumb_prefixed_onto_chunk_text():
    chunker = ReadmeChunker(min_section_words=1, max_section_words=1000)
    md = "## Get Started\n### Quick Start\nrun the app now\n"
    chunks = chunker.chunk_readme("o/r", "id", md)
    chunk = next(c for c in chunks if c.metadata.section_title == "Quick Start")
    assert chunk.text.startswith("Get Started > Quick Start\n\n")
    assert chunk.metadata.breadcrumb == "Get Started > Quick Start"


def test_invalid_band_raises():
    import pytest

    with pytest.raises(ValueError):
        ReadmeChunker(min_section_words=800, max_section_words=100)


def test_max_below_chunk_size_raises():
    import pytest

    with pytest.raises(ValueError):
        ReadmeChunker(chunk_size=600, min_section_words=10, max_section_words=100)


# ── Setext headings (Fix #7) ─────────────────────────────────────────────────

def test_setext_headings_parsed():
    md = "ChatTTS\n=======\nintro text here\n\nGoals\n-----\nbe fast\n"
    structure = parse_readme_sections(md)
    goals = _section(structure, "ChatTTS > Goals")
    assert goals is not None
    assert goals.title == "Goals" and goals.level == 2
    assert "be fast" in goals.body
    assert "intro text here" in _section(structure, "ChatTTS").body


def test_thematic_break_not_treated_as_setext():
    # '---' after a *blank* line is a horizontal rule, not an h2 underline.
    md = "Some paragraph.\n\n---\n\nMore text.\n"
    structure = parse_readme_sections(md)
    assert len(structure.sections) == 1               # no heading created
    assert "More text" in structure.sections[0].body


# ── CJK tokenizing (Fix #3) ──────────────────────────────────────────────────

def test_cjk_section_splits_and_rejoins_without_spaces():
    chunker = ReadmeChunker(chunk_size=10, overlap_size=2, min_section_words=5, max_section_words=10)
    md = "## 中文\n" + ("文" * 50) + "\n"
    chunks = chunker.chunk_readme("o/r", "id", md)

    # 50 CJK "tokens" exceed the ceiling of 10 -> must split into several parts.
    assert sum(c.metadata.section_title.startswith("中文 (Part") for c in chunks) >= 2
    # Rejoined CJK must stay contiguous (no spaces inserted between characters).
    body_chunk = next(c for c in chunks if "文文" in c.text)
    assert "文 文" not in body_chunk.text
