"""Tests for README signal extraction (badges, demo link, comparison, deps)."""

from src.services.indexing.markdown_parser import parse_readme_sections
from src.services.indexing.readme_signals import extract_readme_signals

WITH_SIGNALS = """\
# Tool

[![PyPI](https://img.shields.io/pypi/v/x.svg)](https://pypi.org/x)

Try the [live demo](https://huggingface.co/spaces/org/tool).

## Installation
```bash
pip install torch==2.1 transformers
pip install -r requirements.txt
```

## Comparison with alternatives
We are faster than the others.
"""

PLAIN = """\
# Tool

A small utility with no badges, demos, comparisons or install commands.
"""


def _signals(md):
    return extract_readme_signals(md, parse_readme_sections(md))


def test_badges_harvested():
    sig = _signals(WITH_SIGNALS)
    assert sig.badge_info["count"] >= 1
    assert any("shields.io" in item["url"] for item in sig.badge_info["items"])


def test_demo_link_detected():
    assert _signals(WITH_SIGNALS).has_demo_link is True
    assert _signals(PLAIN).has_demo_link is False


def test_comparison_section_detected():
    assert _signals(WITH_SIGNALS).has_comparison is True
    assert _signals(PLAIN).has_comparison is False


def test_deps_extracted_and_filtered():
    deps = _signals(WITH_SIGNALS).detected_deps
    assert deps == ["torch", "transformers"]      # version stripped, order kept
    assert "requirements.txt" not in deps          # -r file argument filtered
    assert "-r" not in deps                        # flags filtered


def test_plain_readme_has_no_signals():
    sig = _signals(PLAIN)
    assert sig.badge_info["count"] == 0
    assert sig.detected_deps == []
    assert sig.has_demo_link is False
    assert sig.has_comparison is False
