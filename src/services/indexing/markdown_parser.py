"""Thin markdown -> sections parser for README chunking.

Produces the same heading tree GitHub's README outline button renders, but
derived locally from the raw markdown (no scraping of the GitHub UI). The output
feeds :class:`ReadmeChunker`, which chunks along these section boundaries.

Scope is deliberately small: split into sections, drop badge/image noise, and be
code-fence aware so a ``#`` inside a code block is never mistaken for a heading.
"""

import re
from dataclasses import dataclass, field
from typing import List, Tuple

# ATX heading: 1-6 leading '#', a space, then the title. Trailing '#'s are decorative.
_ATX_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
# Fenced code block delimiters: ``` or ~~~ (optionally indented / with a language).
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
# Setext underline: a line of only '=' (h1) or '-' (h2) under a text line.
# Per CommonMark it must directly follow a non-blank line (no blank between),
# which also disambiguates an h2 underline from a '---' thematic break.
_SETEXT_UNDERLINE = re.compile(r"^\s{0,3}(=+|-+)\s*$")
# Markdown image / badge: ![alt](url), often wrapped in a link [![alt](url)](href).
_MD_IMAGE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<url>[^)]+)\)")
# Bare HTML <img ...> tags.
_HTML_IMG = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
# HTML comments (frequently used to hide TOC markers, etc.).
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


@dataclass
class ReadmeSection:
    """A single heading and the prose directly beneath it (excluding children)."""

    title: str          # leaf heading text, e.g. "Install from conda"
    breadcrumb: str     # full path, e.g. "Get Started > Install requirements > Install from conda"
    level: int          # heading depth 1-6 (0 for pre-heading preamble)
    body: str           # cleaned prose under this heading, badges/images stripped


@dataclass
class ReadmeStructure:
    """Parsed README: ordered sections plus harvested side-signals."""

    sections: List[ReadmeSection]
    badges: List[Tuple[str, str]] = field(default_factory=list)  # (alt, url) pairs


def _strip_badges(text: str) -> str:
    """Remove image/badge markup and HTML comments so embeddings see prose only."""
    text = _HTML_COMMENT.sub("", text)
    text = _MD_IMAGE.sub("", text)
    text = _HTML_IMG.sub("", text)
    # Collapse link wrappers left empty after image removal: "[]( ... )" / "[ ]( ... )".
    text = re.sub(r"\[\s*\]\([^)]*\)", "", text)
    # Squash the blank lines the removals leave behind.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_badges(text: str) -> List[Tuple[str, str]]:
    """Harvest (alt, url) for every image/badge — feeds readme_badge_info later."""
    return [(m.group("alt"), m.group("url")) for m in _MD_IMAGE.finditer(text)]


def _build_breadcrumb(stack: List[Tuple[int, str]]) -> str:
    return " > ".join(title for _, title in stack)


def parse_readme_sections(markdown: str, intro_title: str = "Overview") -> ReadmeStructure:
    """Split README markdown into an ordered list of heading-scoped sections.

    Each heading owns only the text between it and the next heading (of any
    level); nesting is captured in ``breadcrumb`` rather than by nesting bodies.
    Any preamble before the first heading becomes an ``intro_title`` section.

    :param markdown: raw README text.
    :param intro_title: title assigned to pre-heading preamble.
    :returns: ReadmeStructure with cleaned sections and harvested badges.
    """
    if not markdown or not markdown.strip():
        return ReadmeStructure(sections=[])

    badges = _extract_badges(markdown)

    sections: List[ReadmeSection] = []
    heading_stack: List[Tuple[int, str]] = []  # (level, title) ancestry for breadcrumbs
    buffer: List[str] = []
    cur_title = intro_title
    cur_level = 0
    in_fence = False
    fence_marker = ""

    def flush() -> None:
        body = _strip_badges("\n".join(buffer))
        if body:  # drop empty/badge-only sections
            sections.append(
                ReadmeSection(
                    title=cur_title,
                    breadcrumb=_build_breadcrumb(heading_stack) or cur_title,
                    level=cur_level,
                    body=body,
                )
            )

    for line in markdown.splitlines():
        fence = _FENCE.match(line)
        if fence:
            # Toggle fence state; only an opening marker of the same kind closes it.
            marker = fence.group(1)[0]
            if not in_fence:
                in_fence, fence_marker = True, marker
            elif marker == fence_marker:
                in_fence, fence_marker = False, ""
            buffer.append(line)
            continue

        # Resolve this line to a heading via ATX (`## x`) or setext (underlined).
        new_level = None
        new_title = None
        if not in_fence:
            atx = _ATX_HEADING.match(line)
            if atx:
                new_level = len(atx.group(1))
                new_title = atx.group(2).strip()
            elif _SETEXT_UNDERLINE.match(line) and buffer and buffer[-1].strip():
                # The preceding (non-blank) buffered line is the heading text.
                new_title = buffer.pop().strip()
                new_level = 1 if line.lstrip().startswith("=") else 2

        if new_level is not None:
            flush()
            buffer = []
            cur_level = new_level
            cur_title = new_title
            # Pop siblings/deeper headings, then push this one for the breadcrumb path.
            while heading_stack and heading_stack[-1][0] >= cur_level:
                heading_stack.pop()
            heading_stack.append((cur_level, cur_title))
        else:
            buffer.append(line)

    flush()
    return ReadmeStructure(sections=sections, badges=badges)
