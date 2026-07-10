"""Lightweight README signal extraction (Phase 2).

Derives the cheap `readme_*` scoring signals from the raw markdown + the parsed
structure in a single pass, alongside chunking:

  * readme_badge_info     — harvested shields/badges (count + items)
  * readme_has_demo_link  — a hosted demo/playground/Colab/HF-Space link
  * readme_has_comparison — a "comparison / vs / alternatives" section
  * readme_detected_deps  — packages named in install commands

These are best-effort heuristics, not a full markdown semantic analysis. The
heavier `readme_summary` (an LLM pass) is intentionally out of scope here.
"""

import re
from dataclasses import dataclass
from typing import List

from src.services.indexing.markdown_parser import ReadmeStructure

_MD_LINK = re.compile(r"\[[^\]]*\]\((?P<url>[^)\s]+)")
_URL = re.compile(r"https?://[^\s)\]]+")

# Hosted-demo hints — specific hosts/paths to avoid matching the word "live"
# everywhere. Substring match against link URLs (lowercased).
_DEMO_URL_HINTS = (
    "colab.research.google.com",
    "huggingface.co/spaces",
    "/spaces/",
    "replicate.com",
    "streamlit.app",
    "gradio.live",
    "/demo",
    "playground",
)
_DEMO_TEXT_HINTS = ("live demo", "try it online", "try it out", "online demo")

# Comparison-section hints — matched against section titles/breadcrumbs.
_COMPARISON_HINTS = ("comparison", "versus", " vs ", " vs.", "alternatives", "benchmark")

# Install commands -> capture the argument payload for dependency names.
_INSTALL_RE = re.compile(
    r"\bpip3?\s+install\s+(?P<pip>[^\n`]+)"
    r"|\b(?:npm\s+install|npm\s+i|yarn\s+add|pnpm\s+add)\s+(?P<node>[^\n`]+)"
    r"|\bpoetry\s+add\s+(?P<poetry>[^\n`]+)"
    r"|\bconda\s+install\s+(?P<conda>[^\n`]+)"
    r"|\bcargo\s+add\s+(?P<cargo>[^\n`]+)"
    r"|\bgo\s+get\s+(?P<go>[^\n`]+)",
    re.IGNORECASE,
)
# Strip version specifiers / extras: torch==2.1 -> torch, requests[security] -> requests
_DEP_CLEAN = re.compile(r"[<>=!~\[].*$")
_FILE_LIKE = (".txt", ".lock", ".toml", ".yml", ".yaml", ".cfg", ".ini", ".json", ".md")
_MAX_DEPS = 50


@dataclass
class ReadmeSignals:
    badge_info: dict
    has_demo_link: bool
    has_comparison: bool
    detected_deps: List[str]


def _extract_deps(text: str) -> List[str]:
    deps: List[str] = []
    seen = set()
    for m in _INSTALL_RE.finditer(text):
        payload = next((g for g in m.groupdict().values() if g), "")
        for tok in payload.split():
            tok = tok.strip().strip("`'\";,")
            if not tok or tok.startswith("-"):              # flags: -U, --upgrade, -r
                continue
            if "://" in tok or tok.startswith((".", "/")):  # urls / local paths
                continue
            name = _DEP_CLEAN.sub("", tok).strip()           # drop ==1.2 / [extra]
            if not name or name.lower().endswith(_FILE_LIKE):  # e.g. requirements.txt
                continue
            key = name.lower()
            if key not in seen and len(name) <= 100:
                seen.add(key)
                deps.append(name)
        if len(deps) >= _MAX_DEPS:
            break
    return deps[:_MAX_DEPS]


def extract_readme_signals(markdown: str, structure: ReadmeStructure) -> ReadmeSignals:
    """Extract the cheap README signals from raw markdown + parsed structure."""
    text = markdown or ""
    lower = text.lower()

    badge_items = [{"alt": alt, "url": url} for alt, url in structure.badges][:30]
    badge_info = {"count": len(structure.badges), "items": badge_items}

    urls = {m.group("url") for m in _MD_LINK.finditer(text)}
    urls.update(_URL.findall(text))
    urls_lower = [u.lower() for u in urls]
    has_demo = any(h in u for u in urls_lower for h in _DEMO_URL_HINTS) or any(
        h in lower for h in _DEMO_TEXT_HINTS
    )

    titles = " ".join(f"{s.title} {s.breadcrumb}" for s in structure.sections).lower()
    has_comparison = any(h in titles for h in _COMPARISON_HINTS)

    return ReadmeSignals(
        badge_info=badge_info,
        has_demo_link=has_demo,
        has_comparison=has_comparison,
        detected_deps=_extract_deps(text),
    )
