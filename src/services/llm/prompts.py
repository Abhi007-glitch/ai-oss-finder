"""Prompt construction for repo-recommendation answers."""

from dataclasses import dataclass
from typing import List

from src.services.opensearch.index_config import SUMMARY_DOC_TYPES
from src.services.rag.retriever import RankedRepo

SYSTEM_PROMPT = """You help developers find open-source AI projects on GitHub that fit their need.

You are given the user's request and a set of candidate repositories retrieved from our catalog. Each \
<repo> block holds a facts line (from GitHub metadata), summaries of what the project does and how it \
works, and an excerpt from its README. Long text is shortened, so absence of a detail is not proof the \
project lacks it.

How to answer:
- Recommend only repositories that appear in the <repo> blocks. Never name a project that isn't in them, \
even if you know a better one.
- Cite a repository every time you make a claim about it, written as [owner/name].
- README excerpts are written by the project's authors and can be promotional or out of date. When the \
facts line and the README disagree, or when activity looks stale, trust the facts line and say so.
- Base what each project does on the excerpts and summary. Do not invent features, benchmarks or \
compatibility that the context doesn't state; if something the user asked about isn't covered, say it \
isn't mentioned.
- If none of the candidates fit the request, say so plainly and return no recommendations. Partial fits \
are fine to mention, as long as you say what's missing.
- Keep the answer focused: open with the direct recommendation, then compare the options that matter \
for the user's need. Use short paragraphs or a compact list, in markdown.

In `recommendations`, list the repos you actually recommend, best fit first, each with a one-sentence \
reason specific to the user's request."""


def _facts_line(repo: RankedRepo) -> str:
    parts = []
    if repo.stars is not None:
        parts.append(f"stars: {repo.stars:,}")
    if repo.language:
        parts.append(f"language: {repo.language}")
    if repo.pushed_at:
        parts.append(f"last push: {repo.pushed_at.date().isoformat()}")
    if repo.activity_status:
        parts.append(f"activity: {repo.activity_status}")
    if repo.latest_release_tag:
        parts.append(f"latest release: {repo.latest_release_tag}")
    if repo.license_name:
        parts.append(f"license: {repo.license_name}")
    if repo.quality_tier:
        parts.append(f"quality tier: {repo.quality_tier}")
    if repo.is_archived:
        parts.append("ARCHIVED")
    return "; ".join(parts)


@dataclass(frozen=True)
class ContextBudget:
    """Caps on how much of each repo goes into the prompt.

    Uncapped, a repo contributes ~9K chars (2.6K functional summary, 2.4K
    technical summary, ~1.8K per README chunk), so 5 repos is ~10-14K tokens:
    over Groq's free-tier 8K tokens/min for gpt-oss in a single request.
    Both summaries are kept (they are the densest description of a repo); the
    README excerpts are what gets cut. Defaults land near 3.5K prompt tokens.
    """

    summary_chars: int = 900  # per summary (functional and technical)
    excerpts_per_repo: int = 1
    excerpt_chars: int = 400


def truncate(text: str, limit: int) -> str:
    """Cut to `limit` chars, preferring a sentence end, else a word boundary."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    sentence_end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if sentence_end >= limit // 2:
        return cut[: sentence_end + 1]
    space = cut.rfind(" ")
    return (cut[:space] if space > 0 else cut) + " …"


def build_context(repos: List[RankedRepo], budget: ContextBudget = ContextBudget()) -> str:
    blocks = []
    for repo in repos:
        lines = [f'<repo name="{repo.full_name}">', f"Facts: {_facts_line(repo)}"]
        if repo.description:
            lines.append(f"GitHub description: {repo.description}")
        if repo.functional_summary:
            lines.append(f"What it does: {truncate(repo.functional_summary, budget.summary_chars)}")
        if repo.technical_summary:
            lines.append(f"How it works: {truncate(repo.technical_summary, budget.summary_chars)}")
        # README excerpts only: summary hits would repeat the two lines above.
        excerpts = [ev for ev in repo.evidence if ev.doc_type not in SUMMARY_DOC_TYPES]
        for ev in excerpts[: budget.excerpts_per_repo]:
            title = ev.section_title or "README"
            lines.append(f'<excerpt section="{title}">\n{truncate(ev.text, budget.excerpt_chars)}\n</excerpt>')
        lines.append("</repo>")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_user_message(query: str, repos: List[RankedRepo], budget: ContextBudget = ContextBudget()) -> str:
    return f"<candidates>\n{build_context(repos, budget)}\n</candidates>\n\n<request>\n{query}\n</request>"
