# README summary generation (deferred)

**Status:** open / not started
**Raised:** 2026-06-15
**Area:** `github_repos.readme_summary` (Text column) — populated by a future LLM step
**Related:** `src/services/ollama/client.py`, `src/services/ollama/prompts.py`,
`src/models/repo.py` (EmbeddingBudget), [[enrichment-freshness-tiering]]

## Context — what's done vs. what this defers

Phase 2 README **signal extraction** is now implemented in the chunking pass
(`src/services/indexing/readme_signals.py`, wired into
`github_ingestion/chunking.py`). It populates the cheap, rule-based fields:

| Field | Done |
|---|---|
| `readme_badge_info` | ✅ harvested badges (count + items) |
| `readme_has_demo_link` | ✅ hosted demo/Colab/HF-Space link heuristic |
| `readme_has_comparison` | ✅ "comparison / vs / alternatives" section heuristic |
| `readme_detected_deps` | ✅ packages from install commands |
| **`readme_summary`** | ❌ **deferred — this doc** |

`readme_summary` is the one remaining README field. It is **not** rule-based: it
needs a natural-language summary of the project, which means an LLM call. That's
why it was split out of the cheap signal pass.

## What `readme_summary` is for

A short (1–3 sentence) plain-language description of what the repo does, stored
on `github_repos.readme_summary`. Intended uses:
- display in search results / cards (better than the raw GitHub description),
- optionally as additional text fed into the embedding (Phase 3) to improve
  semantic retrieval for repos with terse descriptions.

## Why it was deferred

1. **Cost/latency:** one LLM inference per repo (×779 today, more as the catalog
   grows). That belongs with the batched, budgeted LLM/embedding phase, not the
   pure-CPU chunking DAG.
2. **Truncation:** many READMEs exceed a sensible context window. The summary
   should be generated from the *chunks* we now produce (e.g. the intro +
   top-level sections), not the full raw blob — so it naturally sits downstream
   of chunking.
3. **Infra already points there:** the `ollama` client/prompts and the
   `EmbeddingBudget` table already exist for the LLM/embedding phase.

## Proposed approach (when picked up)

- Add a summarization step in **Phase 3** (alongside embedding) or a dedicated
  `readme_summarizer` DAG.
- Select repos via the existing dirty gate: `needs_reembedding == True` (set by
  `mark_readme_processed`) and/or `readme_summary IS NULL`. This reuses the
  `readme_sha` change detection, so summaries regenerate only when the README
  actually changed.
- Input: the stored `RepoReadmeChunk` rows for the repo (intro + first N
  sections by `chunk_index`) rather than `readme_raw`, to stay within context.
- Prompt: add a summarization prompt to `src/services/ollama/prompts.py`; call
  `src/services/ollama/client.py`. Keep output to ~1–3 sentences.
- Budget: meter calls against `EmbeddingBudget` (tokens_used / repos_refreshed)
  to bound daily cost.

## Considerations / subtleties

- **Freshness inheritance:** summaries inherit chunking's freshness, which in
  turn inherits enrichment's coverage ceiling — see [[enrichment-freshness-tiering]].
  At scale, long-tail repos get stale summaries; tier accordingly.
- **Determinism/quality:** pin a model + temperature; store which model produced
  the summary if reproducibility matters.
- **Failure handling:** an LLM failure must not block embedding — summary is
  best-effort, leave `readme_summary` NULL on error.
- **Language:** READMEs may be non-English (e.g. Chinese AI projects). Decide
  whether to summarize in English or the source language.
