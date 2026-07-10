# Enrichment freshness & tiering (deferred)

**Status:** open / not started
**Raised:** 2026-06-14
**Area:** `airflow/dags/repo_full_enrichment.py` → `github_ingestion/enrichment.py`
**Related:** `src/repositories/repo.py::get_needs_enrichment`, `src/config.py::GitHubSettings.enrichment_batch_limit`

## Context — what we just did vs. what we deferred

The monthly enrichment DAG (`repo_full_enrichment`) was rewritten to use **GraphQL
batching + bounded concurrency** (same treatment applied to `star_snapshot_collector`).
This cut the per-repo API cost from ~7–8 REST calls to **1 GraphQL request per ~20
repos + 1 REST call per repo** (contributor count only — it has no GraphQL equivalent),
and parallelised the work with a `Semaphore(5)`.

**What this fixed:** the *throughput* per run. A single run is faster and far cheaper
on the API budget.

**What this did NOT fix:** the *coverage / freshness* problem. We explicitly deferred
**tiering by score**. This doc records that deferred work and the subtleties to get right.

## The core problem: fixed-budget, stalest-first rotation

`get_needs_enrichment(limit=enrichment_batch_limit)` selects work as:

```sql
SELECT ... WHERE is_active ORDER BY last_crawled_at ASC NULLS FIRST LIMIT <limit>
```

`enrichment_batch_limit` defaults to **300**. The DAG runs **monthly**. So each run
refreshes the 300 stalest repos and stamps `last_crawled_at = now`. Cost is constant
regardless of catalog size — which means **refresh interval per repo grows linearly
with the catalog**:

| Catalog size | Refresh cadence per repo (at 300/month) |
|---|---|
| 300 | monthly (100% coverage — as designed) |
| 1,000 | every ~3.3 months |
| 5,000 | every ~16 months |
| 50,000 | every ~14 years (effectively never) |

The enrichment fields (`contributors_count`, `issue_resolution_rate`, `release_count`,
`has_ci`, `is_org_verified`) feed `maintenance_health` and `trust_score`, which feed
`combined_score`. So as coverage stretches, **a growing fraction of the catalog is
ranked on stale or default-valued enrichment data**. New repos sit at defaults
(`issue_resolution_rate=0`, `contributors_count=None`) until their first crawl.

The GraphQL rewrite raises the *practical ceiling* on `enrichment_batch_limit` (you can
now afford a larger batch per run), but it does NOT change the linear-degradation shape.
Uniform stalest-first treats a 50k-star flagship and a 1,001-star hobby repo identically.

## Proposed fix: tier by importance (deferred)

Refresh "important" repos more often, the long tail less often, within the same budget:

| Tier | Example rule | Cadence |
|---|---|---|
| Hot | top by stars / velocity | weekly–monthly |
| Warm | mid | quarterly |
| Cold | long tail | yearly / on-demand |

Because the hot tier is small, it can be refreshed frequently without blowing the budget.

## Subtleties that MUST be handled (or tiering backfires)

These are the reasons it was deferred rather than done quickly — getting the tiering
*key* wrong reintroduces staleness for exactly the repos we care about.

1. **Circularity — do NOT tier on `combined_score`.**
   `combined_score` depends on enrichment fields that only this job refreshes. If we
   tier on it:
   - A declining repo keeps a stale-high score → stays hot → wastes budget.
   - A repo with an artificially low score *because it was never enriched* (defaults)
     → stays cold → never gets the enrichment that would correct it. Permanent trap.
   **Fix:** tier on signals refreshed by the *cheap daily* job, not enrichment —
   i.e. `current_stars` and `star_velocity_7d` from `star_snapshot_collector`.

2. **Rising stars / emerging tools.**
   A repo trending hard (`RAPIDLY_TRENDING`, high `star_velocity_7d`) but with low
   absolute stars is important *now* but a star-count-only tier buries it in cold.
   **Fix:** make high velocity a promotion trigger independent of absolute size — this
   is precisely the "emerging AI tool" the product exists to surface.

3. **Newly discovered repos need a first-crawl fast-lane.**
   They enter with `last_crawled_at = NULL` and no scores; they're invisible/mis-scored
   until enriched once. The current `NULLS FIRST` ordering already prioritises them —
   **preserve that as a top-priority bucket** in any tiered query.

4. **Honest tradeoff to accept:** tiering *relocates* staleness, it doesn't remove it.
   The cold long tail becomes *more* stale than today's uniform cadence. That's the
   intended bargain — spend the fixed budget where it changes user-facing ranking.

## Suggested implementation sketch (when picked up)

- Add a tiered variant of `get_needs_enrichment` that buckets by
  `(last_crawled_at IS NULL) DESC, star_velocity_7d DESC, current_stars DESC` with a
  per-tier staleness cutoff, instead of a single global `ORDER BY last_crawled_at`.
- Keep the never-crawled fast-lane as the top bucket.
- Consider raising frequency (weekly) now that per-run cost is low after the GraphQL
  rewrite — 4× budget for free, may reduce the need for aggressive tiering.
- Revisit `enrichment_batch_limit` (currently 300): the GraphQL rewrite means it can be
  raised substantially, but throughput is still gated by the per-repo contributor REST
  call + `MAX_CONCURRENT`.

## Minor follow-ups noted during the GraphQL rewrite

- **`release_count` semantics changed slightly:** old REST path counted up to
  `per_page=10` (capped at 10); GraphQL now returns true `totalCount`. Harmless because
  `maintenance_health` saturates at `min(release_count/10, 1.0)`, but noted for parity.
- **GraphQL requires a token.** Anonymous GraphQL is rejected outright (unlike REST's
  60/hr anon tier). If `GITHUB__TOKEN` is empty in an environment, enrichment now fails
  fast instead of degrading. Verify the token is set in all deploy envs.
- **Contributor count is the remaining per-repo REST call.** It has no GraphQL
  equivalent (the `X-Total-Count` header trick on `/contributors`). It's the dominant
  remaining API cost and the main reason batch size can't go arbitrarily high.
