# HLD — Ingestion Scalability

**Status:** P1–P4 implemented; P5–P6 open
**Date:** 2026-08-03 (updated 2026-09-13)
**Scope:** GitHub ingestion (Phases 1–3). Search/serving is out of scope.
**Related:** [[enrichment-freshness-tiering]], [[readme-summary-llm]]

---

## 1. Executive summary

Enrichment is the binding constraint on catalog size. It costs **2 Core REST calls per
repo**, which pins throughput at a hard **2,500 repos/hour** (`5,000 ÷ 2`) — a quota
ceiling that no amount of concurrency can lift. Combined with a fixed monthly budget of
300 repos, per-repo freshness decays linearly with catalog size.

Four changes remove that ceiling and convert the system from **poll-everything** to
**react-to-change**:

| # | Change | Effect |
|---|---|---|
| C1 | Replace the contributors REST call with a GraphQL proxy | 2 REST/repo → 1 |
| C2 | Conditional (ETag) README fetches — `304` is quota-free | 1 REST/repo → ~0.1 |
| C3 | `pushedAt` change-gate, sourced from the existing daily snapshot batch | ~70% of repos skipped entirely |
| C4 | Fetch-once / downgrade fields with no ranking impact | ~80% cut in GraphQL point cost |

**Projected result: ~2,500 → ~50,000 repos/hour** of effective enrichment capacity, moving
the bottleneck off GitHub entirely and onto our own DB/wall-clock.

---

## 2. As-is architecture

```mermaid
flowchart LR
    subgraph GH["GitHub quota pools (independent)"]
        S["Search<br/>30 req/min"]
        R["Core REST<br/>5,000 req/hr"]
        G["GraphQL<br/>5,000 pts/hr"]
    end

    D["discovery<br/>daily 2AM"] --> S
    N["snapshots<br/>daily 6AM"] --> G
    E["enrichment<br/>monthly"] --> G
    E -->|"2 calls/repo"| R
    C["chunking<br/>daily 7AM"] -.->|no API| DB[(Postgres)]
    I["embedding/index<br/>daily 8AM"] -.->|Jina + OpenSearch| OS[(OpenSearch)]

    style E fill:#c0392b,color:#fff
    style R fill:#e67e22,color:#fff
```

### Measured per-DAG cost

| DAG | Formula | Pool | Ceiling |
|---|---|---|---|
| Discovery | `Σ ⌈min(total,1000)/100⌉` pages | Search | ~low volume, but **serial** |
| Snapshots | `⌈N/100⌉` requests | GraphQL | ~100k repos/hr ✅ |
| **Enrichment** | `⌈N/20⌉` GraphQL + **`2N` REST** | GraphQL + **Core** | **2,500 repos/hr** ❌ |
| Chunking | 0 | — | DB-bound |
| Embed/Index | 0 (Jina/OpenSearch) | external | `REPOS_PER_RUN=50/day` |

---

## 3. Root causes

**RC1 — O(2N) REST fan-out.** `contributors_count` and `readme` have no batched
equivalent in the current design, so enrichment cost scales *linearly* with N while the
other DAGs scale as `N/batch_size`.

**RC2 — Poll-everything, not react-to-change.** Every enrichment pass re-fetches all
fields for its slice regardless of whether the repo changed. Most repos are dormant
between passes; the work is discarded.

**RC3 — Uniform treatment.** A 50k-star flagship and a 1,001-star hobby project consume
identical budget (documented in [[enrichment-freshness-tiering]]).

**RC4 — Cost paid for unused signal.** Several fetched fields feed nothing that affects
ranking — see §6.

---

## 4. To-be architecture

The daily snapshot batch already touches **every** repo cheaply via GraphQL. Promote it
from "star collector" to **change-detection feed**, and make enrichment a *consumer of
changes* rather than a rotating scanner.

```mermaid
flowchart TB
    subgraph L1["L1 · Change feed (daily, GraphQL, ⌈N/100⌉ req)"]
        SNAP["snapshots++<br/>stargazerCount + pushedAt + mentionableUsers"]
    end

    subgraph L2["L2 · Change router"]
        DIFF{"pushedAt ><br/>last_enriched_push?"}
    end

    subgraph L3["L3 · Enrichment (changed repos only)"]
        GQL["GraphQL batch<br/>releases · issues · org · ci"]
        RDM["README<br/>conditional ETag → 304 = free"]
    end

    SNAP --> DIFF
    DIFF -->|"changed (~30%)"| GQL
    DIFF -->|"changed"| RDM
    DIFF -->|"dormant (~70%)"| SKIP["skip — zero API cost"]
    GQL --> DBW[(Postgres)]
    RDM --> DBW
    DBW --> CHUNK["chunking → embedding → OpenSearch"]

    style SKIP fill:#27ae60,color:#fff
    style DIFF fill:#2980b9,color:#fff
```

**Layers**

- **L1 · Change feed** — the existing snapshot DAG, extended with `pushedAt` (and
  `mentionableUsers.totalCount`). Both are scalar fields added to an *already-batched*
  query: marginal cost ≈ 0.
- **L2 · Change router** — pure DB predicate. Selects repos whose `pushedAt` advanced
  past `last_enriched_push_at`, plus never-enriched repos. No API cost.
- **L3 · Enrichment** — only runs for routed repos, and its one remaining REST call is
  conditional.

---

## 5. Design changes

### C1 — Replace the contributors REST call with a GraphQL proxy

`contributors_count` consumes **50% of the entire REST budget** for a signal that
saturates at 20 (`min(contributors/20, 1.0)`) and never reaches `combined_score`.
GitHub's GraphQL API has no `contributors` field, but `mentionableUsers.totalCount`
(contributors + participants) is a solid proxy for a threshold-style signal, and rides
free inside the existing enrichment batch.

```graphql
r0: repository(owner: "...", name: "...") {
  mentionableUsers { totalCount }    # replaces 1 REST call/repo
}
```

> **Ceiling: 2,500 → 5,000 repos/hr.** Accept a small accuracy loss on a field that only
> shifts a display label.

### C2 — Conditional README fetches (ETag)

GitHub does **not** count `304 Not Modified` against the rate limit. Today we download
every README body in full just to discover (via SHA) that it didn't change.

Store the `ETag` next to `readme_sha`; send `If-None-Match` on subsequent fetches.
READMEs change at roughly 5–15%/month, so effective REST cost falls to ~`0.1N`.

> **Ceiling: 5,000 → ~50,000 repos/hr (quota).** Wall-clock becomes the new limit, so
> raise `MAX_CONCURRENT` and shrink the artificial delay for 304-dominated passes.

### C3 — `pushedAt` change-gate

Add `pushedAt` to the L1 snapshot query; persist `last_enriched_push_at` on enrichment.
Enrichment then selects:

```sql
WHERE last_enriched_push_at IS NULL          -- never enriched
   OR pushed_at > last_enriched_push_at      -- actually changed
```

A repo that hasn't been pushed to cannot have new releases, issues, CI, or README —
re-fetching it is provably wasted work.

> **~70% of passes eliminated** for a mature catalog.

### C4 — Per-endpoint rate budgets

`rate_limit_delay=1.0s` is shared by every endpoint, but the pools differ by two orders
of magnitude. At 1 req/s we run at ~60/min against Search's **30/min** limit, causing
avoidable 429/retry cycles on Monday sweeps.

| Endpoint | Limit | Target delay |
|---|---|---|
| Search | 30/min | **2.2s** |
| Core REST | 5,000/hr | 0.72s (or drive from `X-RateLimit-Remaining`) |
| GraphQL | 5,000 pts/hr | drive from `rateLimit { cost remaining }` |

### C5 — (Optional) GitHub App installation token

Raises Core REST from 5,000 → **15,000/hr** and gives an independent GraphQL budget.
Worth doing only after C1–C3, which reduce demand by ~40x on their own.

### C6 — Add concurrency to discovery

Discovery is the only DAG still fully serial (page-by-page, topic-by-topic). Bounded
concurrency across *topics* (not pages, to preserve cursor semantics) would cut Monday
wall-clock substantially.

---

## 6. Field value/cost matrix — what to drop

Two structural facts drive this table:

1. **`maintenance_health` is not part of `combined_score`.** `score_repo` calls
   `compute_combined_score(star_strength, vel_7d, 0.0, activity, trust)` — maintenance is
   absent. It only feeds `derive_quality_tier`, a display label.
2. **`semantic_sim` is hardcoded to `0.0`**, so `weight_semantic=0.25` is currently
   inert; effective ranking weight is `star_strength .30 + velocity .25 + activity .10 +
   trust .10`.

| Field | Cost | Feeds | Affects ranking? | Verdict |
|---|---|---|---|---|
| `contributors_count` | **1 REST/repo** (50% of REST budget) | maintenance (25/100) | ❌ | **Replace** with `mentionableUsers` (C1) |
| `readme_raw` | **1 REST/repo** | chunking → embeddings | ❌ today, but **core product value** | **Keep**, make conditional (C2) |
| `languages_breakdown` | **20 GraphQL nodes/repo** (~80% of point cost) | **nothing — write-only** | ❌ | **FETCH ONCE** on first enrichment ✅ *implemented* |
| `issue_resolution_rate` | 2 GraphQL connections/repo | maintenance (30/100) | ❌ | **Downgrade** — cold-tier / quarterly |
| `has_ci` | 1 GraphQL tree lookup | maintenance (20/100) | ❌ | **Downgrade** — or infer from `is_org_backed` + `release_count` |
| `release_count` | free rider on `releases` query | maintenance (25/100) | ❌ | **Keep** — zero marginal cost |
| `latest_release_tag` | free rider on `releases` query | **trust (15/100)** | ✅ | **Keep — ranking-critical** |
| `is_org_verified` | 1 scalar field | **trust (20/100)** | ✅ | **Keep — ranking-critical, cheap** |

### The headline saving — `languages_breakdown` (implemented)

`languages_breakdown` requests **20 nodes per repo**, dominating the GraphQL point cost
of the enrichment batch (~5 pts/request vs ~1 without it), and **nothing reads it** —
not the scorer, not the OpenSearch indexer (which uses the singular `language`, already
free from search results).

Rather than deleting it (a one-way door needing a full re-crawl to undo), we **fetch it
once and never refresh it**. A repo's language mix is near-static, so the recurring cost
— the part that actually matters — goes to zero while the data is preserved.

Implementation: `_needs_languages(repo)` gates the `languages(first: 20)` block **per
repo inside the existing batch**, so it's only requested when `languages_breakdown` is
empty. No new API call is introduced anywhere; it rides the enrichment batch a repo
already receives on its first crawl. The parser returns `None` for "not requested this
pass" (distinct from `{}` = "requested, genuinely empty") so a skipped fetch can never
overwrite stored data.

> **Rejected alternative — fetch at discovery.** The Search API returns only `language`
> (singular), not the byte map, so fetching the breakdown at discovery would add a new
> per-repo call to a DAG that currently makes none. Fetch-on-first-enrichment achieves
> the identical saving for free, and self-heals if the field is ever cleared or added to.

### A caution on the maintenance fields

`issue_resolution_rate` and `has_ci` are ranking-irrelevant *today*, but they are the
only substance behind the `ENTERPRISE`/`STABLE` tiers. Recommendation: **downgrade, don't
delete** — refresh them on a slow cadence (cold tier) so the label stays meaningful
without paying for it on every pass. If `quality_tier` turns out to be unused in the
product, delete them outright and reclaim the remaining GraphQL cost.

---

## 7. Projected capacity

Worked for **N = 100,000** repos, full refresh:

| | Now | After C1–C4 |
|---|---|---|
| Repos actually touched | 100,000 | ~30,000 (change-gated) |
| REST calls | 200,000 | ~3,000 billable (rest are `304`) |
| GraphQL points | ~25,000 | ~1,500 |
| **Quota windows needed** | **~40 hours** | **< 1 hour** |
| Binding constraint | Core REST quota | our DB / wall-clock |

---

## 8. Phased migration

| Phase | Change | Risk | Payoff | Status |
|---|---|---|---|---|
| **P1a** | `languages_breakdown` fetched once, not per pass (C4) | very low | ~5x GraphQL headroom | ✅ **Done** |
| **P1b** | Per-pool rate delays + `_RateLimitGuard` (C4) | very low | no more Search 429s; hard quota stop | ✅ **Done** |
| **P2** | `mentionableUsers` replaces contributors REST (C1) | low — proxy accuracy on a label-only field | 2x REST headroom | ✅ **Done** |
| **P3** | ETag conditional READMEs (C2) | low — needs an `etag` column | 10x REST headroom | ✅ **Done** |
| **P4** | `pushedAt` change-gate (C3) | medium — new selection semantics | 70% workload cut | ✅ **Done** (90-day full-sweep net) |
| **P5** | Tiering (from [[enrichment-freshness-tiering]]) | medium | long-tail freshness | open |
| **P6** | GitHub App token (C5), discovery concurrency (C6) | low | 3x quota, faster Mondays | open |

### Schema migration required for P3/P4

`Base.metadata.create_all` creates missing **tables**, not missing **columns**, so the
two new columns must be added by hand on any existing database:

```sql
ALTER TABLE github_repos ADD COLUMN readme_etag VARCHAR(255);
ALTER TABLE github_repos ADD COLUMN last_enriched_push_at TIMESTAMP;
```

Both are nullable with no default, so existing rows are unaffected: a `NULL`
`readme_etag` simply means "no conditional request yet" (first fetch is
unconditional, as before), and a `NULL` `last_enriched_push_at` makes the repo
qualify for enrichment under case 1 — i.e. the gate opens fully on first pass and
tightens naturally from there. See also [[readme-chunk-label-columns]] for the
same `create_all` limitation.

### Result of P1–P4

The client's public surface dropped from 13 methods to 4 (`search_repos`,
`get_readme`, `graphql`, `close`) — every other per-repo REST call was either
folded into the GraphQL batch or removed as dead code. Enrichment now makes
**one conditional REST call per repo** (usually a free `304`) plus `⌈N/20⌉`
GraphQL requests, and only for repos that actually changed.

---

## 9. Risks & trade-offs

- **Proxy drift (C1).** `mentionableUsers` ≠ contributors. Acceptable because the signal
  saturates at 20 and is label-only — but it does make `quality_tier` slightly noisier.
- **ETag staleness (C2).** If GitHub rotates ETags without content change, we pay a
  normal request — degrades to today's cost, never worse.
- **Change-gate blind spots (C3).** Metadata that changes *without* a push (stars,
  archive status, org verification) won't trigger enrichment. Stars are already covered
  daily by L1; the rest are slow-moving. The full-sweep fallback covers the remainder.
- **`languages_breakdown` goes stale** (resolved the one-way-door risk of deleting it).
  A repo that adds a large new language won't reflect it until the row is cleared. Low
  severity — nothing consumes the field today, and GitHub's own language bar isn't
  something users expect to be real-time. If a consumer appears, add a slow refresh
  cadence (e.g. clear the column on the cold tier annually) rather than per-pass fetching.
- **`semantic_sim = 0.0`** should be addressed separately: either renormalize the
  weights so the stored score reflects reality, or apply semantic similarity at query
  time in Phase 4 (the correct place, since it is query-dependent).
