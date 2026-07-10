# README chunk label columns: clamp vs. widen to Text (deferred)

**Status:** mitigated (clamp in place); proper fix deferred
**Raised:** 2026-06-15
**Area:** `src/models/repo.py` (`RepoReadmeChunk.section_title`, `.breadcrumb`),
`src/repositories/repo.py` (`replace_readme_chunks`, `_clamp`)
**Related:** [[enrichment-freshness-tiering]], [[readme-summary-llm]]

## What happened

Chunk inserts failed for some repos (e.g. `p-e-w/heretic`, `wechaty/wechaty`,
`hiyouga/LlamaFactory`) with:

```
psycopg2.errors.StringDataRightTruncation: value too long for type character varying(512)
```

Cause: those READMEs use a very long heading line (a whole sentence as a `##`
heading). That leaf/combined title becomes `RepoReadmeChunk.section_title`, which
is `varchar(512)`, so it overflowed. `breadcrumb` (`varchar(1024)`) can overflow
the same way for deeply nested long headings.

## Current mitigation (in place)

`replace_readme_chunks` clamps the two **label** columns to their varchar limits
via `_clamp()` before insert:

- `section_title` -> 512
- `breadcrumb` -> 1024

The chunk **`text` itself is `Text` (unlimited)**, so no content is lost — only
the display/filter labels are truncated. The per-repo savepoint meant the failed
repos rolled back cleanly (still `readme_processed = false`), so a re-run fixes
them.

## Deferred better fix

Change `section_title` and `breadcrumb` from `varchar` to `Text` in
`RepoReadmeChunk`, removing the length limit entirely (Postgres `TEXT` has no
length penalty). Then the clamp becomes unnecessary.

**Why deferred:** the project has no Alembic migrations — tables are created by
`Base.metadata.create_all`, which does **not** ALTER existing columns. So
widening the model alone won't change a live DB. Applying it requires dropping
the (fully regenerable) `repo_readme_chunks` table so `create_all` rebuilds it:

```sql
DROP TABLE repo_readme_chunks;
-- next chunking run recreates it with the new column types and repopulates
```

That's a manual operational step, hence deferred. The clamp is the lower-risk
fix for now and also keeps labels at a sane display length regardless.

## When picking up

- Switch the two columns to `Text` in `src/models/repo.py`.
- Drop `repo_readme_chunks` (regenerable) and let the chunking DAG rebuild it.
- Optionally remove `_clamp` and its call once all environments are migrated
  (or keep it as a cheap belt-and-suspenders cap).
