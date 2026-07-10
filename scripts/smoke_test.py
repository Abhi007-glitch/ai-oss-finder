#!/usr/bin/env python
"""Local smoke-test for the Phase 1 -> Phase 2 pipeline, without Airflow.

Calls the DAG task callables directly, in data-dependency order:

  1. discover_and_store_repos    -> github_repos rows + initial scores
  2. enrich_all_repos            -> readme_raw + contributors/issues/releases/...
  3. chunk_unprocessed_readmes   -> repo_readme_chunks (+ needs_reembedding)

Prerequisites:
  * Local Postgres reachable at POSTGRES_DATABASE_URL (defaults to
    localhost:5432 from compose.yml — run `docker compose up -d postgres`).
  * GITHUB__TOKEN set in .env (GraphQL + enrichment reject anonymous requests).

Usage (from the ai-oss-finder/ project root):
  uv run python scripts/smoke_test.py                 # all three, in order
  uv run python scripts/smoke_test.py enrich          # a single stage
  uv run python scripts/smoke_test.py discover enrich # a subset, in order

Stages: discover | enrich | chunk
"""

import os
import sys
from pathlib import Path

# Mirror Airflow's import layout so the github_ingestion callables resolve:
#   - project root on path  -> `src.*`
#   - airflow/dags on path  -> `github_ingestion.*`
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "airflow" / "dags"))

# This script runs OUTSIDE docker, but .env points the DB host at the compose
# service name "postgres", which only resolves on the docker network. Rewrite it
# to localhost for local runs (an exported env var overrides the .env value, and
# anything that's not the "postgres" service host is left untouched).
from src.config import get_settings  # noqa: E402

_db_url = get_settings().postgres_database_url
if "@postgres:" in _db_url:
    os.environ["POSTGRES_DATABASE_URL"] = _db_url.replace("@postgres:", "@localhost:")
    print("[smoke-test] DB host 'postgres' -> 'localhost' for local run "
          "(override with the POSTGRES_DATABASE_URL env var).")

# Same story for OpenSearch: the docker service host doesn't resolve on the host.
_os_host = get_settings().opensearch.host
if "//opensearch:" in _os_host:
    os.environ["OPENSEARCH__HOST"] = _os_host.replace("//opensearch:", "//localhost:")
    print("[smoke-test] OpenSearch host 'opensearch' -> 'localhost' for local run.")

from sqlalchemy import func, select  # noqa: E402

from github_ingestion.chunking import chunk_unprocessed_readmes  # noqa: E402
from github_ingestion.common import get_cached_services  # noqa: E402
from github_ingestion.discovery import discover_and_store_repos  # noqa: E402
from github_ingestion.embedding import embed_and_index_repos  # noqa: E402
from github_ingestion.enrichment import enrich_all_repos  # noqa: E402
from src.models.repo import GitHubRepo, RepoReadmeChunk  # noqa: E402


class FakeTI:
    """Minimal Airflow TaskInstance stand-in (only XCom is exercised)."""

    def __init__(self) -> None:
        self._store: dict = {}

    def xcom_push(self, key, value, **_):
        self._store[key] = value

    def xcom_pull(self, key=None, task_ids=None, **_):
        return self._store.get(key)


STAGES = {
    "discover": ("discover_and_store_repos", discover_and_store_repos),
    "enrich": ("enrich_all_repos", enrich_all_repos),
    "chunk": ("chunk_unprocessed_readmes", chunk_unprocessed_readmes),
    "index": ("embed_and_index_repos", embed_and_index_repos),
}


def _report(label: str) -> None:
    """Print key row counts so each stage's effect is visible."""
    _, _, _, db = get_cached_services()
    with db.get_session() as s:
        total = s.scalar(select(func.count(GitHubRepo.id)))
        with_readme = s.scalar(
            select(func.count(GitHubRepo.id)).where(GitHubRepo.readme_raw.isnot(None))
        )
        pending = s.scalar(
            select(func.count(GitHubRepo.id)).where(
                GitHubRepo.readme_processed.isnot(True), GitHubRepo.readme_raw.isnot(None)
            )
        )
        chunks = s.scalar(select(func.count(RepoReadmeChunk.id)))
    print(f"  [{label:8}] repos={total}  with_readme={with_readme}  pending_chunk={pending}  chunks={chunks}")


def _print_sample_chunks(limit: int = 8) -> None:
    """Eyeball parser output on real READMEs: breadcrumb, word_count, a text preview."""
    _, _, _, db = get_cached_services()
    with db.get_session() as s:
        rows = s.scalars(
            select(RepoReadmeChunk).order_by(RepoReadmeChunk.full_name, RepoReadmeChunk.chunk_index).limit(limit)
        ).all()
        if not rows:
            print("  (no chunks to sample)")
            return
        print(f"\n  Sample chunks (first {len(rows)}):")
        for c in rows:
            preview = " ".join((c.text or "").split())[:90]
            print(f"   - {c.full_name} #{c.chunk_index} | words={c.word_count} | {c.breadcrumb or c.section_title!r}")
            print(f"       {preview!r}")


def run_stage(key: str) -> None:
    name, fn = STAGES[key]
    print(f"\n=== {name} ===")
    result = fn(ti=FakeTI())
    print(f"  -> {result}")
    _report(key)
    if key == "chunk":
        _print_sample_chunks()


def main() -> None:
    keys = sys.argv[1:] or ["discover", "enrich", "chunk", "index"]
    unknown = [k for k in keys if k not in STAGES]
    if unknown:
        print(f"Unknown stage(s): {', '.join(unknown)}. Choose from: {', '.join(STAGES)}")
        sys.exit(1)

    try:
        print("Initial DB state:")
        _report("init")  # also fails fast with a clear error if Postgres is unreachable
    except Exception as e:
        print(f"\nERROR: could not reach the database — is Postgres up and POSTGRES_DATABASE_URL correct?\n  {e}")
        sys.exit(1)

    for key in keys:
        run_stage(key)
    print("\nDone.")


if __name__ == "__main__":
    main()
