#!/usr/bin/env python
"""Idempotent schema migrations for columns added to existing tables.

`Base.metadata.create_all` creates missing *tables* but never adds missing
*columns*, and this project has no Alembic setup — so new columns on an
already-created table have to be applied explicitly. Every statement here uses
`IF NOT EXISTS`, so running this repeatedly is safe.

Usage (from the project root):
  uv run python scripts/migrate_schema.py          # apply
  uv run python scripts/migrate_schema.py --check  # report only, change nothing
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402

# This script runs outside docker, but .env points the DB host at the compose
# service name, which only resolves on the docker network.
_db_url = get_settings().postgres_database_url
if "@postgres:" in _db_url:
    _db_url = _db_url.replace("@postgres:", "@localhost:")
    os.environ["POSTGRES_DATABASE_URL"] = _db_url
    print("[migrate] DB host 'postgres' -> 'localhost' for local run.")

from sqlalchemy import create_engine, text  # noqa: E402

# (table, column, type) — each applied with ADD COLUMN IF NOT EXISTS.
MIGRATIONS = [
    # HLD C2: ETag for conditional README fetches (304 costs no rate-limit quota).
    ("github_repos", "readme_etag", "VARCHAR(255)"),
    # HLD C3: pushed_at as of last enrichment — the change-gate watermark.
    ("github_repos", "last_enriched_push_at", "TIMESTAMP"),
    # LLM README profile, synced from github_repos_summarized by summarize_repos.py.
    ("github_repos", "technical_summary", "TEXT"),
    ("github_repos", "functional_summary", "TEXT"),
    ("github_repos", "use_domain", "JSONB"),
    ("github_repos", "summary_model", "VARCHAR(100)"),
    ("github_repos", "summary_readme_sha", "VARCHAR(40)"),
    ("github_repos", "summary_generated_at", "TIMESTAMP"),
]

# (table, index name, CREATE INDEX statement) — applied with IF NOT EXISTS.
INDEXES = [
    ("github_repos", "ix_github_repos_use_domain",
     "CREATE INDEX IF NOT EXISTS ix_github_repos_use_domain ON github_repos USING gin (use_domain)"),
]


def main() -> None:
    check_only = "--check" in sys.argv
    engine = create_engine(_db_url)

    with engine.begin() as conn:
        for table, column, coltype in MIGRATIONS:
            exists = conn.execute(
                text(
                    "SELECT 1 FROM information_schema.columns "
                    "WHERE table_name = :t AND column_name = :c"
                ),
                {"t": table, "c": column},
            ).first() is not None

            if exists:
                print(f"  [ok]      {table}.{column} already present")
            elif check_only:
                print(f"  [MISSING] {table}.{column} ({coltype}) — would be added")
            else:
                conn.execute(text(f'ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {coltype}'))
                print(f"  [added]   {table}.{column} {coltype}")

        for table, index, ddl in INDEXES:
            exists = conn.execute(
                text("SELECT 1 FROM pg_indexes WHERE tablename = :t AND indexname = :i"),
                {"t": table, "i": index},
            ).first() is not None

            if exists:
                print(f"  [ok]      index {index} already present")
            elif check_only:
                print(f"  [MISSING] index {index} — would be created")
            else:
                conn.execute(text(ddl))
                print(f"  [added]   index {index}")

    print("\nCheck complete." if check_only else "\nMigration complete.")


if __name__ == "__main__":
    main()
