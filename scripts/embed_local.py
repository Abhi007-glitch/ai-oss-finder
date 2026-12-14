#!/usr/bin/env python
"""Embed + index every repo queued for (re)embedding, using jina-embeddings-v3 locally.

Runs the readme_embedding_indexer logic outside docker on this machine's GPU
(EMBEDDINGS_BACKEND=local): same vectors as the Jina API, no API cost, and no
monthly token budget. Needs torch, sentence-transformers and transformers<5 in the venv.

Usage (from the project root):
  .venv/Scripts/python.exe scripts/embed_local.py              # all queued repos
  .venv/Scripts/python.exe scripts/embed_local.py --limit 50
"""

import argparse
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "airflow" / "dags")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=2000, help="max repos this run (default 2000)")
    args = parser.parse_args()

    # Must be set before src.config is imported (settings are cached).
    os.environ["EMBEDDINGS_BACKEND"] = "local"
    os.environ["CAPACITY__EMBED_BATCH_LIMIT"] = str(args.limit)
    os.environ["CAPACITY__EMBEDDING_MONTHLY_TOKEN_BUDGET"] = "0"  # local = free, no budget
    # .env points at docker service names; from the host they're on localhost.
    os.environ["OPENSEARCH__HOST"] = "http://127.0.0.1:9200"
    os.environ["POSTGRES_DATABASE_URL"] = "postgresql+psycopg2://oss_user:oss_password@127.0.0.1:5432/oss_db"
    sys.stdout.reconfigure(encoding="utf-8")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "httpcore", "opensearch", "urllib3", "sentence_transformers", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    from github_ingestion.embedding import embed_and_index_repos

    print(embed_and_index_repos())


if __name__ == "__main__":
    main()
