#!/usr/bin/env python
"""Summarize + embed the remaining repos in batches, backing off on Claude usage limits.

Each round:
  1. scripts/summarize_repos.py --limit BATCH (Haiku via `claude -p`, subscription usage)
  2. scripts/embed_local.py (local jina-embeddings-v3 on the GPU: summaries + use_domain
     into OpenSearch, no API cost)
  3. pause, then the next batch.

Rate limits: if a round's failures look like a usage/rate limit, wait BACKOFF seconds
(doubling, capped at 2h) and retry; give up after MAX_BACKOFFS consecutive limited
rounds. Repos that fail for other reasons (e.g. structured-output errors) are retried
once more, then skipped via a skip file so they don't head every batch.

Usage (from the project root):
  .venv/Scripts/python.exe scripts/summarize_embed_loop.py
  .venv/Scripts/python.exe scripts/summarize_embed_loop.py --batch 50 --max-batches 4
"""

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
# The local embedder needs transformers<5 / huggingface-hub<1, which conflict with
# the project venv's locked deps (gradio), so it lives in its own venv when present.
_EMBED_VENV = ROOT / ".venv-embed" / "Scripts" / "python.exe"
EMBED_PY = str(_EMBED_VENV) if _EMBED_VENV.exists() else PY
FAILS_FILE = ROOT / "scripts" / ".summary_failures.json"
SKIP_FILE = ROOT / "scripts" / ".summary_skip.txt"
RATE_LIMIT_HINTS = ("usage limit", "rate limit", "rate_limit", "429", "limit reached", "hit your limit",
                    "overloaded", "too many requests", "quota")
MAX_ATTEMPTS = 2  # non-rate-limit failures before a repo is skipped
MAX_BACKOFF_SECONDS = 2 * 3600

FAIL_RE = re.compile(r"\]\s+FAIL\s+(\S+):\s*(.*)")
OK_RE = re.compile(r"\]\s+ok\s+(\S+):")


def log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def run(cmd: list[str]) -> list[str]:
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    lines = []
    for line in proc.stdout:
        line = line.rstrip()
        lines.append(line)
        if not any(s in line for s in ("flash_attn", "dtype", "Warning", "warn(")):
            print("    " + line, flush=True)
    proc.wait()
    return lines


def load_fails() -> dict[str, int]:
    return json.loads(FAILS_FILE.read_text(encoding="utf-8")) if FAILS_FILE.exists() else {}


def save_fails(fails: dict[str, int]) -> None:
    FAILS_FILE.write_text(json.dumps(fails, indent=2), encoding="utf-8")
    SKIP_FILE.write_text("\n".join(sorted(n for n, c in fails.items() if c >= MAX_ATTEMPTS)) + "\n", encoding="utf-8")


def embed() -> None:
    log("Embedding new summaries locally...")
    tail = [line for line in run([EMBED_PY, "-I", "scripts/embed_local.py"]) if "Indexing complete" in line]
    log(tail[-1] if tail else "embed_local produced no summary line (check output above)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--workers", type=int, default=2, help="parallel claude CLI calls (lower = gentler on limits)")
    ap.add_argument("--pause", type=int, default=120, help="seconds between successful rounds")
    ap.add_argument("--backoff", type=int, default=1800, help="initial wait after hitting a usage limit")
    ap.add_argument("--max-backoffs", type=int, default=6)
    ap.add_argument("--max-batches", type=int, default=0, help="0 = until nothing is left")
    args = ap.parse_args()

    fails = load_fails()
    save_fails(fails)
    embed()  # first clear anything already summarized but not yet embedded
    backoff, limited_rounds, rounds = args.backoff, 0, 0

    while not args.max_batches or rounds < args.max_batches:
        rounds += 1
        log(f"Round {rounds}: summarizing up to {args.batch} repos ({args.workers} workers)")
        out = run([PY, "-u", "scripts/summarize_repos.py", "--limit", str(args.batch),
                   "--workers", str(args.workers), "--skip-file", str(SKIP_FILE)])
        if any("Nothing to summarize" in line for line in out):
            log("Nothing left to summarize.")
            break

        ok = sum(1 for line in out if OK_RE.search(line))
        failures = [m.groups() for line in out if (m := FAIL_RE.search(line))]
        limited = [n for n, msg in failures if any(h in msg.lower() for h in RATE_LIMIT_HINTS)]
        for name, msg in failures:
            if name not in limited:
                fails[name] = fails.get(name, 0) + 1
        save_fails(fails)
        log(f"Round {rounds}: {ok} ok, {len(failures)} failed ({len(limited)} rate-limited)")

        if ok:
            embed()

        if limited and ok < len(limited):
            limited_rounds += 1
            if limited_rounds > args.max_backoffs:
                log(f"Still rate-limited after {args.max_backoffs} backoffs; stopping. Rerun later to continue.")
                break
            log(f"Usage limit hit; waiting {backoff // 60} min (backoff {limited_rounds}/{args.max_backoffs})")
            time.sleep(backoff)
            backoff = min(backoff * 2, MAX_BACKOFF_SECONDS)
            continue

        limited_rounds, backoff = 0, args.backoff
        if ok == 0 and not limited:
            log("A round with no successes and no rate limit: stopping to avoid looping on bad repos.")
            break
        time.sleep(args.pause)

    embed()  # catch anything queued by a partial last round
    skipped = [n for n, c in fails.items() if c >= MAX_ATTEMPTS]
    log(f"Done after {rounds} rounds. Skipped (failed {MAX_ATTEMPTS}x): {skipped or 'none'}")


if __name__ == "__main__":
    main()
