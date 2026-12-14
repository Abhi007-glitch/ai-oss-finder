# AI OSS Finder

**Describe what you need in plain English and get the open-source AI projects on GitHub that fit it, ranked and explained.**

GitHub search matches keywords in repo names and descriptions. It can't answer *"I need a local inference server for Llama with an OpenAI-compatible API, actively maintained"*. AI OSS Finder can. It keeps a catalog of AI repositories, reads their READMEs, scores how healthy and popular each one is, and answers questions with a retrieval-augmented (RAG) pipeline that cites only the repos it actually found.

```text
POST /api/v1/ask
{ "query": "Which tool should I use to serve Llama models locally behind an OpenAI-compatible API?" }

→ answer          a short recommendation in markdown, citing repos as [owner/name]
→ recommendations the repos it recommends, best fit first, each with a one-line reason
→ confidence      high / medium / low
→ repos_considered every retrieved candidate, with scores and the README evidence used
```

---

## How it works

The system has two halves: an **ingestion pipeline** that builds and refreshes the catalog on a schedule, and a **query API** that searches it.

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (Airflow DAGs)"]
        D["Discovery<br/>GitHub Search by AI topic"] --> E["Enrichment<br/>GraphQL + README fetch"]
        E --> C["Chunking<br/>section-aware README chunks"]
        S["Star snapshots<br/>daily, for velocity"] --> SC["Scoring<br/>quality / trust / activity"]
        C --> EM["Embedding<br/>Jina v3, 1024-d"]
        LLM["LLM summaries<br/>functional + technical"] --> EM
    end

    D & E & S & SC --> PG[(PostgreSQL<br/>repos, snapshots, scores)]
    EM --> OS[(OpenSearch<br/>BM25 + kNN index)]

    subgraph Query["Query API (FastAPI)"]
        Q["/search, /ask"] --> H["Hybrid search<br/>BM25 + vector, RRF-fused"]
        H --> G["Group chunks → repos<br/>blend relevance with quality"]
        G --> A["LLM answer<br/>grounded, with citations"]
    end

    OS --> H
    PG --> G
```

### 1. Ingestion

| DAG | Schedule (UTC) | What it does |
|---|---|---|
| `github_repo_discovery` | daily 02:00 | Searches GitHub by AI topics (LLM, agents, RAG, code assistants, vector DBs, …), filters by star threshold, classifies each repo into an application domain and stores it. |
| `star_snapshot_collector` | daily 06:00 | Records star counts for every repo in batched GraphQL calls (100 repos/request). This drives star *velocity* and doubles as a change feed via `pushedAt`. |
| `readme_chunking` | daily 07:00 | Parses READMEs along heading boundaries into chunks of a set size range, prefixed with the heading breadcrumb so each chunk keeps its context. |
| `readme_embedding_indexer` | daily 08:00 | Embeds chunks and LLM summaries with Jina v3 and bulk-indexes them into OpenSearch. A monthly token budget keeps it inside the free tier. |
| `repo_full_enrichment` | monthly | Fetches deeper metadata: releases, issues, CI, languages, organisation, contributors, README. |
| `score_updater` | weekly | Recomputes all scores from stored data, with no API calls. |
| `github_repo_discovery_manual` | manual | Runs a full discovery sweep with no frequency gating, for backfills. |

Each repo also gets two **LLM-written summaries** (`scripts/summarize_repos.py`, Claude Haiku): a *functional* one ("what it does, who it's for") and a *technical* one ("how it works, what it runs on"), plus an application-domain label. These are indexed alongside the README chunks and are the strongest retrieval signal, because they describe the whole repo in a few dense sentences.

### 2. Scoring

Every repo gets a query-independent `combined_score` from weighted signals. The weights are configurable through `SCORING__*` and must sum to 1.0.

| Signal | Default weight | Based on |
|---|---|---|
| Star strength | 0.30 | Total stars, log-scaled |
| Star velocity | 0.25 | Percentage star growth over the last 7 days, capped |
| Activity | 0.10 | How recently the repo was pushed (stepped decay from 7 days to 1 year) |
| Trust | 0.10 | Organisation backing and verification, licence type, versioned releases, homepage |
| Semantic | 0.25 | Reserved. This is 0 at index time; query relevance is applied at retrieval time instead (see below). |

A separate **maintenance health** score (issue resolution rate, contributors, release cadence, CI) and the trust score set each repo's `quality_tier`. The pipeline also labels each repo with `activity_status` and `trending_status`.

### 3. Retrieval and answering

1. **Hybrid search.** The query is embedded and run as a BM25 + kNN hybrid query in OpenSearch, fused with Reciprocal Rank Fusion through a search pipeline. If embedding fails, the API falls back to BM25 alone and reports `search_mode: "bm25"`.
2. **Chunks → repos.** Hits are grouped by repo. Each repo's relevance is its best hit plus a small bonus for each extra matching section, capped so long READMEs can't dominate. Summary hits count for more than README hits (×1.5 functional, ×1.25 technical).
3. **Blend with quality.** `final = α · relevance + (1 − α) · combined_score`, both min-max normalised over the candidates, with α = 0.7 by default. A relevant but abandoned repo ranks below a relevant, healthy one.
4. **Grounded answer** (`/ask` only). The top repos go to the LLM with their GitHub facts, summaries and README excerpts. The prompt allows only repos from the retrieved set, requires a citation for every claim, and tells the model to trust GitHub metadata over README marketing when they disagree. Output is constrained to a strict JSON schema.

---

## Engineering highlights

- **Working within GitHub's rate limits.** GitHub has three separate quotas: Search (30/min), REST (5k/hr) and GraphQL (5k points/hr). Each has its own pacing. Snapshots and enrichment are batched through GraphQL, contributor counts come from a GraphQL proxy instead of one REST call per repo, and README fetches are conditional (ETag), so an unchanged README returns `304` and costs no quota. Repos whose `pushedAt` hasn't moved are skipped. The design and its numbers are written up in [docs/hld-ingestion-scalability.md](docs/hld-ingestion-scalability.md).
- **One switch for cost.** `CAPACITY__PROFILE=free | standard | scale` sets every throughput and spend limit at once: batch sizes per pipeline stage, the monthly embedding-token budget, the index-size cap and concurrency. Each limit can still be overridden on its own. The vector width is deliberately left out of the profiles, so switching profiles never forces a reindex.
- **Swappable providers.** Embeddings can come from the Jina API or a local GPU (`scripts/embed_local.py`, same model, same vectors, no cost). Answers can come from Groq (`openai/gpt-oss-120b`, free tier) or from Claude through the Claude Agent SDK.
- **Runs on a laptop.** The `free` profile, the summary-length budgets and the OpenSearch settings are tuned so the whole stack runs on a laptop and a `/ask` prompt stays near 3.5K tokens, inside Groq's free-tier limit.
- **125 tests** cover discovery, enrichment, retrieval ranking, the LLM clients, the API routes, the embedding budget, rate-limit guards, README chunking, signal extraction, indexing and capacity profiles.

---

## Tech stack

| Layer | Tools |
|---|---|
| API and UI | FastAPI, Pydantic v2, Uvicorn, Gradio |
| Orchestration | Apache Airflow |
| Storage | PostgreSQL 16 (SQLAlchemy), OpenSearch 2.19 (BM25 + kNN, RRF pipeline) |
| Embeddings | Jina `jina-embeddings-v3` (API or local via sentence-transformers) |
| LLMs | Groq (`gpt-oss-120b`) or Claude for answers; Claude Haiku for repo summaries |
| Data source | GitHub Search, REST and GraphQL APIs |
| Tooling | uv, Docker Compose, pytest, ruff, mypy |

---

## Getting started

### Prerequisites

- Docker and Docker Compose
- [uv](https://docs.astral.sh/uv/) and Python 3.12 (for scripts and tests)
- A GitHub personal access token
- A Jina API key ([free tier](https://jina.ai/embeddings/)) for embeddings
- A Groq API key ([free](https://console.groq.com/keys)) for `/ask`. `/search` works without one.

### 1. Configure

```bash
cp .env.example .env
# then set at least: GITHUB__TOKEN, JINA_API_KEY, GROQ_API_KEY
```

Every setting is documented inline in [.env.example](.env.example).

### 2. Start the stack

```bash
docker compose up -d --build
```

| Service | URL |
|---|---|
| API and interactive docs | http://localhost:8000/docs |
| Airflow | http://localhost:8080 |
| OpenSearch Dashboards | http://localhost:5601 |
| OpenSearch | http://localhost:9200 |
| PostgreSQL | localhost:5432 |

### 3. Build the catalog

Trigger the DAGs in Airflow in this order: discovery → enrichment → chunking → embedding. Alternatively, run the first stages without Airflow:

```bash
uv sync
uv run python scripts/migrate_schema.py       # apply column migrations (idempotent)
uv run python scripts/smoke_test.py           # discover → enrich → chunk
uv run python scripts/summarize_repos.py      # LLM summaries for the next 50 repos
```

Then run `readme_embedding_indexer` (or `scripts/embed_local.py` if you have a GPU) to make the repos searchable.

### 4. Query

```bash
# Ranked repos with evidence
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "local LLM inference server with an OpenAI-compatible API", "top_k": 5,
       "filters": {"language": "Python", "min_stars": 500}}'

# Recommendation written by the LLM, with citations
curl -X POST http://localhost:8000/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "Which framework should I use to build a multi-agent workflow with tool calling?"}'
```

Available filters: `language`, `use_domain`, `quality_tier`, `min_stars`, `include_archived`.

Or use the Gradio UI, which shows ranked results with per-method ranks and the LLM answer side by side:

```bash
uv run python ui/gradio_app.py    # → http://localhost:7861
```

### Run the tests

```bash
uv run pytest
```

---

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Service health |
| `POST` | `/api/v1/search` | Hybrid search. Returns one ranked result per repo, with scores, per-method ranks (BM25 / vector / fused) and matching README evidence. |
| `POST` | `/api/v1/ask` | Retrieves candidates, then returns an LLM answer with cited recommendations and a confidence level. If generation fails, it returns `502` along with the repos it retrieved. |

Full request and response schemas are at `/docs` once the API is running.

---

## Project structure

```text
ai-oss-finder/
├── airflow/dags/            # Scheduled DAGs
│   └── github_ingestion/    # Discovery, enrichment, snapshots, chunking, embedding, scoring
├── src/
│   ├── routers/             # /health, /search, /ask
│   ├── services/
│   │   ├── github/          # Rate-limited GitHub client + domain classifier
│   │   ├── indexing/        # Markdown parser, README chunker, signal extraction
│   │   ├── embeddings/      # Jina API / local clients, rate limiter
│   │   ├── opensearch/      # Index mapping, RRF pipeline, hybrid query
│   │   ├── rag/             # Chunk → repo grouping and ranking
│   │   ├── llm/             # Groq + Claude clients, grounded prompts
│   │   └── scoring/         # Combined score, tiers, activity / trending
│   ├── models/              # SQLAlchemy models
│   ├── schemas/             # Pydantic request/response schemas
│   └── config.py            # Settings and capacity profiles
├── ui/                      # Gradio app for trying /search and /ask
├── scripts/                 # Migrations, smoke test, summarizer, local embedder
├── docs/                    # Design docs
├── tests/
└── compose.yml
```

---

## Roadmap

- Freshness tiering: refresh popular, fast-moving repos more often than dormant ones.
- The remaining phases of the [ingestion scalability plan](docs/hld-ingestion-scalability.md).
