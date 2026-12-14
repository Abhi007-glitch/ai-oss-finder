"""Minimal UI for trying the RAG flow: search repos or ask for a recommendation.

Talks to the API over HTTP, so start the API first:
    uv run uvicorn src.main:app --port 8000      (or: docker compose up -d api)
    uv run python ui/gradio_app.py               -> http://localhost:7861
Set API_URL to point at another API instance.
"""

import os

import gradio as gr
import httpx

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = httpx.Timeout(120.0)

LANGUAGES = ["", "Python", "TypeScript", "JavaScript", "Go", "Rust", "C++", "Java", "Swift"]
TABLE_HEADERS = [
    "Repo", "Stars", "Language", "Last push", "Score", "Relevance", "Quality",
    # Display-only: how each search method placed the repo (1 = best, "-" = not in its top results).
    "Hybrid score", "Hybrid rank", "Keyword rank", "Semantic rank",
]


def _rank(value) -> str:
    return "-" if value is None else str(value)


def _filters(language: str, min_stars: float) -> dict:
    out: dict = {}
    if language:
        out["language"] = language
    if min_stars:
        out["min_stars"] = int(min_stars)
    return out


def _rows(repos: list) -> list:
    return [
        [
            f"[{r['full_name']}]({r.get('url') or 'https://github.com/' + r['full_name']})",
            r.get("stars"),
            r.get("language") or "",
            (r.get("last_push") or "")[:10],
            r["final_score"],
            r["relevance"],
            r["quality"],
            r.get("hybrid_score"),
            _rank(r.get("hybrid_rank")),
            _rank(r.get("keyword_rank")),
            _rank(r.get("semantic_rank")),
        ]
        for r in repos
    ]


def _search_md(repos: list, mode: str) -> str:
    if not repos:
        return "No matching repositories."
    parts = [f"_Search mode: {mode}_\n"]
    for r in repos:
        summary = r.get("summary") or r.get("description") or ""
        parts.append(f"**[{r['full_name']}]({r.get('url')})** — {summary}")
        for ev in r.get("evidence", [])[:2]:
            title = ev.get("section_title") or ev["doc_type"]
            parts.append(f"> *{title}*: {ev['snippet'][:240]}")
        parts.append("")
    return "\n".join(parts)


def run(query: str, mode: str, language: str, min_stars: float, top_k: float):
    if not query or len(query.strip()) < 2:
        return "Enter a query.", []
    body = {"query": query.strip(), "top_k": int(top_k), "filters": _filters(language, min_stars)}
    endpoint = "/api/v1/ask" if mode == "Ask" else "/api/v1/search"
    try:
        resp = httpx.post(f"{API_URL}{endpoint}", json=body, timeout=TIMEOUT)
    except httpx.HTTPError as e:
        return f"**Could not reach the API at {API_URL}:** {e}", []

    try:
        data = resp.json()
    except ValueError:
        return f"**Error {resp.status_code}:** {resp.text[:500]}", []
    if resp.status_code != 200:
        detail = data.get("detail", data)
        if isinstance(detail, dict) and "repos_considered" in detail:
            # /ask failed at the LLM step but retrieval worked: still show the repos.
            return f"**{detail.get('error')}**\n\nShowing retrieved repos instead.", _rows(detail["repos_considered"])
        return f"**Error {resp.status_code}:** {detail}", []

    if mode == "Ask":
        md = [data["answer"], ""]
        if data["recommendations"]:
            md.append("**Recommended:**")
            md += [f"- [{rec['full_name']}]({rec.get('url')}) — {rec['reason']}" for rec in data["recommendations"]]
        md.append(f"\n_confidence: {data['confidence']} · search: {data['search_mode']} · model: {data.get('model')}_")
        return "\n".join(md), _rows(data["repos_considered"])
    return _search_md(data["repos"], data["search_mode"]), _rows(data["repos"])


with gr.Blocks(title="AI OSS Finder") as demo:
    gr.Markdown("# AI OSS Finder\nDescribe what you need; get matching open-source AI projects.")
    with gr.Row():
        query = gr.Textbox(label="What do you need?", placeholder="e.g. serve Llama models locally behind an OpenAI-compatible API", scale=4)
        mode = gr.Radio(["Search", "Ask"], value="Ask", label="Mode", scale=1)
    with gr.Row():
        language = gr.Dropdown(LANGUAGES, value="", label="Language", allow_custom_value=True)
        min_stars = gr.Number(value=0, label="Min stars", precision=0)
        top_k = gr.Slider(1, 10, value=5, step=1, label="Repos")
    go = gr.Button("Go", variant="primary")
    output = gr.Markdown()
    table = gr.Dataframe(headers=TABLE_HEADERS, datatype=["markdown", "number", "str", "str", "number", "number", "number"], interactive=False)

    go.click(run, [query, mode, language, min_stars, top_k], [output, table])
    query.submit(run, [query, mode, language, min_stars, top_k], [output, table])


if __name__ == "__main__":
    demo.launch(server_port=int(os.getenv("UI_PORT", "7861")))
