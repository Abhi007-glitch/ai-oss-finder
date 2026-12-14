import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.config import get_settings
from src.db.factory import make_database
from src.routers import ask, ping, search
from src.services.embeddings.factory import make_embeddings_service
from src.services.llm.factory import make_llm_client
from src.services.opensearch.factory import make_opensearch_client
from src.services.rag.retriever import RepoRetriever

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    db = make_database()
    opensearch = make_opensearch_client()  # lru_cached: Settings (has lists) is unhashable
    embeddings = make_embeddings_service(settings)
    llm = make_llm_client(settings)

    app.state.settings = settings
    app.state.db = db
    app.state.opensearch = opensearch
    app.state.retriever = RepoRetriever(
        opensearch,
        embeddings,
        db,
        candidate_chunks=settings.rag.candidate_chunks,
        chunks_per_repo=settings.rag.chunks_per_repo,
        relevance_weight=settings.rag.relevance_weight,
        doc_type_weights=settings.rag.doc_type_weights,
    )
    app.state.llm = llm
    yield
    await embeddings.close()
    await llm.close()
    db.teardown()


app = FastAPI(
    title="AI OSS Finder",
    description="GitHub-powered AI open-source repository discovery",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(ping.router, prefix="/api/v1")
app.include_router(search.router, prefix="/api/v1")
app.include_router(ask.router, prefix="/api/v1")
