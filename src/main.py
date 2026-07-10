from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.db.factory import make_database
from src.routers import ping


@asynccontextmanager
async def lifespan(app: FastAPI):
    db = make_database()
    app.state.db = db
    yield
    db.teardown()


app = FastAPI(
    title="AI OSS Finder",
    description="GitHub-powered AI open-source repository discovery",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(ping.router, prefix="/api/v1")
