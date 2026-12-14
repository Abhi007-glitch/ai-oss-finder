from fastapi import APIRouter, Request
from sqlalchemy import text

from src.schemas.api.health import HealthResponse, ServiceStatus

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(request: Request) -> HealthResponse:
    db = request.app.state.db
    services = {}
    overall_status = "ok"

    try:
        with db.get_session() as session:
            session.execute(text("SELECT 1"))
        services["database"] = ServiceStatus(status="healthy", message="Connected")
    except Exception as e:
        services["database"] = ServiceStatus(status="unhealthy", message=str(e))
        overall_status = "degraded"

    opensearch = getattr(request.app.state, "opensearch", None)
    if opensearch is not None:
        stats = opensearch.get_index_stats()
        if opensearch.health_check() and stats.get("exists"):
            services["opensearch"] = ServiceStatus(
                status="healthy", message=f"{stats['index_name']}: {stats['document_count']} docs"
            )
        else:
            services["opensearch"] = ServiceStatus(status="unhealthy", message=stats.get("error") or "index missing")
            overall_status = "degraded"

    from src.config import get_settings
    settings = get_settings()

    return HealthResponse(
        status=overall_status,
        version=settings.app_version,
        environment=settings.environment,
        service_name=settings.service_name,
        services=services,
    )
