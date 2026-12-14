FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        "fastapi[standard]>=0.115.12" \
        "uvicorn>=0.34.0" \
        "pydantic>=2.11.3" \
        "pydantic-settings>=2.8.1" \
        "sqlalchemy>=2.0.0" \
        "psycopg2-binary>=2.9.10" \
        "alembic>=1.13.3" \
        "httpx>=0.28.1" \
        "tenacity>=8.2.0" \
        "python-dateutil>=2.9.0.post0" \
        "opensearch-py>=2.4.0" \
        "groq>=1.7.0"

COPY src /app/src

EXPOSE 8000

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
