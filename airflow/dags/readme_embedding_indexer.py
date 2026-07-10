from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from github_ingestion.embedding import embed_and_index_repos
from github_ingestion.reporting import generate_pipeline_report

default_args = {
    "owner": "ai-oss-finder",
    "depends_on_past": False,
    "start_date": datetime(2026, 1, 1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

dag = DAG(
    "readme_embedding_indexer",
    default_args=default_args,
    description="Phase 3: embed README chunks (Jina) and index into OpenSearch for hybrid search",
    schedule="0 8 * * *",  # Daily 8AM UTC (after chunking at 7AM)
    max_active_runs=1,
    catchup=False,
    tags=["github", "embedding", "opensearch", "phase3"],
)

embed_task = PythonOperator(
    task_id="embed_and_index_repos",
    python_callable=embed_and_index_repos,
    dag=dag,
)

report_task = PythonOperator(
    task_id="generate_report",
    python_callable=generate_pipeline_report,
    dag=dag,
)

embed_task >> report_task
