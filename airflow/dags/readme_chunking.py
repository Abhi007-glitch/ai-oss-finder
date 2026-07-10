from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from github_ingestion.chunking import chunk_unprocessed_readmes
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
    "readme_chunking",
    default_args=default_args,
    description="Phase 2: parse & chunk unprocessed READMEs into section-aware chunks",
    schedule="0 7 * * *",  # Daily 7AM UTC (after star snapshots at 6AM)
    max_active_runs=1,
    catchup=False,
    tags=["github", "chunking", "phase2"],
)

chunk_task = PythonOperator(
    task_id="chunk_unprocessed_readmes",
    python_callable=chunk_unprocessed_readmes,
    dag=dag,
)

report_task = PythonOperator(
    task_id="generate_report",
    python_callable=generate_pipeline_report,
    dag=dag,
)

chunk_task >> report_task
