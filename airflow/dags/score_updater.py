from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from github_ingestion.reporting import generate_pipeline_report
from github_ingestion.scoring import recompute_all_scores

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
    "score_updater",
    default_args=default_args,
    description="Weekly recompute of all scores from stored data (no API calls)",
    schedule="0 0 * * 0",  # Sunday midnight UTC
    max_active_runs=1,
    catchup=False,
    tags=["github", "scoring", "phase1"],
)

score_task = PythonOperator(
    task_id="recompute_all_scores",
    python_callable=recompute_all_scores,
    dag=dag,
)

report_task = PythonOperator(
    task_id="generate_report",
    python_callable=generate_pipeline_report,
    dag=dag,
)

score_task >> report_task
