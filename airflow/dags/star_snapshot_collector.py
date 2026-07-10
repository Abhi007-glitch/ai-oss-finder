from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from github_ingestion.reporting import generate_pipeline_report
from github_ingestion.snapshots import collect_star_snapshots

default_args = {
    "owner": "ai-oss-finder",
    "depends_on_past": False,
    "start_date": datetime(2026, 1, 1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=15),
}

dag = DAG(
    "star_snapshot_collector",
    default_args=default_args,
    description="Daily star count snapshots for velocity calculation",
    schedule="0 6 * * *",  # Daily 6AM UTC (after discovery)
    max_active_runs=1,
    catchup=False,
    tags=["github", "snapshots", "velocity", "phase1"],
)

snapshot_task = PythonOperator(
    task_id="collect_star_snapshots",
    python_callable=collect_star_snapshots,
    dag=dag,
)

report_task = PythonOperator(
    task_id="generate_report",
    python_callable=generate_pipeline_report,
    dag=dag,
)

snapshot_task >> report_task
