from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from github_ingestion.discovery import discover_and_store_repos, setup_environment
from github_ingestion.reporting import generate_pipeline_report

default_args = {
    "owner": "ai-oss-finder",
    "depends_on_past": False,
    "start_date": datetime(2026, 1, 1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 0,
    "retry_delay": timedelta(minutes=15),
}

dag = DAG(
    "github_repo_discovery_manual",
    default_args=default_args,
    description=(
        "Unconstrained discovery sweep — runs every signal (discovery/pushed/threshold) "
        "for every topic regardless of sweep_frequency or weekday gating. Manual trigger "
        "only; ignores the Search API rate-limit spreading the scheduled DAG relies on, "
        "so don't put this on a schedule."
    ),
    schedule=None,  # manual trigger only
    max_active_runs=1,
    catchup=False,
    tags=["github", "discovery", "manual", "unconstrained"],
)

setup_task = PythonOperator(
    task_id="setup_environment",
    python_callable=setup_environment,
    dag=dag,
)

discover_task = PythonOperator(
    task_id="discover_and_store_repos",
    python_callable=discover_and_store_repos,
    op_kwargs={"force": True},
    dag=dag,
)

report_task = PythonOperator(
    task_id="generate_report",
    python_callable=generate_pipeline_report,
    dag=dag,
)

setup_task >> discover_task >> report_task
