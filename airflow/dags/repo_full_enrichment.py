from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from github_ingestion.enrichment import enrich_all_repos
from github_ingestion.reporting import generate_pipeline_report

default_args = {
    "owner": "ai-oss-finder",
    "depends_on_past": False,
    "start_date": datetime(2026, 1, 1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=30),
}

dag = DAG(
    "repo_full_enrichment",
    default_args=default_args,
    description="Monthly deep enrichment of tracked repos (contributors, releases, issues, CI, languages, org, README SHA)",
    schedule="0 3 1 * *",  # 1st of each month, 3AM UTC
    max_active_runs=1,
    catchup=False,
    tags=["github", "enrichment", "phase1"],
)

enrich_task = PythonOperator(
    task_id="enrich_all_repos",
    python_callable=enrich_all_repos,
    dag=dag,
)

report_task = PythonOperator(
    task_id="generate_report",
    python_callable=generate_pipeline_report,
    dag=dag,
)

enrich_task >> report_task
