import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parents[1]
# Project root, so `src.*` imports resolve.
sys.path.insert(0, str(_ROOT))
# Mirror Airflow's DAG folder on path, so `github_ingestion.*` imports resolve
# (DAG task callables live under airflow/dags/github_ingestion).
sys.path.insert(0, str(_ROOT / "airflow" / "dags"))
