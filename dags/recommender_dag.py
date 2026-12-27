"""Weekly Airflow pipeline: check drift, retrain (with the quality gate), monitor.

Set RECOMMENDER_DIR to the project folder, RECOMMENDER_PYTHON to the Python that has
requirements.txt installed, and RECOMMENDER_DATA to the newest data file.
"""
import os
from datetime import datetime

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

folder = os.environ.get("RECOMMENDER_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
python = os.environ.get("RECOMMENDER_PYTHON", "python")
data = os.environ.get("RECOMMENDER_DATA", "amazon.csv")

with DAG("recommender_pipeline", start_date=datetime(2026, 1, 1), schedule="@weekly", catchup=False):
    def step(name, command):
        return BashOperator(task_id=name, cwd=folder, bash_command=f'"{python}" mlops.py {command}')

    drift = step("drift_check", f'drift "{data}"')
    retrain = step("retrain", f'retrain "{data}"')
    monitor = step("monitor", "monitor")
    drift >> retrain >> monitor
