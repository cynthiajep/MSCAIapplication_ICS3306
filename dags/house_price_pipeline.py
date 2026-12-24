"""
house_price_pipeline.py - Airflow DAG that runs the ML workflow.

    train_models  >>  select_best_model

Task 1 trains every hyperparameter combination and logs each run to MLflow.
Task 2 queries MLflow, picks the lowest-RMSE run and registers it.
"""
import os
import sys
from datetime import datetime

from airflow.sdk import dag, task  #


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))


@dag(
    dag_id="house_price_pipeline",
    description="Train XGBoost models, log to MLflow, register the best one",
    schedule=None,
    start_date=datetime(2026, 12, 1),
    catchup=False,
    tags=["mlops", "assignment"],
)
def house_price_pipeline():

    @task
    def train_models():
        from training_data import train_and_log
        train_and_log()

    @task
    def select_best_model():
        from select_best import select_and_register_best
        return select_and_register_best()

    train_models() >> select_best_model()


house_price_pipeline()
