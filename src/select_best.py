
import os

import mlflow
from mlflow.tracking import MlflowClient

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "house-price-prediction"
MODEL_NAME = "house-price-model"
PRIMARY_METRIC = "rmse" 


def select_and_register_best():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

   
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{PRIMARY_METRIC} ASC"],
    )
    if runs.empty:
        raise RuntimeError("No finished runs found. Run the training script first.")

    best = runs.iloc[0]
    best_run_id = best["run_id"]
    print("All runs, best first:")
    print(runs[["tags.mlflow.runName", "metrics.rmse", "metrics.mae", "metrics.r2"]].to_string(index=False))
    print(f"\nBest run: {best['tags.mlflow.runName']} ({best_run_id}) RMSE={best['metrics.rmse']:,.0f}")

   
    model_uri = f"runs:/{best_run_id}/model"
    version = mlflow.register_model(model_uri, MODEL_NAME)

   
    client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
    client.set_model_version_tag(MODEL_NAME, version.version, "rmse", f"{best['metrics.rmse']:.2f}")
    print(f"Registered {MODEL_NAME} version {version.version} with alias 'champion'")
    return best_run_id


if __name__ == "__main__":
    select_and_register_best()
