# House Price Prediction MLOps Pipeline (ICS3306 Assignment 2)

End-to-end ML pipeline for California house price prediction using **Apache Airflow**, **MLflow**, **XGBoost** and **FastAPI**, run in Google Colab.

## Project structure

```
dags/house_price_pipeline.py   Airflow DAG: train_models >> select_best_model
src/training_data.py           Trains 4 XGBoost configurations, logs each run to MLflow
src/select_best.py             Picks the lowest-RMSE run, registers it as house-price-model@champion
app/main.py                    FastAPI app serving POST /predict
requirements.txt               Library versions used
```

Dataset: [California Housing Prices (Kaggle)](https://www.kaggle.com/datasets/camnugent/california-housing-prices), saved as `data/housing.csv`.

## Results

| Run | n_estimators | max_depth | learning_rate | RMSE ($) | MAE ($) | R2 |
|---|---|---|---|---|---|---|
| xgb_run_1 | 100 | 3 | 0.3 | 51,415 | 35,343 | 0.798 |
| xgb_run_2 | 300 | 5 | 0.1 | 46,837 | 31,186 | 0.833 |
| xgb_run_3 | 600 | 6 | 0.05 | 45,191 | 29,813 | 0.844 |
| **xgb_run_4** | **1000** | **8** | **0.03** | **44,423** | **28,825** | **0.849** |

Best model: `xgb_run_4`, registered as `models:/house-price-model@champion`.

## How to run (Google Colab)

1. `pip install -r requirements.txt`, mount Google Drive, put the dataset at `data/housing.csv`.
2. Start MLflow: `mlflow server --backend-store-uri sqlite:////content/mlflow.db --host 127.0.0.1 --port 5000`
   (in Colab also add `--allowed-hosts "*.codatalab-user-runtimes.internal:*"` and `--cors-allowed-origins "https://*.colab.dev"`).
3. Train and select: `python src/training_data.py` then `python src/select_best.py`.
4. Orchestrate: `AIRFLOW__API__PORT=8081 airflow standalone`, then trigger the `house_price_pipeline` DAG.
5. Serve: `uvicorn app.main:app --port 8000`, open `/docs`.

## API endpoint

`POST http://127.0.0.1:8000/predict`

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"longitude":-121.5,"latitude":38.2,"housing_median_age":17,"total_rooms":3100,"total_bedrooms":560,"population":1450,"households":520,"median_income":6.3,"ocean_proximity":"INLAND"}'
```

Response: `{"predicted_price": 214195.91, "model_uri": "models:/house-price-model@champion"}`
