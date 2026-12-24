import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_DIR, "data", "housing.csv")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "house-price-prediction"
TARGET = "median_house_value"

NUMERIC_FEATURES = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
]
CATEGORICAL_FEATURES = ["ocean_proximity"]


SEARCH_SPACE = [
    {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.3},
    {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.1},
    {"n_estimators": 600, "max_depth": 6, "learning_rate": 0.05},
    {"n_estimators": 1000, "max_depth": 8, "learning_rate": 0.03},
]


def load_data():

    df = pd.read_csv(DATA_PATH)
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype(float)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def build_pipeline(params):

    preprocess = ColumnTransformer([

        ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),

        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    model = XGBRegressor(
        random_state=42,
        n_jobs=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        **params,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def train_and_log():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    X_train, X_test, y_train, y_test = load_data()

    for i, params in enumerate(SEARCH_SPACE, start=1):
        run_name = f"xgb_run_{i}"
        with mlflow.start_run(run_name=run_name):

            pipeline = build_pipeline(params)
            pipeline.fit(X_train, y_train)


            preds = pipeline.predict(X_test)
            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
            mae = float(mean_absolute_error(y_test, preds))
            r2 = float(r2_score(y_test, preds))


            mlflow.log_params(params)
            mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2})
            signature = infer_signature(X_test, preds)
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                signature=signature,
                input_example=X_test.head(3),

                skops_trusted_types=[
                    "xgboost.core.Booster",
                    "xgboost.sklearn.XGBRegressor",
                    "numpy.dtype",
                    "sklearn.compose._column_transformer._RemainderColsList",
                ],
            )
            print(f"{run_name}: {params} -> RMSE={rmse:,.0f}  MAE={mae:,.0f}  R2={r2:.3f}")


if __name__ == "__main__":
    train_and_log()
