"""
main.py - FastAPI app that serves the best house-price model.

Start it with:   uvicorn app.main:app --port 8000
Then open:       the Swagger UI link printed by the next cell
"""
import os
from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_URI = "models:/house-price-model@champion"

mlflow.set_tracking_uri(TRACKING_URI)
model = mlflow.sklearn.load_model(MODEL_URI)

app = FastAPI(title="House Price Prediction API", version="1.0")


class HouseFeatures(BaseModel):
    """The input: one house. Pydantic rejects missing or wrong-type fields."""
    longitude: float = Field(..., examples=[-122.25])
    latitude: float = Field(..., examples=[37.85])
    housing_median_age: float = Field(..., examples=[30])
    total_rooms: float = Field(..., examples=[2500])
    total_bedrooms: float = Field(..., examples=[450])
    population: float = Field(..., examples=[1100])
    households: float = Field(..., examples=[420])
    median_income: float = Field(..., examples=[5.2])
    ocean_proximity: Literal["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"] = Field(
        ..., examples=["NEAR BAY"]
    )


class Prediction(BaseModel):
    predicted_price: float
    model_uri: str


@app.get("/")
def health():
    return {"status": "ok", "model": MODEL_URI}


@app.post("/predict", response_model=Prediction)
def predict(house: HouseFeatures):
    X = pd.DataFrame([house.model_dump()])
    price = float(model.predict(X)[0])
    return Prediction(predicted_price=round(price, 2), model_uri=MODEL_URI)
