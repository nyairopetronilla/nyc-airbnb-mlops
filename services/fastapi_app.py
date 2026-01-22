from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import json

app = FastAPI(title="NYC Airbnb Price Predictor")

MODEL_PATH = Path("serving/model_pipeline.joblib")
META_PATH = Path("serving/model_metadata.json")

model = joblib.load(MODEL_PATH)
meta = json.loads(META_PATH.read_text(encoding="utf-8"))
features = meta["feature_columns"]["numeric"] + meta["feature_columns"]["categorical"]


class Request(BaseModel):
    latitude: float
    longitude: float
    minimum_nights: float | None = None
    number_of_reviews: float | None = None
    reviews_per_month: float | None = None
    calculated_host_listings_count: float | None = None
    availability_365: float | None = None
    neighbourhood_group: str | None = None
    neighbourhood: str | None = None
    room_type: str | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: Request):
    payload = req.model_dump()
    # Build a dataframe with exactly the columns expected
    row = {f: payload.get(f) for f in features}
    X = pd.DataFrame([row])
    y_log = float(model.predict(X)[0])
    y_price = float(np.expm1(y_log))
    return {"predicted_price": y_price, "predicted_log1p": y_log}

@app.get("/")
def root():
    return {"message": "NYC Airbnb Price Predictor. Visit /docs for Swagger UI."}

