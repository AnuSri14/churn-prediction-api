import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException

from app.schema import CustomerData, PredictionResponse

MODEL_PATH = Path("models/churn_model.joblib")
API_KEY = os.getenv("API_KEY", "demo-key-123")

app = FastAPI(
    title="Customer Churn Prediction API",
    description="FastAPI service for real-time telecom customer churn prediction.",
    version="1.0",
)

model = None


@app.on_event("startup")
def load_model():
    global model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Run `python train_model.py` before starting the API."
        )
    model = joblib.load(MODEL_PATH)


@app.get("/")
def root():
    return {"message": "Customer Churn Prediction API is running", "status": "ok"}


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerData, x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

    input_df = pd.DataFrame([customer.model_dump()])
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    churn_probability = float(probabilities[list(model.classes_).index("Yes")])

    return PredictionResponse(
        prediction=str(prediction),
        churn_probability=round(churn_probability, 4),
        model_version="1.0",
    )
