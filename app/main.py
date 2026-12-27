import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field


MODEL_PATH = Path(
    os.environ.get(
        "MODEL_PATH",
        Path(__file__).resolve().parents[1] / "models" / "churn_pipeline.joblib",
    )
)
MODEL_BUNDLE = joblib.load(MODEL_PATH)
MODEL = MODEL_BUNDLE["model"]
MODEL_METADATA = MODEL_BUNDLE["metadata"]
if set(MODEL.classes_) != {"No", "Yes"}:
    raise ValueError("The configured model must have 'No' and 'Yes' classes.")

MODEL_FEATURES = (
    "Age",
    "Gender",
    "Tenure",
    "MonthlyCharges",
    "Contract",
    "PaymentMethod",
    "TotalCharges",
)


class ChurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Age: int = Field(ge=18, le=80, description="Customer age in years")
    Gender: Literal["Female", "Male", "Other"]
    Tenure: int = Field(ge=1, le=72, description="Customer tenure in months")
    MonthlyCharges: float = Field(ge=10, le=150)
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaymentMethod: Literal[
        "Bank transfer", "Credit card", "Electronic check", "Mailed check"
    ]
    TotalCharges: float = Field(ge=0)


class ChurnResponse(BaseModel):
    prediction: Literal["No", "Yes"]
    churn_probability: float = Field(ge=0, le=1)
    model_version: str


app = FastAPI(
    title="Telecom Customer Churn Prediction",
    description=(
        "Demo API for a Logistic Regression model trained on synthetic "
        "telecom customer data."
    ),
    version=MODEL_METADATA["model_version"],
)


@app.get("/", include_in_schema=False)
def demo_page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health", tags=["service"])
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "model": "Logistic Regression",
        "model_version": MODEL_METADATA["model_version"],
    }


@app.post("/predict", response_model=ChurnResponse, tags=["prediction"])
def predict(request: ChurnRequest) -> ChurnResponse:
    row = pd.DataFrame([request.model_dump()], columns=MODEL_FEATURES)
    prediction = str(MODEL.predict(row)[0])
    class_index = list(MODEL.classes_).index("Yes")
    churn_probability = float(MODEL.predict_proba(row)[0][class_index])
    return ChurnResponse(
        prediction=prediction,
        churn_probability=churn_probability,
        model_version=MODEL_METADATA["model_version"],
    )
