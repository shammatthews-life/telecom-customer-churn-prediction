# Telecom Customer Churn Prediction

[![Live demo](https://img.shields.io/badge/Live-Demo-blue)](https://huggingface.co/spaces/PATHCHANGE/telecom-customer-churn-demo)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

> An end-to-end machine learning project that moves from exploratory analysis
> to a reproducible model, FastAPI service, Docker container, and live browser demo.

**Live demo:** https://pathchange-telecom-customer-churn-demo.static.hf.space/

**Project repository:** https://github.com/shammatthews-life/telecom-customer-churn-prediction

---

## Overview

This project predicts whether a telecom customer is likely to churn based on
age, tenure, billing, contract type, and payment behavior. It uses a
synthetic 100,000-row dataset and is designed as a portfolio demonstration of
the complete model deployment lifecycle.

| Area | Result |
|---|---|
| Dataset | 100,000 synthetic telecom customers |
| Baseline model | Logistic Regression |
| Held-out accuracy | **72.35%** |
| Churn-class F1 score | **0.531** |
| API | FastAPI with request validation |
| Deployment | Free Hugging Face Static Space |
| Container | Docker-ready FastAPI service |

## Try it

Open the [live churn demo](https://pathchange-telecom-customer-churn-demo.static.hf.space/)
and enter a customer profile. The demo runs entirely in the browser and does
not send entered values to a server.

The repository also includes:

- an interactive browser demo;
- a validated prediction API;
- a Docker deployment;
- reproducible training code;
- a trained model artifact;
- tests for API and demo behavior.

## Project architecture

```mermaid
flowchart LR
    A[Synthetic telecom dataset] --> B[Data preprocessing]
    B --> C[Train/test split]
    C --> D[Logistic Regression pipeline]
    D --> E[Model artifact]
    E --> F[FastAPI prediction API]
    E --> G[Browser-side static demo]
    F --> H[Docker container]
    G --> I[Hugging Face Static Space]
```

The preprocessing pipeline handles missing numeric values, standardizes numeric
features, imputes categorical values, and applies one-hot encoding. The static
demo uses exported model coefficients and preprocessing parameters, so it has
no runtime Python or server dependency.

## Model comparison

The notebook evaluates several classifiers:

| Model | Testing accuracy | F1 score |
|---|---:|---:|
| Logistic Regression | 72.35% | 0.5309 |
| Decision Tree | 72.99% | 0.6164 |
| Random Forest | 76.02% | 0.6075 |
| Tuned XGBoost | 76.01% | 0.6073 |

Logistic Regression is the production baseline because it is compact,
interpretable, and reproduces reliably as a deployment artifact.

## Repository structure

```text
app/
  main.py                 FastAPI application
  static/index.html       Local API demo
models/
  churn_pipeline.joblib   Trained preprocessing and model pipeline
scripts/
  train_model.py          Reproducible model training
static/
  index.html              Browser-side Hugging Face demo
  model_params.json       Exported model parameters
tests/
  test_api.py             API and demo tests
Dockerfile                FastAPI container definition
requirements*.txt         Runtime dependencies
PROJECT_PRESENTATION.md   Slide-style project presentation
```

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-api.txt -r requirements-dev.txt
uvicorn app.main:app --reload
```

- Demo: http://127.0.0.1:8000/
- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## Prediction API

`POST /predict`

```json
{
  "Age": 32,
  "Gender": "Male",
  "Tenure": 62,
  "MonthlyCharges": 142.11,
  "Contract": "One year",
  "PaymentMethod": "Electronic check",
  "TotalCharges": 5322.85
}
```

The response contains a `Yes` or `No` prediction, the churn probability,
and the model version.

```json
{
  "prediction": "No",
  "churn_probability": 0.1616,
  "model_version": "1.0.0"
}
```

## Docker

```powershell
docker build -t telecom-churn-api .
docker run --rm -p 7860:7860 telecom-churn-api
```

Open http://localhost:7860/ for the demo and
http://localhost:7860/docs for the API.

Docker is optional for the public Hugging Face demo because the hosted static
version runs without a server or paid runtime.

## Train again

Download `synthetic_customer_churn_100k.csv` from the
[source dataset](https://www.kaggle.com/datasets/dhrubangtalukdar/telco-customer-churn-data)
into `data/`, then run:

```powershell
python scripts/train_model.py
```

The script recreates the notebook's split and pipeline and writes
`models/churn_pipeline.joblib`.

## Tests

```powershell
python -m pytest -q
```

Tests cover health, successful prediction, invalid ranges, unknown fields,
demo rendering, and browser demo behavior.

## Dataset and responsible use

The source data is synthetic and licensed under Apache-2.0. It contains no real
customer information and should not be used to make real-world decisions about
people. The demo is provided for education and portfolio demonstration.

## Presentation

See [PROJECT_PRESENTATION.md](./PROJECT_PRESENTATION.md) for a slide-style
overview of the problem, approach, deployment, and validation.
