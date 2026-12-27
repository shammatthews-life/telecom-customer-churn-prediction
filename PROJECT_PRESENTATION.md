# Telecom Customer Churn Prediction

## From Notebook to Production Demo

**An end-to-end machine learning deployment portfolio project**

---

# 1. The Problem

Telecom customers may leave for price, contract, tenure, or payment-related
reasons. A churn model helps organizations identify at-risk accounts and
prioritize retention work.

**Goal:** predict the `Yes` or `No` churn outcome from a synthetic customer
profile and expose the result through a usable interface.

**Important:** the dataset is synthetic, so the model is an educational demo,
not a production decision system.

---

# 2. The Dataset

- 100,000 customer records
- Apache-2.0 licensed synthetic data
- 66.856% retained / 33.144% churned in this generated dataset
- No real customer information

### Features

| Numeric | Categorical |
|---|---|
| Age | Gender |
| Tenure | Contract |
| Monthly charges | Payment method |
| Total charges |  |

---

# 3. Analysis and Modeling

The notebook evaluates:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

The deployment baseline is Logistic Regression with:

- numeric median imputation;
- standard scaling;
- categorical most-frequent imputation;
- one-hot encoding;
- a reproducible 60/20/20 train-validation-test split.

---

# 4. Model Results

| Model | Testing accuracy | F1 score |
|---|---:|---:|
| Logistic Regression | 72.35% | 0.5309 |
| Decision Tree | 72.99% | 0.6164 |
| Random Forest | 76.02% | 0.6075 |
| Tuned XGBoost | 76.01% | 0.6073 |

The deployed Logistic Regression model was selected for a strong balance of
accuracy, portability, reproducibility, and explainability.

---

# 5. Deployment Architecture

```mermaid
flowchart LR
    A[Customer profile] --> B[Validation]
    B --> C[Preprocessing]
    C --> D[Logistic Regression]
    D --> E[Probability]
    D --> F[Yes / No label]
    E --> G[FastAPI response]
    F --> G
    G --> H[Docker container]
```

Deployment surfaces:

1. **FastAPI** for validated machine-to-machine requests.
2. **Docker** for reproducible local and cloud execution.
3. **Hugging Face Static Space** for a free, public browser demo.

---

# 6. Live Demo

**Direct demo:** https://pathchange-telecom-customer-churn-demo.static.hf.space/

**Hugging Face repository:** https://huggingface.co/spaces/PATHCHANGE/telecom-customer-churn-demo

The browser demo performs preprocessing and logistic scoring locally. It does
not upload customer inputs and requires no backend server.

---

# 7. API Contract

### Health check

```text
GET /health
```

### Prediction

```text
POST /predict
```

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

The API validates all ranges and categorical values before scoring.

---

# 8. Validation and Testing

Focused tests verify:

- service health and model metadata;
- successful prediction output;
- probability range;
- invalid age rejection;
- unknown-field rejection;
- demo rendering;
- browser demo behavior.

The test suite passes with **6 tests**.

---

# 9. Reproducibility

Training can be rerun from the public dataset:

```powershell
python scripts/train_model.py
```

The script produces:

```text
models/churn_pipeline.joblib
```

The saved artifact contains both:

- the preprocessing and Logistic Regression pipeline;
- model metadata and held-out metrics.

---

# 10. Security and Responsible Use

- No secrets are stored in the repository.
- Kaggle credentials embedded in the original notebook source were removed.
- The Hugging Face static demo makes no network request with form values.
- Synthetic data is used instead of real customer data.
- Predictions should not influence real customer decisions.

**Reminder:** the original exposed Kaggle API key must be revoked and rotated.

---

# 11. Deliverables

- Trained Logistic Regression artifact
- FastAPI prediction service
- Docker container configuration
- Live Hugging Face Static Space
- Reproducible training script
- API and demo tests
- Project README
- Slide-style project presentation

## Source repository

https://github.com/shammatthews-life/telecom-customer-churn-prediction
