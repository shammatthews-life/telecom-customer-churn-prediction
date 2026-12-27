from fastapi.testclient import TestClient

from app.main import app
from space_app import predict_churn


client = TestClient(app)
VALID_PROFILE = {
    "Age": 32,
    "Gender": "Male",
    "Tenure": 62,
    "MonthlyCharges": 142.11,
    "Contract": "One year",
    "PaymentMethod": "Electronic check",
    "TotalCharges": 5322.85,
}


def test_health_reports_loaded_model():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model": "Logistic Regression",
        "model_version": "1.0.0",
    }


def test_predict_returns_label_and_probability():
    response = client.post("/predict", json=VALID_PROFILE)

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in {"No", "Yes"}
    assert 0 <= body["churn_probability"] <= 1
    assert body["model_version"] == "1.0.0"


def test_predict_rejects_out_of_range_age():
    response = client.post("/predict", json={**VALID_PROFILE, "Age": 17})

    assert response.status_code == 422


def test_predict_rejects_unknown_fields():
    response = client.post("/predict", json={**VALID_PROFILE, "CustomerID": 42})

    assert response.status_code == 422


def test_demo_page_is_served():
    response = client.get("/")

    assert response.status_code == 200
    assert "Telecom churn prediction" in response.text


def test_gradio_demo_returns_prediction_and_percentage():
    label, probability = predict_churn(
        32, "Male", 62, 142.11, "One year", "Electronic check", 5322.85
    )

    assert label in {"Likely to churn", "Not likely to churn"}
    assert 0 <= probability <= 100
