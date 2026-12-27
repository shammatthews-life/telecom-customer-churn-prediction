import gradio as gr

from app.main import ChurnRequest, predict


def predict_churn(
    age: int,
    gender: str,
    tenure: int,
    monthly_charges: float,
    contract: str,
    payment_method: str,
    total_charges: float,
) -> tuple[str, float]:
    request = ChurnRequest(
        Age=age,
        Gender=gender,
        Tenure=tenure,
        MonthlyCharges=monthly_charges,
        Contract=contract,
        PaymentMethod=payment_method,
        TotalCharges=total_charges,
    )
    response = predict(request)
    label = "Likely to churn" if response.prediction == "Yes" else "Not likely to churn"
    return label, round(response.churn_probability * 100, 1)


demo = gr.Interface(
    fn=predict_churn,
    inputs=[
        gr.Number(label="Age (years)", value=32, precision=0, minimum=18, maximum=80),
        gr.Dropdown(["Female", "Male", "Other"], label="Gender", value="Male"),
        gr.Number(
            label="Tenure (months)", value=62, precision=0, minimum=1, maximum=72
        ),
        gr.Number(
            label="Monthly charges", value=142.11, minimum=10, maximum=150
        ),
        gr.Dropdown(
            ["Month-to-month", "One year", "Two year"],
            label="Contract",
            value="One year",
        ),
        gr.Dropdown(
            ["Bank transfer", "Credit card", "Electronic check", "Mailed check"],
            label="Payment method",
            value="Electronic check",
        ),
        gr.Number(label="Total charges", value=5322.85, minimum=0),
    ],
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Number(label="Estimated churn probability (%)"),
    ],
    examples=[
        [32, "Male", 62, 142.11, "One year", "Electronic check", 5322.85],
        [58, "Female", 3, 125.00, "Month-to-month", "Mailed check", 375.00],
    ],
    title="Telecom Customer Churn Prediction",
    description=(
        "Estimate churn probability with the project's Logistic Regression "
        "baseline. This educational demo uses synthetic data (72.35% held-out "
        "accuracy) and is not for real customer decisions."
    ),
)


if __name__ == "__main__":
    demo.launch()
