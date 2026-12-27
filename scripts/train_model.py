import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = ["Tenure", "MonthlyCharges", "TotalCharges", "Age"]
CATEGORICAL_FEATURES = ["Gender", "Contract", "PaymentMethod"]
REQUIRED_COLUMNS = [
    "CustomerID",
    "Age",
    "Gender",
    "Tenure",
    "MonthlyCharges",
    "Contract",
    "PaymentMethod",
    "TotalCharges",
    "Churn",
]
MODEL_VERSION = "1.0.0"


def build_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("logistic", LogisticRegression(random_state=42)),
        ]
    )


def train(data_path: Path, output_path: Path) -> dict[str, object]:
    data = pd.read_csv(data_path)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    if set(data["Churn"].dropna().unique()) != {"No", "Yes"}:
        raise ValueError("Churn labels must contain both 'No' and 'Yes'.")

    features = data.drop(columns=["Churn"])
    target = data["Churn"]
    outer_train, _, outer_target, _ = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=42,
        stratify=target,
    )
    train_features, test_features, train_target, test_target = train_test_split(
        outer_train,
        outer_target,
        test_size=0.25,
        random_state=42,
        stratify=outer_target,
    )

    model = build_pipeline()
    model.fit(train_features, train_target)
    predictions = model.predict(test_features)
    metrics = {
        "test_accuracy": float(accuracy_score(test_target, predictions)),
        "test_f1": float(f1_score(test_target, predictions, pos_label="Yes")),
    }
    metadata = {
        "model_version": MODEL_VERSION,
        "model_name": "Logistic Regression",
        "training_rows": int(len(train_features)),
        "features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        **metrics,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metadata": metadata}, output_path)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the notebook's Logistic Regression churn baseline."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/synthetic_customer_churn_100k.csv"),
        help="Path to the synthetic churn CSV dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/churn_pipeline.joblib"),
        help="Where to save the trained pipeline.",
    )
    args = parser.parse_args()
    metadata = train(args.data, args.output)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
