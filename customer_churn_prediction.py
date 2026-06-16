from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


MODEL_PATH = Path("churn_model.pkl")


def load_data(path: str | None) -> pd.DataFrame:
    if path:
        return pd.read_csv(path)

    features, target = make_classification(
        n_samples=1500,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        weights=[0.72, 0.28],
        random_state=42,
    )
    df = pd.DataFrame(
        features,
        columns=["tenure", "monthly_charges", "total_charges", "support_calls", "usage_score", "contract_score"],
    )
    df["gender"] = np.where(df.index % 2 == 0, "Female", "Male")
    df["contract_type"] = np.where(df["contract_score"] > 0.2, "Month-to-month", "Annual")
    df["monthly_charges"] = np.abs(df["monthly_charges"] * 35 + 75)
    df["total_charges"] = np.abs(df["total_charges"] * 900 + 1800)
    df["tenure"] = np.abs(df["tenure"] * 12 + 24).round(0)
    df["support_calls"] = np.abs(df["support_calls"] * 2).round(0)
    df = df.drop(columns=["contract_score"])
    df["Churn"] = target
    return df


def build_pipeline(model) -> Pipeline:
    numeric_features = ["tenure", "monthly_charges", "total_charges", "support_calls", "usage_score"]
    categorical_features = ["gender", "contract_type"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def train_models(df: pd.DataFrame) -> dict[str, Pipeline]:
    if "Churn" not in df.columns:
        raise ValueError("Dataset must contain a target column named 'Churn'.")

    x = df.drop(columns=["Churn"])
    y = df["Churn"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    models = {
        "LogisticRegression": build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced")),
        "RandomForest": build_pipeline(
            RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
        ),
    }

    trained_models: dict[str, Pipeline] = {}
    for name, pipeline in models.items():
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        probabilities = pipeline.predict_proba(x_test)[:, 1]

        print(f"\n--- {name} ---")
        print("Confusion Matrix")
        print(confusion_matrix(y_test, predictions))
        print("\nClassification Report")
        print(classification_report(y_test, predictions, zero_division=0))
        print(f"ROC-AUC: {roc_auc_score(y_test, probabilities):.3f}")
        trained_models[name] = pipeline

    return trained_models


def save_model(model: Pipeline, path: Path = MODEL_PATH) -> None:
    with path.open("wb") as file:
        pickle.dump(model, file)
    print(f"\nSaved model to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a customer churn prediction model.")
    parser.add_argument("--data", help="Path to a CSV file with a 'Churn' target column.")
    args = parser.parse_args()

    df = load_data(args.data)
    models = train_models(df)
    save_model(models["RandomForest"])


if __name__ == "__main__":
    main()
