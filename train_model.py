from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = Path("data/sample_churn_data.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "churn_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"


def create_sample_dataset(path: Path, n_rows: int = 1200) -> None:
    rng = np.random.default_rng(42)

    genders = rng.choice(["Male", "Female"], n_rows)
    senior = rng.choice([0, 1], n_rows, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], n_rows)
    dependents = rng.choice(["Yes", "No"], n_rows, p=[0.30, 0.70])
    tenure = rng.integers(1, 73, n_rows)
    phone_service = rng.choice(["Yes", "No"], n_rows, p=[0.90, 0.10])
    internet_service = rng.choice(["DSL", "Fiber optic", "No"], n_rows, p=[0.35, 0.45, 0.20])
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n_rows, p=[0.55, 0.25, 0.20])
    paperless = rng.choice(["Yes", "No"], n_rows, p=[0.60, 0.40])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n_rows,
        p=[0.35, 0.20, 0.25, 0.20],
    )

    base_charge = np.where(internet_service == "Fiber optic", 80, np.where(internet_service == "DSL", 55, 25))
    monthly_charges = np.round(base_charge + rng.normal(0, 10, n_rows), 2)
    monthly_charges = np.clip(monthly_charges, 18, 120)
    total_charges = np.round(monthly_charges * tenure + rng.normal(0, 100, n_rows), 2)
    total_charges = np.clip(total_charges, 0, None)

    risk = (
        0.20
        + 0.30 * (contract == "Month-to-month")
        + 0.18 * (internet_service == "Fiber optic")
        + 0.12 * (payment == "Electronic check")
        + 0.10 * (paperless == "Yes")
        + 0.08 * senior
        - 0.20 * (tenure > 24)
        - 0.18 * (contract == "Two year")
    )
    risk = np.clip(risk, 0.05, 0.90)
    churn = np.where(rng.random(n_rows) < risk, "Yes", "No")

    df = pd.DataFrame(
        {
            "gender": genders,
            "senior_citizen": senior,
            "partner": partner,
            "dependents": dependents,
            "tenure": tenure,
            "phone_service": phone_service,
            "internet_service": internet_service,
            "contract": contract,
            "paperless_billing": paperless,
            "payment_method": payment,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "churn": churn,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def evaluate_model(name: str, model, x_test, y_test) -> dict:
    y_pred = model.predict(x_test)
    return {
        "model": name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, pos_label="Yes"), 4),
        "recall": round(recall_score(y_test, y_pred, pos_label="Yes"), 4),
        "f1_score": round(f1_score(y_test, y_pred, pos_label="Yes"), 4),
    }


def main():
    if not DATA_PATH.exists():
        create_sample_dataset(DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    target = "churn"
    x = df.drop(columns=[target])
    y = df[target]

    categorical_features = [
        "gender",
        "partner",
        "dependents",
        "phone_service",
        "internet_service",
        "contract",
        "paperless_billing",
        "payment_method",
    ]
    numeric_features = ["senior_citizen", "tenure", "monthly_charges", "total_charges"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("numeric", StandardScaler(), numeric_features),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
    }

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    results = []
    trained_pipelines = {}

    for name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)
        trained_pipelines[name] = pipeline
        results.append(evaluate_model(name, pipeline, x_test, y_test))

    best = max(results, key=lambda item: item["f1_score"])
    best_model = trained_pipelines[best["model"]]

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    output = {
        "selected_model": best["model"],
        "all_results": results,
        "model_path": str(MODEL_PATH),
    }
    METRICS_PATH.write_text(json.dumps(output, indent=2))

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
