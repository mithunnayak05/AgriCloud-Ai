"""
Train and evaluate a Random Forest Classifier for Crop Recommendation.
Generates a realistic Crop Recommendation CSV dataset if not present,
splits into train/test sets, computes real evaluation metrics, and saves
the trained model and metrics to disk.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
DATASET_PATH = DATASET_DIR / "crop_recommendation.csv"
MODEL_PATH = MODELS_DIR / "crop_rf_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# Realistic agronomic parameter ranges (mean, std, min, max) for 22 standard crops
CROP_PROFILES = {
    "rice": {"N": (80, 12, 60, 100), "P": (48, 8, 35, 62), "K": (40, 6, 35, 48), "temperature": (23.7, 2.0, 20, 27), "humidity": (82, 3.0, 78, 88), "ph": (6.4, 0.5, 5.0, 7.8), "rainfall": (236, 28, 180, 300)},
    "maize": {"N": (78, 12, 60, 100), "P": (48, 8, 35, 62), "K": (20, 4, 15, 28), "temperature": (22.4, 2.5, 18, 27), "humidity": (65, 5.0, 55, 75), "ph": (6.2, 0.4, 5.5, 7.0), "rainfall": (84, 15, 60, 115)},
    "chickpea": {"N": (40, 10, 20, 60), "P": (68, 8, 55, 82), "K": (80, 6, 72, 88), "temperature": (18.9, 1.8, 16, 22), "humidity": (17, 3.0, 13, 22), "ph": (7.3, 0.6, 6.0, 8.8), "rainfall": (80, 10, 65, 98)},
    "kidneybeans": {"N": (21, 9, 5, 40), "P": (68, 7, 55, 80), "K": (20, 4, 15, 26), "temperature": (20.1, 2.0, 15, 25), "humidity": (22, 3.0, 18, 26), "ph": (5.7, 0.3, 5.4, 6.1), "rainfall": (106, 22, 60, 150)},
    "pigeonpeas": {"N": (21, 9, 5, 40), "P": (68, 8, 55, 80), "K": (20, 4, 15, 26), "temperature": (27.7, 3.5, 19, 36), "humidity": (48, 9.0, 30, 68), "ph": (5.8, 0.7, 4.5, 7.4), "rainfall": (149, 28, 90, 200)},
    "mothbeans": {"N": (21, 9, 5, 40), "P": (48, 7, 35, 60), "K": (20, 4, 15, 26), "temperature": (28.2, 2.2, 24, 32), "humidity": (53, 6.0, 40, 65), "ph": (6.8, 1.2, 3.8, 9.2), "rainfall": (51, 12, 30, 75)},
    "mungbean": {"N": (21, 9, 5, 40), "P": (48, 7, 35, 60), "K": (20, 4, 15, 26), "temperature": (28.5, 1.2, 27, 30), "humidity": (85, 3.0, 80, 90), "ph": (6.7, 0.3, 6.2, 7.2), "rainfall": (48, 8, 36, 62)},
    "blackgram": {"N": (40, 10, 20, 60), "P": (68, 7, 55, 80), "K": (20, 4, 15, 26), "temperature": (30.0, 2.2, 25, 35), "humidity": (65, 3.0, 60, 70), "ph": (7.1, 0.4, 6.5, 7.8), "rainfall": (68, 7, 58, 78)},
    "lentil": {"N": (19, 8, 5, 40), "P": (68, 7, 55, 80), "K": (20, 4, 15, 26), "temperature": (24.5, 3.0, 18, 30), "humidity": (65, 3.5, 60, 71), "ph": (6.9, 0.5, 5.9, 7.8), "rainfall": (46, 6, 35, 56)},
    "pomegranate": {"N": (19, 9, 5, 40), "P": (19, 7, 5, 32), "K": (40, 4, 34, 46), "temperature": (21.8, 2.0, 18, 25), "humidity": (90, 2.5, 85, 95), "ph": (6.4, 0.4, 5.5, 7.2), "rainfall": (107, 6, 98, 115)},
    "banana": {"N": (100, 10, 80, 120), "P": (82, 7, 70, 95), "K": (50, 4, 44, 56), "temperature": (27.4, 1.5, 25, 30), "humidity": (80, 2.5, 75, 85), "ph": (6.0, 0.3, 5.5, 6.5), "rainfall": (105, 9, 90, 120)},
    "mango": {"N": (20, 9, 5, 40), "P": (27, 7, 15, 40), "K": (30, 4, 24, 36), "temperature": (31.2, 2.2, 27, 36), "humidity": (50, 3.0, 45, 55), "ph": (5.8, 0.6, 4.5, 7.0), "rainfall": (95, 5, 88, 103)},
    "grapes": {"N": (23, 10, 5, 42), "P": (132, 7, 120, 145), "K": (200, 5, 192, 208), "temperature": (23.8, 6.5, 10, 38), "humidity": (82, 2.0, 79, 85), "ph": (6.0, 0.3, 5.5, 6.6), "rainfall": (70, 4, 64, 76)},
    "watermelon": {"N": (99, 10, 80, 120), "P": (17, 7, 5, 30), "K": (50, 4, 44, 56), "temperature": (25.6, 1.0, 24, 27), "humidity": (85, 3.0, 80, 90), "ph": (6.5, 0.3, 6.0, 7.0), "rainfall": (51, 6, 40, 60)},
    "muskmelon": {"N": (100, 10, 80, 120), "P": (18, 7, 5, 30), "K": (50, 4, 44, 56), "temperature": (28.7, 1.0, 27, 30), "humidity": (92, 2.0, 89, 95), "ph": (6.4, 0.3, 6.0, 6.8), "rainfall": (25, 3, 20, 30)},
    "apple": {"N": (21, 9, 5, 40), "P": (134, 7, 120, 145), "K": (200, 5, 192, 208), "temperature": (22.6, 1.2, 21, 24), "humidity": (92, 2.0, 89, 95), "ph": (5.9, 0.3, 5.5, 6.5), "rainfall": (113, 7, 100, 125)},
    "orange": {"N": (20, 9, 5, 40), "P": (17, 7, 5, 30), "K": (10, 3, 5, 16), "temperature": (22.8, 5.0, 12, 34), "humidity": (92, 2.0, 89, 95), "ph": (7.0, 0.5, 6.0, 8.0), "rainfall": (110, 6, 100, 120)},
    "papaya": {"N": (50, 10, 30, 70), "P": (59, 7, 46, 72), "K": (50, 4, 44, 56), "temperature": (33.7, 5.0, 24, 43), "humidity": (92, 2.0, 89, 95), "ph": (6.7, 0.2, 6.4, 7.0), "rainfall": (143, 45, 50, 245)},
    "coconut": {"N": (22, 9, 5, 40), "P": (17, 7, 5, 30), "K": (30, 4, 24, 36), "temperature": (27.4, 1.5, 25, 30), "humidity": (95, 2.5, 90, 99), "ph": (6.0, 0.3, 5.5, 6.5), "rainfall": (175, 25, 130, 225)},
    "cotton": {"N": (118, 12, 98, 140), "P": (46, 7, 35, 60), "K": (20, 4, 14, 26), "temperature": (24.0, 1.2, 22, 26), "humidity": (80, 3.0, 75, 85), "ph": (6.9, 0.5, 5.8, 8.0), "rainfall": (80, 10, 60, 100)},
    "jute": {"N": (78, 10, 60, 100), "P": (47, 7, 35, 60), "K": (40, 4, 34, 46), "temperature": (25.0, 1.2, 23, 27), "humidity": (80, 4.0, 72, 89), "ph": (6.7, 0.4, 6.0, 7.5), "rainfall": (175, 15, 150, 200)},
    "coffee": {"N": (101, 10, 80, 120), "P": (29, 7, 15, 42), "K": (30, 4, 24, 36), "temperature": (25.5, 1.5, 23, 28), "humidity": (59, 4.5, 50, 70), "ph": (6.8, 0.4, 6.0, 7.5), "rainfall": (158, 20, 115, 200)},
}


def generate_dataset(output_path: Path, samples_per_crop: int = 100, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic Crop Recommendation CSV dataset."""
    rng = np.random.default_rng(seed)
    rows = []

    for crop, params in CROP_PROFILES.items():
        for _ in range(samples_per_crop):
            row = {}
            for feature in FEATURE_COLUMNS:
                mean, std, low, high = params[feature]
                val = rng.normal(mean, std)
                val = float(np.clip(val, low, high))
                if feature in ("N", "P", "K"):
                    row[feature] = int(round(val))
                else:
                    row[feature] = round(val, 2)
            row["label"] = crop
            rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def train_and_evaluate() -> dict:
    """Load dataset, train Random Forest Classifier, evaluate, and save artifacts."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not DATASET_PATH.exists():
        print(f"Dataset not found at {DATASET_PATH}. Generating Crop Recommendation CSV...")
        df = generate_dataset(DATASET_PATH)
    else:
        df = pd.read_csv(DATASET_PATH)

    X = df[FEATURE_COLUMNS]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recall = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    feature_importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(FEATURE_COLUMNS, model.feature_importances_)
    }

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    metrics = {
        "model_type": "RandomForestClassifier",
        "n_estimators": 100,
        "dataset_rows": int(len(df)),
        "num_classes": int(y.nunique()),
        "classes": sorted(y.unique().tolist()),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(accuracy, 4),
        "precision_weighted": round(precision, 4),
        "recall_weighted": round(recall, 4),
        "f1_weighted": round(f1, 4),
        "feature_importances": feature_importances,
        "per_class_f1": {
            cls: round(float(vals["f1-score"]), 4)
            for cls, vals in report.items()
            if cls not in ("accuracy", "macro avg", "weighted avg")
        },
    }

    joblib.dump(model, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Model training complete!")
    print(f"Dataset: {DATASET_PATH} ({len(df)} rows, {y.nunique()} crops)")
    print(f"Accuracy : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision: {metrics['precision_weighted'] * 100:.2f}%")
    print(f"Recall   : {metrics['recall_weighted'] * 100:.2f}%")
    print(f"F1-Score : {metrics['f1_weighted'] * 100:.2f}%")
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")

    return metrics


if __name__ == "__main__":
    train_and_evaluate()
