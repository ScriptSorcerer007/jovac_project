"""
Train a tensile-strength prediction model for composite materials.

Dataset : Composite Material Tensile Strength Dataset (Kaggle)
Source  : https://www.kaggle.com/datasets/meruvakodandasuraj/composite-material-tensile-strength-dataset
Target  : tensile_strength_mpa

This script:
  1. Loads the real CSV from dataset/composite_materials.csv
  2. Prints a small EDA report (shape, dtypes, missing values, duplicates, stats)
  3. Builds preprocessing + regression pipelines
  4. Trains Linear Regression (baseline) and Random Forest (main model)
  5. Compares MAE, MSE, RMSE and R-squared on the test set
  6. Selects the better test model and saves the complete pipeline with Joblib
  7. Saves model_info.json so the frontend form is built from the real schema
"""

from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Paths and dataset constants (these match the actual Kaggle CSV schema)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "composite_materials.csv"
MODEL_PATH = BASE_DIR / "backend" / "model.pkl"
MODEL_INFO_PATH = BASE_DIR / "backend" / "model_info.json"

TARGET_COLUMN = "tensile_strength_mpa"
CATEGORICAL_FEATURES = ["fiber_type", "resin_type"]
NUMERICAL_FEATURES = [
    "density_g_cm3",
    "layer_count",
    "curing_temperature_c",
    "fiber_volume_fraction",
    "void_content_pct",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

# Human-friendly labels, units and short explanations used by the web form.
# These describe the real columns; no values or ranges are invented here.
FEATURE_DISPLAY = {
    "fiber_type": {
        "label": "Fiber Type",
        "unit": "",
        "description": "Reinforcing fibre family used in the composite.",
    },
    "resin_type": {
        "label": "Resin Type",
        "unit": "",
        "description": "Polymer matrix (resin system) of the composite.",
    },
    "density_g_cm3": {
        "label": "Composite Density",
        "unit": "g/cm³",
        "description": "Density of the composite material.",
    },
    "layer_count": {
        "label": "Number of Layers",
        "unit": "layers",
        "description": "Number of stacked layers in the laminate.",
    },
    "curing_temperature_c": {
        "label": "Curing Temperature",
        "unit": "°C",
        "description": "Temperature used during the curing process.",
    },
    "fiber_volume_fraction": {
        "label": "Fiber Volume Fraction",
        "unit": "fraction (0–1)",
        "description": "Share of the composite volume occupied by fibres.",
    },
    "void_content_pct": {
        "label": "Void Content",
        "unit": "%",
        "description": "Percentage of voids (manufacturing defects).",
    },
}

# Input step sizes for the number fields on the website.
NUMERIC_STEPS = {
    "density_g_cm3": 0.01,
    "layer_count": 1,
    "curing_temperature_c": 0.1,
    "fiber_volume_fraction": 0.01,
    "void_content_pct": 0.01,
}


def load_dataset() -> pd.DataFrame:
    """Load the real CSV and verify that the expected schema is present."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATASET_PATH}\n"
            "Download 'composite_material_strength.csv' from Kaggle and save it as "
            "dataset/composite_materials.csv, then run this script again."
        )

    df = pd.read_csv(DATASET_PATH)

    expected = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    actual = set(df.columns)
    if expected != actual:
        raise ValueError(
            "The CSV schema does not match the expected schema.\n"
            f"Expected columns: {sorted(expected)}\n"
            f"Actual columns:   {sorted(actual)}\n"
            "Please check the dataset file before training."
        )
    return df


def print_eda_report(df: pd.DataFrame) -> None:
    """Print a simple, readable exploratory data analysis report."""
    print("\n" + "=" * 78)
    print("EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 78)
    print(f"Dataset file : {DATASET_PATH}")
    print(f"Shape        : {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nColumn names and data types:")
    for column in df.columns:
        print(f"  - {column:<24} {df[column].dtype}")

    print("\nMissing values per column:")
    print(df.isna().sum().to_string())

    duplicates = int(df.duplicated().sum())
    print(f"\nDuplicate records: {duplicates}")

    print("\nDescriptive statistics:")
    print(df.describe(include="all").transpose().to_string())

    target = df[TARGET_COLUMN]
    print("\nTarget distribution (tensile_strength_mpa):")
    print(f"  mean   : {target.mean():.2f} MPa")
    print(f"  std    : {target.std():.2f} MPa")
    print(f"  min    : {target.min():.2f} MPa")
    print(f"  median : {target.median():.2f} MPa")
    print(f"  max    : {target.max():.2f} MPa")
    print(f"  skew   : {target.skew():.2f}")

    # A small text histogram makes the target distribution visible in a terminal.
    counts, edges = np.histogram(target, bins=10)
    print("\nTarget histogram:")
    for i, count in enumerate(counts):
        bar = "#" * max(1, int(count / max(counts) * 40)) if count else ""
        print(f"  {edges[i]:7.1f} - {edges[i + 1]:7.1f} MPa | {bar} {count}")

    if df.isna().sum().sum() > 0:
        print("\nMissing values found: the training pipelines fill numeric gaps with "
              "the median and categorical gaps with the most frequent value.")
    else:
        print("\nNo missing values found. Imputers are still included in the pipeline "
              "so the app stays safe if a value is missing at prediction time.")


def build_one_hot_encoder() -> OneHotEncoder:
    """Return a OneHotEncoder that produces dense output for both models."""
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Build preprocessing shared by training and prediction.

    - Missing numbers are filled with the column median.
    - Missing categories are filled with the most frequent category.
    - Categories are one-hot encoded.
    - Numeric values are optionally standardised (useful for Linear Regression).
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", build_one_hot_encoder()),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
            (
                "numerical",
                Pipeline(steps=numeric_steps),
                NUMERICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def evaluate_model(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    """Calculate MAE, MSE, RMSE and R-squared for a fitted model."""
    predictions = model.predict(X)
    mse = mean_squared_error(y, predictions)
    return {
        "mae": round(float(mean_absolute_error(y, predictions)), 4),
        "mse": round(float(mse), 4),
        "rmse": round(float(np.sqrt(mse)), 4),
        "r2": round(float(r2_score(y, predictions)), 4),
    }


def print_metrics(name: str, split: str, metrics: dict) -> None:
    print(
        f"  {name:<18} {split:<5} | "
        f"MAE {metrics['mae']:>9.2f} | "
        f"MSE {metrics['mse']:>12.2f} | "
        f"RMSE {metrics['rmse']:>9.2f} | "
        f"R2 {metrics['r2']:.4f}"
    )


def build_model_info(df: pd.DataFrame, results: dict, selected_name: str,
                     train_gap: float) -> dict:
    """Create metadata used by the Flask API and the dynamic frontend form."""
    features = []
    for column in FEATURE_COLUMNS:
        display = FEATURE_DISPLAY[column]
        if column in CATEGORICAL_FEATURES:
            categories = sorted(df[column].dropna().unique().tolist())
            features.append(
                {
                    "name": column,
                    "label": display["label"],
                    "type": "categorical",
                    "unit": display["unit"],
                    "description": display["description"],
                    "categories": categories,
                    "default": df[column].value_counts().idxmax(),
                }
            )
        else:
            series = df[column].dropna()
            default = series.median()
            # layer_count represents a count, so offer a whole-number default.
            if column == "layer_count":
                default = int(round(default))
            features.append(
                {
                    "name": column,
                    "label": display["label"],
                    "type": "numeric",
                    "unit": display["unit"],
                    "description": display["description"],
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "step": NUMERIC_STEPS[column],
                    "default": float(default),
                }
            )

    return {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "name": "Composite Material Tensile Strength Dataset",
            "source_url": "https://www.kaggle.com/datasets/meruvakodandasuraj/composite-material-tensile-strength-dataset",
            "file": "dataset/composite_materials.csv",
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "synthetic": True,
            "license": "CC0: Public Domain",
        },
        "target": {
            "name": TARGET_COLUMN,
            "label": "Tensile Strength",
            "unit": "MPa",
        },
        "features": features,
        "selected_model": selected_name,
        "selected_model_label": {
            "linear_regression": "Linear Regression",
            "random_forest": "Random Forest Regressor",
        }[selected_name],
        "metrics": {
            "selection_metric": "test R² (higher is better)",
            "models": results,
        },
        "train_test_split": {"test_size": 0.2, "random_state": 42},
        "overfitting_gap_r2": round(float(train_gap), 4),
        "notes": [
            "The dataset is synthetically generated (confirmed by the Kaggle source).",
            "Predictions are estimates for learning and research, not experimental "
            "material certifications.",
            "Input ranges shown in the web form come from the training CSV.",
        ],
    }


def main() -> None:
    print("Loading dataset...")
    df = load_dataset()
    print_eda_report(df)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # 80:20 train-test split with the required random state.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print("\nTrain/test split:")
    print(f"  Training rows: {len(X_train)}")
    print(f"  Testing rows : {len(X_test)}")

    # Linear Regression baseline: scaled numeric features + one-hot categories.
    linear_model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", LinearRegression()),
        ]
    )

    # Main model: Random Forest does not need feature scaling.
    random_forest_model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=100,
                    min_samples_leaf=2,  # smooths predictions and keeps the model compact
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    models = {
        "linear_regression": linear_model,
        "random_forest": random_forest_model,
    }

    print("\nTraining models...")
    results = {}
    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(X_train, y_train)
        results[name] = {
            "train": evaluate_model(model, X_train, y_train),
            "test": evaluate_model(model, X_test, y_test),
        }

    print("\n" + "=" * 78)
    print("MODEL EVALUATION (target: tensile_strength_mpa, unit: MPa)")
    print("=" * 78)
    for name, scores in results.items():
        print_metrics(name, "train", scores["train"])
        print_metrics(name, "test", scores["test"])
        gap = scores["train"]["r2"] - scores["test"]["r2"]
        print(f"  {'':<18} {'gap':<5} | train R2 - test R2 = {gap:.4f}")
        print("-" * 78)

    # Select the model with the best test R-squared (actual measured performance).
    selected_name = max(results, key=lambda name: results[name]["test"]["r2"])
    selected_model = models[selected_name]
    selected_test = results[selected_name]["test"]
    selected_gap = results[selected_name]["train"]["r2"] - selected_test["r2"]

    print(f"\nSelected model: {selected_name}")
    print(
        f"Reason: highest test R2 ({selected_test['r2']:.4f}) with "
        f"test RMSE {selected_test['rmse']:.2f} MPa."
    )
    if selected_gap > 0.15:
        print(
            f"Overfitting warning: train R2 is {selected_gap:.4f} higher than test R2. "
            "The model fits training data noticeably better than unseen data."
        )
    elif selected_gap > 0.08:
        print(
            f"Overfitting check: a mild train-test R2 gap of {selected_gap:.4f} was "
            "observed, which is common for tree ensembles."
        )
    else:
        print(
            f"Overfitting check: train-test R2 gap is {selected_gap:.4f}, "
            "which does not indicate serious overfitting."
        )

    # The complete preprocessing + model pipeline is saved as one object, so the
    # Flask API applies exactly the same transformations used during training.
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, MODEL_PATH)

    model_info = build_model_info(df, results, selected_name, selected_gap)
    MODEL_INFO_PATH.write_text(json.dumps(model_info, indent=2), encoding="utf-8")

    print(f"\nSaved complete pipeline to: {MODEL_PATH}")
    print(f"Saved model metadata to     : {MODEL_INFO_PATH}")
    print("\nTraining complete. Start the app with: python backend/app.py")
    print("Then open http://127.0.0.1:5000 in your browser.")
    print("\nNote: this Kaggle dataset is synthetic. Predictions are estimates, not "
          "experimental material certifications.")


if __name__ == "__main__":
    main()
