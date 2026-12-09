"""
Flask backend for the Material Science Property Prediction app.

Endpoints:
  GET  /            -> serve the frontend (index.html)
  GET  /health      -> check that the backend and trained model are ready
  GET  /api/schema  -> feature schema + real model metrics for the form
  POST /predict     -> validate JSON input and return predicted tensile strength

Run from the project root:
  python backend/app.py
"""

import json
import math
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent          # .../backend
PROJECT_DIR = BASE_DIR.parent                       # project root
FRONTEND_DIR = PROJECT_DIR / "frontend"
MODEL_PATH = BASE_DIR / "model.pkl"
MODEL_INFO_PATH = BASE_DIR / "model_info.json"

app = Flask(
    __name__,
    template_folder=str(FRONTEND_DIR),
    static_folder=str(FRONTEND_DIR),
    static_url_path="/static",
)
app.config["JSON_SORT_KEYS"] = False

# ---------------------------------------------------------------------------
# Load the trained pipeline and metadata once when the server starts.
# If a file is missing the app still starts, so /health can explain the problem.
# ---------------------------------------------------------------------------
pipeline = None
model_info = None
load_error = None

try:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run 'python train_model.py' first."
        )
    if not MODEL_INFO_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {MODEL_INFO_PATH}. "
            "Run 'python train_model.py' first."
        )
    pipeline = joblib.load(MODEL_PATH)
    model_info = json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))
except Exception as exc:  # keep the server alive and report a clear error
    load_error = str(exc)
    app.logger.warning("Model could not be loaded: %s", load_error)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_feature_schema() -> list:
    """Return the feature definitions saved by train_model.py."""
    return model_info["features"] if model_info else []


def validate_prediction_input(payload: dict) -> tuple:
    """Validate one prediction request.

    Returns (cleaned_input, errors). Input types are converted to the exact
    Python/NumPy types the pipeline expects, but values are never changed or
    guessed. Numeric ranges come from the real training CSV.
    """
    errors = []
    cleaned = {}

    if not isinstance(payload, dict):
        return {}, ["Request body must be a JSON object."]

    features = get_feature_schema()
    required_names = [feature["name"] for feature in features]
    provided_names = set(payload.keys())

    missing = [name for name in required_names if name not in payload]
    if missing:
        errors.append(f"Missing required feature(s): {', '.join(missing)}")

    unknown = sorted(provided_names - set(required_names))
    if unknown:
        errors.append(f"Unknown feature(s): {', '.join(unknown)}")

    for feature in features:
        name = feature["name"]
        if name not in payload:
            continue

        value = payload[name]

        if feature["type"] == "categorical":
            if not isinstance(value, str) or not value.strip():
                errors.append(f"'{name}' must be a non-empty text value.")
                continue
            # Match case-insensitively, then use the exact dataset category.
            allowed = feature["categories"]
            matched = next(
                (category for category in allowed if category.lower() == value.strip().lower()),
                None,
            )
            if matched is None:
                errors.append(
                    f"'{name}' must be one of: {', '.join(allowed)}."
                )
            else:
                cleaned[name] = matched
            continue

        # Numeric feature: reject booleans, non-numbers, NaN and infinity.
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            errors.append(f"'{name}' must be a number.")
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            errors.append(f"'{name}' must be a number.")
            continue

        if not math.isfinite(number):
            errors.append(f"'{name}' must be a finite number.")
            continue

        minimum = float(feature["min"])
        maximum = float(feature["max"])
        tolerance = 1e-9
        if number < minimum - tolerance or number > maximum + tolerance:
            errors.append(
                f"'{name}' must be between {minimum:g} and {maximum:g} "
                f"{feature['unit']}".rstrip()
                + " (range observed in the training dataset)."
            )
            continue

        if name == "layer_count":
            if not float(number).is_integer():
                errors.append("'layer_count' must be a whole number.")
                continue
            cleaned[name] = int(number)
        else:
            cleaned[name] = number

    return cleaned, errors


def model_is_ready() -> bool:
    return pipeline is not None and model_info is not None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    """Serve the single-page frontend."""
    return render_template("index.html")


@app.route("/favicon.ico")
def favicon():
    return ("", 204)


@app.route("/health", methods=["GET"])
def health():
    """Report whether the backend and the trained model are ready."""
    if not model_is_ready():
        return (
            jsonify(
                {
                    "status": "error",
                    "model_ready": False,
                    "error": load_error or "Model is not loaded.",
                    "how_to_fix": "Run 'python train_model.py' from the project root, "
                    "then restart the Flask server.",
                }
            ),
            503,
        )

    return jsonify(
        {
            "status": "ok",
            "model_ready": True,
            "selected_model": model_info["selected_model_label"],
            "target": model_info["target"]["label"],
            "unit": model_info["target"]["unit"],
            "dataset_rows": model_info["dataset"]["rows"],
        }
    )


@app.route("/api/schema", methods=["GET"])
def schema():
    """Return feature metadata and real evaluation metrics for the frontend."""
    if not model_is_ready():
        return (
            jsonify(
                {
                    "success": False,
                    "error": load_error or "Model metadata is not loaded.",
                    "how_to_fix": "Run 'python train_model.py' and restart the server.",
                }
            ),
            503,
        )
    return jsonify({"success": True, **model_info})


@app.route("/predict", methods=["POST"])
def predict():
    """Validate input and return a real prediction from the saved pipeline."""
    if not model_is_ready():
        return (
            jsonify(
                {
                    "success": False,
                    "error": "The prediction model is not loaded.",
                    "details": [load_error or "Unknown model loading error."],
                    "how_to_fix": "Run 'python train_model.py' and restart the server.",
                }
            ),
            503,
        )

    if not request.is_json:
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Request must use Content-Type: application/json.",
                }
            ),
            415,
        )

    payload = request.get_json(silent=True)
    if payload is None:
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Request body is empty or is not valid JSON.",
                }
            ),
            400,
        )

    cleaned, errors = validate_prediction_input(payload)
    if errors:
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Invalid input. Please correct the highlighted values.",
                    "details": errors,
                }
            ),
            400,
        )

    try:
        # Keep the feature order exactly as used during training.
        feature_names = [feature["name"] for feature in get_feature_schema()]
        input_frame = pd.DataFrame([cleaned], columns=feature_names)
        raw_prediction = pipeline.predict(input_frame)[0]
        prediction = float(raw_prediction)

        if not math.isfinite(prediction):
            raise ValueError("The model returned a non-finite value.")

        return jsonify(
            {
                "success": True,
                "prediction": {
                    "tensile_strength_mpa": round(prediction, 2),
                    "unit": "MPa",
                    "model": model_info["selected_model_label"],
                },
                "inputs": cleaned,
                "disclaimer": "Estimated from a synthetic dataset. Not a material "
                "certification or a substitute for laboratory testing.",
            }
        )
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return (
            jsonify(
                {
                    "success": False,
                    "error": "The model could not make a prediction.",
                    "details": [str(exc)],
                }
            ),
            500,
        )


# Return JSON (not HTML) for common API mistakes.
@app.errorhandler(404)
def not_found(error):
    if request.path.startswith(("/predict", "/health", "/api/")):
        return jsonify({"success": False, "error": "Endpoint not found."}), 404
    return error


@app.errorhandler(405)
def method_not_allowed(error):
    if request.path.startswith(("/predict", "/health", "/api/")):
        return (
            jsonify({"success": False, "error": "HTTP method not allowed for this endpoint."}),
            405,
        )
    return error


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting Material Science Property Prediction app on http://127.0.0.1:{port}")
    if not model_is_ready():
        print(f"WARNING: {load_error}")
    app.run(host="127.0.0.1", port=port, debug=False)
