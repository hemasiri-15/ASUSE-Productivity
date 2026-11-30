from pathlib import Path
import hashlib
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from sklearn.exceptions import InconsistentVersionWarning

router = APIRouter(
    prefix="/api/research-model",
    tags=["ASUSE Research Model"],
)

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "final_model.joblib"
CONFIG_PATH = ARTIFACT_DIR / "frozen_config.json"
RESULTS_PATH = ARTIFACT_DIR / "test_results.json"

EXPECTED_SHA256 = (
    "f2579a74e434126a0c63ebcb8aa4a784"
    "a3380687b120560e321b8fa15a9fd97b"
)

RESEARCH_MODEL = None
MODEL_ERROR = None
FEATURES = []
CATEGORICAL_FEATURES = []
NUMERIC_FEATURES = []
CATEGORY_OPTIONS = {}
CONFIG = {}
TEST_RESULTS = {}


def load_research_artifacts():
    global RESEARCH_MODEL, MODEL_ERROR
    global FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES
    global CATEGORY_OPTIONS, CONFIG, TEST_RESULTS

    try:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")

        digest = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
        if digest != EXPECTED_SHA256:
            raise ValueError(
                "Model SHA-256 does not match the verified research artifact."
            )

        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            model = joblib.load(MODEL_PATH)

        with CONFIG_PATH.open(encoding="utf-8") as f:
            config = json.load(f)

        with RESULTS_PATH.open(encoding="utf-8") as f:
            test_results = json.load(f)

        features = list(model.feature_names_in_)
        categorical = []
        numerical = []
        categories = {}

        preprocessor = model.named_steps["pre"]

        for name, transformer, columns in preprocessor.transformers_:
            columns = list(columns)

            if name == "cat":
                categorical.extend(columns)

                for column, values in zip(
                    columns, transformer.categories_
                ):
                    categories[column] = [
                        "" if pd.isna(value) else str(value)
                        for value in values
                    ]

            elif name == "num":
                numerical.extend(columns)

        if len(features) != 41:
            raise ValueError(
                f"Expected 41 model features, found {len(features)}."
            )

        if set(categorical + numerical) != set(features):
            raise ValueError(
                "Preprocessing features do not match the model feature schema."
            )

        RESEARCH_MODEL = model
        FEATURES = features
        CATEGORICAL_FEATURES = categorical
        NUMERIC_FEATURES = numerical
        CATEGORY_OPTIONS = categories
        CONFIG = config
        TEST_RESULTS = test_results
        MODEL_ERROR = None

    except Exception as exc:
        RESEARCH_MODEL = None
        MODEL_ERROR = f"{type(exc).__name__}: {exc}"


load_research_artifacts()


@router.get("/status")
def research_model_status():
    if RESEARCH_MODEL is None:
        return {
            "loaded": False,
            "error": MODEL_ERROR or "Model is unavailable.",
        }

    return {
        "loaded": True,
        "model_name": "ASUSE 2023–24 Final Research Model",
        "estimator": "HistGradientBoostingRegressor",
        "scikit_learn_version": "1.6.1",
        "model_sha256": EXPECTED_SHA256,
        "target": "asinh_gva_per_worker",
        "target_description": (
            "Inverse hyperbolic sine of monthly gross value added per worker."
        ),
        "prediction_scale": "asinh_gva_per_worker",
        "prediction_warning": (
            "Predictions are on the transformed asinh scale, not rupees. "
            "Do not interpret a simple inverse transformation as an "
            "unbiased raw-scale estimate."
        ),
        "features": FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categories": CATEGORY_OPTIONS,
        "parameters": CONFIG.get("params", {}),
        "test_metrics": TEST_RESULTS.get("metrics", {}),
        "bootstrap_intervals": TEST_RESULTS.get("intervals", {}),
        "test_observations": TEST_RESULTS.get("n_test"),
        "test_psus": TEST_RESULTS.get("n_test_psus"),
        "evaluation_note": (
            "These are recorded frozen test-set results. The dashboard "
            "does not rerun or modify the final test evaluation."
        ),
    }


@router.post("/predict")
def predict_with_research_model(payload: dict):
    if RESEARCH_MODEL is None:
        raise HTTPException(
            status_code=503,
            detail=MODEL_ERROR or "Research model is unavailable.",
        )

    row = {}

    for feature in FEATURES:
        value = payload.get(feature)

        if feature in CATEGORICAL_FEATURES:
            # Empty string is a valid training category for some fields.
            row[feature] = np.nan if value is None else str(value)

        else:
            if value is None or (
                isinstance(value, str) and not value.strip()
            ):
                row[feature] = np.nan
            else:
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    raise HTTPException(
                        status_code=422,
                        detail=f"{feature} must be a numeric value or blank.",
                    )

                if not np.isfinite(number):
                    raise HTTPException(
                        status_code=422,
                        detail=f"{feature} must be finite or blank.",
                    )

                row[feature] = number

    frame = pd.DataFrame([row], columns=FEATURES)

    try:
        prediction = float(RESEARCH_MODEL.predict(frame)[0])
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Research model prediction failed: {exc}",
        )

    return {
        "prediction": prediction,
        "target": "asinh_gva_per_worker",
        "prediction_scale": "asinh_gva_per_worker",
        "model_name": "ASUSE 2023–24 Final Research Model",
        "warning": (
            "Output is on the transformed asinh scale, not rupees."
        ),
    }
