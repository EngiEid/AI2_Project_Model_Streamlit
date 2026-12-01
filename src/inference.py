"""Load and run the saved Rabbit Hole blend from the training notebook."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from .features import add_features, RAW_FEATURES

MODEL_NAMES = ["LogReg", "ExtraTrees", "LightGBM"]


def logit(probabilities):
    probabilities = np.clip(np.asarray(probabilities), 1e-4, 1 - 1e-4)
    return np.log(probabilities / (1 - probabilities)).reshape(-1, 1)


def load_bundle(model_path):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Run the final export cell in the notebook "
            "and place final_model.joblib inside the artifacts/ folder."
        )
    bundle = joblib.load(model_path)
    required = {"pipes", "platt", "threshold", "feature_names"}
    missing = required.difference(bundle)
    if missing:
        raise ValueError(f"The saved model bundle is missing keys: {sorted(missing)}")
    for name in MODEL_NAMES:
        if name not in bundle["pipes"] or name not in bundle["platt"]:
            raise ValueError(f"The model bundle does not contain {name} in pipes and platt.")
    return bundle


def predict_raw(bundle, raw_data: pd.DataFrame) -> pd.DataFrame:
    """Predict from a DataFrame containing only the 17 original features."""
    missing = [c for c in RAW_FEATURES if c not in raw_data.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")

    raw_data = raw_data[RAW_FEATURES].copy()
    for column in RAW_FEATURES:
        raw_data[column] = pd.to_numeric(raw_data[column], errors="coerce")

    # Reject malformed values before feature engineering (NaN is allowed only
    # for time_since_last_session_sec, which the notebook explicitly handles).
    allowed_missing = {"time_since_last_session_sec"}
    for column in RAW_FEATURES:
        if column not in allowed_missing and raw_data[column].isna().any():
            raise ValueError(f"Column '{column}' contains missing or non-numeric values.")

    if (raw_data["duration_sec"] <= 0).any():
        raise ValueError("duration_sec must be greater than zero for every session.")

    nonnegative_columns = [
        "click_per_min", "scroll_per_min", "app_switches_session",
        "glances_since_last_session", "sessions_last_1h", "notif_posted",
        "app_opened_after_notif", "time_since_last_session_sec",
    ]
    for column in nonnegative_columns:
        if (raw_data[column].dropna() < 0).any():
            raise ValueError(f"Column '{column}' cannot contain negative values.")

    for column in ["social_media_ratio", "visual_entertainment_ratio",
                   "communication_ratio", "gaming_ratio", "internet_ratio"]:
        if not raw_data[column].between(0, 1).all():
            raise ValueError(f"Column '{column}' must be between 0 and 1.")

    if not raw_data["hour_of_day"].between(0, 23).all():
        raise ValueError("hour_of_day must be between 0 and 23.")
    if not raw_data["weekday"].between(0, 6).all():
        raise ValueError("weekday must be between 0 and 6.")
    if not raw_data["is_night"].isin([0, 1]).all():
        raise ValueError("is_night must be 0 or 1.")

    engineered = add_features(raw_data)

    # Enforce the exact feature order saved from X_tr in the notebook.
    expected = list(bundle["feature_names"])
    missing_engineered = [c for c in expected if c not in engineered.columns]
    extra_engineered = [c for c in engineered.columns if c not in expected]
    if missing_engineered or extra_engineered:
        raise ValueError(
            "Feature schema mismatch. "
            f"Missing: {missing_engineered}; unexpected: {extra_engineered}"
        )
    engineered = engineered[expected]

    calibrated = []
    per_model = {}
    for name in MODEL_NAMES:
        raw_probability = bundle["pipes"][name].predict_proba(engineered)[:, 1]
        calibrated_probability = bundle["platt"][name].predict_proba(
            logit(raw_probability)
        )[:, 1]
        per_model[f"{name}_probability"] = calibrated_probability
        calibrated.append(calibrated_probability)

    blend_probability = np.mean(calibrated, axis=0)
    threshold = float(bundle["threshold"])
    prediction = (blend_probability >= threshold).astype(int)

    result = pd.DataFrame(per_model, index=raw_data.index)
    result["rabbit_hole_probability"] = blend_probability
    result["decision_threshold"] = threshold
    result["prediction"] = prediction
    result["prediction_label"] = np.where(
        prediction == 1, "Rabbit Hole", "No Rabbit Hole"
    )
    return result
