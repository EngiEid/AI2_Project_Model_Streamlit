"""Feature engineering copied from Final_Notebook_F1.ipynb (Cell 48)."""
import numpy as np
import pandas as pd

RAW_FEATURES = [
    "duration_sec",
    "click_per_min",
    "scroll_per_min",
    "social_media_ratio",
    "visual_entertainment_ratio",
    "communication_ratio",
    "gaming_ratio",
    "internet_ratio",
    "app_switches_session",
    "time_since_last_session_sec",
    "glances_since_last_session",
    "hour_of_day",
    "is_night",
    "weekday",
    "sessions_last_1h",
    "notif_posted",
    "app_opened_after_notif",
]

RATIOS = [
    "social_media_ratio",
    "visual_entertainment_ratio",
    "communication_ratio",
    "gaming_ratio",
    "internet_ratio",
]


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Convert the 17 raw session features into the exact 38 model features.

    `time_since_last_session_sec` may be NaN, as in the training notebook.
    All other raw features are expected to be present.
    """
    missing = [c for c in RAW_FEATURES if c not in data.columns]
    if missing:
        raise ValueError(f"Missing raw feature columns: {missing}")

    d = data[RAW_FEATURES].copy()
    f = d[RAW_FEATURES].copy()
    mins = d["duration_sec"] / 60

    f["ts_missing"] = d["time_since_last_session_sec"].isna().astype(int)

    # Log transforms
    f["log_duration"] = np.log1p(d["duration_sec"])
    f["log_time_since"] = np.log1p(d["time_since_last_session_sec"])
    f["log_notif"] = np.log1p(d["notif_posted"])
    f["log_glances"] = np.log1p(d["glances_since_last_session"])
    f["log_switches"] = np.log1p(d["app_switches_session"])

    # Rates and ratios
    f["switches_per_min"] = d["app_switches_session"] / mins
    f["notif_per_min"] = d["notif_posted"] / mins
    f["interaction_rate"] = d["click_per_min"] + d["scroll_per_min"]
    f["scroll_click_ratio"] = d["scroll_per_min"] / (d["click_per_min"] + 1)
    f["notif_open_rate"] = d["app_opened_after_notif"] / (d["notif_posted"] + 1)

    # App-category mix
    f["other_ratio"] = (1 - d[RATIOS].sum(axis=1)).clip(lower=0)
    f["dominant_ratio"] = d[RATIOS].max(axis=1)
    p = pd.concat([d[RATIOS], f["other_ratio"]], axis=1)
    p = p.div(p.sum(axis=1).replace(0, 1), axis=0)
    f["cat_entropy"] = -(p * np.log(p + 1e-12)).sum(axis=1)
    f["addictive_mix"] = (
        d["social_media_ratio"]
        + d["visual_entertainment_ratio"]
        + d["gaming_ratio"]
    )

    # Cyclical time
    f["hour_sin"] = np.sin(2 * np.pi * d["hour_of_day"] / 24)
    f["hour_cos"] = np.cos(2 * np.pi * d["hour_of_day"] / 24)
    f["wd_sin"] = np.sin(2 * np.pi * d["weekday"] / 7)
    f["wd_cos"] = np.cos(2 * np.pi * d["weekday"] / 7)

    # Interactions
    f["long_x_social"] = f["log_duration"] * d["social_media_ratio"]
    f["sw_x_dur"] = f["log_switches"] * f["log_duration"]

    return f
