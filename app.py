from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.features import RAW_FEATURES
from src.inference import load_bundle, predict_raw

MODEL_PATH = ROOT / "artifacts" / "final_model.joblib"

st.set_page_config(
    page_title="Rabbit Hole Detector",
    page_icon="🧭",
    layout="wide",
)

st.title("🧭 Rabbit Hole Session Detector")
st.write(
    "أدخل بيانات Session واحدة أو ارفع CSV يحتوي على عدة Sessions. "
    "التطبيق يستقبل الـ17 Feature الأصلية ويستخرج الـ21 Feature المشتقة تلقائيًا."
)

@st.cache_resource
def get_model(path_string: str, modified_time: float):
    # modified_time is part of the cache key, so replacing the model reloads it.
    return load_bundle(path_string)

try:
    if not MODEL_PATH.exists():
        st.error(
            "ملف الموديل غير موجود: `artifacts/final_model.joblib`. "
            "راجع README لمعرفة طريقة تصديره من الـNotebook."
        )
        st.stop()
    bundle = get_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
except Exception as exc:
    st.exception(exc)
    st.stop()

threshold = float(bundle["threshold"])
col1, col2, col3 = st.columns(3)
col1.metric("Decision threshold", f"{threshold:.3f}")
col2.metric("Raw input features", "17")
col3.metric("Model features after engineering", str(len(bundle["feature_names"])))

st.divider()
mode = st.radio("Prediction mode", ["Single session", "Batch CSV"], horizontal=True)

if mode == "Single session":
    st.subheader("Session features")
    st.caption("الوحدات: الوقت بالثواني، المعدلات لكل دقيقة، ونسب فئات التطبيقات من 0 إلى 1.")

    with st.form("single_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            duration_sec = st.number_input("duration_sec", min_value=0.001, value=300.0, step=10.0,
                                           help="Session duration in seconds; must be greater than zero.")
            click_per_min = st.number_input("click_per_min", min_value=0.0, value=2.0, step=0.1)
            scroll_per_min = st.number_input("scroll_per_min", min_value=0.0, value=3.0, step=0.1)
            app_switches_session = st.number_input("app_switches_session", min_value=0, value=5, step=1)
            notif_posted = st.number_input("notif_posted", min_value=0, value=2, step=1)
            app_opened_after_notif = st.number_input("app_opened_after_notif", min_value=0, value=1, step=1)
        with c2:
            social_media_ratio = st.number_input("social_media_ratio", min_value=0.0, max_value=1.0, value=0.20, step=0.01)
            visual_entertainment_ratio = st.number_input("visual_entertainment_ratio", min_value=0.0, max_value=1.0, value=0.10, step=0.01)
            communication_ratio = st.number_input("communication_ratio", min_value=0.0, max_value=1.0, value=0.10, step=0.01)
            gaming_ratio = st.number_input("gaming_ratio", min_value=0.0, max_value=1.0, value=0.05, step=0.01)
            internet_ratio = st.number_input("internet_ratio", min_value=0.0, max_value=1.0, value=0.10, step=0.01)
            glances_since_last_session = st.number_input("glances_since_last_session", min_value=0, value=3, step=1)
        with c3:
            time_missing = st.checkbox("Time since last session is unavailable", value=False)
            time_since_last_session_sec = st.number_input(
                "time_since_last_session_sec", min_value=0.0, value=600.0, step=30.0,
                disabled=time_missing,
                help="If unavailable, check the box. The notebook's missing-value handling will be preserved."
            )
            hour_of_day = st.number_input("hour_of_day (0–23)", min_value=0, max_value=23, value=14, step=1)
            is_night = st.selectbox("is_night", options=[0, 1], index=0, format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
            weekday = st.number_input("weekday (0–6)", min_value=0, max_value=6, value=2, step=1,
                                      help="Use the same weekday encoding used when preparing the training dataset.")
            sessions_last_1h = st.number_input("sessions_last_1h", min_value=0, value=1, step=1)

        submitted = st.form_submit_button("Predict session", type="primary", use_container_width=True)

    if submitted:
        raw_row = {
            "duration_sec": duration_sec,
            "click_per_min": click_per_min,
            "scroll_per_min": scroll_per_min,
            "social_media_ratio": social_media_ratio,
            "visual_entertainment_ratio": visual_entertainment_ratio,
            "communication_ratio": communication_ratio,
            "gaming_ratio": gaming_ratio,
            "internet_ratio": internet_ratio,
            "app_switches_session": app_switches_session,
            "time_since_last_session_sec": np.nan if time_missing else time_since_last_session_sec,
            "glances_since_last_session": glances_since_last_session,
            "hour_of_day": hour_of_day,
            "is_night": is_night,
            "weekday": weekday,
            "sessions_last_1h": sessions_last_1h,
            "notif_posted": notif_posted,
            "app_opened_after_notif": app_opened_after_notif,
        }
        raw_df = pd.DataFrame([raw_row], columns=RAW_FEATURES)
        try:
            result = predict_raw(bundle, raw_df).iloc[0]
            probability = float(result["rabbit_hole_probability"])
            st.divider()
            if int(result["prediction"]) == 1:
                st.error("Prediction: RABBIT HOLE")
            else:
                st.success("Prediction: NO RABBIT HOLE")
            st.metric("Calibrated Rabbit Hole probability", f"{probability:.1%}")
            st.progress(min(max(probability, 0.0), 1.0))
            st.caption(f"Decision rule: probability ≥ {threshold:.3f} → Rabbit Hole")
            with st.expander("View individual model probabilities"):
                st.dataframe(result[["LogReg_probability", "ExtraTrees_probability", "LightGBM_probability"]].to_frame("Probability"))
        except Exception as exc:
            st.exception(exc)

else:
    st.subheader("Upload sessions CSV")
    st.write("لازم يحتوي الملف على الأعمدة الـ17 التالية. ممكن يحتوي على أعمدة إضافية؛ التطبيق سيتجاهلها.")
    with st.expander("Required CSV columns"):
        st.code(",".join(RAW_FEATURES), language="text")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            missing = [c for c in RAW_FEATURES if c not in raw_df.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            elif (raw_df["duration_sec"].dropna() <= 0).any():
                st.error("All non-missing duration_sec values must be greater than zero.")
            else:
                st.write(f"Uploaded {len(raw_df):,} sessions.")
                if st.button("Run batch prediction", type="primary"):
                    result = predict_raw(bundle, raw_df)
                    output = pd.concat([raw_df.reset_index(drop=True), result.reset_index(drop=True)], axis=1)
                    st.success("Predictions completed.")
                    st.dataframe(output, use_container_width=True)
                    st.download_button(
                        "Download predictions CSV",
                        data=output.to_csv(index=False).encode("utf-8-sig"),
                        file_name="rabbit_hole_predictions.csv",
                        mime="text/csv",
                    )
        except Exception as exc:
            st.exception(exc)

st.divider()
st.caption(
    "Research/demo tool. Predictions depend on the training data and validation setup; "
    "they should not be treated as a clinical or diagnostic assessment."
)
