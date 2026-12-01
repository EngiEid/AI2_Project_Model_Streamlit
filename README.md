# Rabbit Hole Detector — Local Streamlit Deployment

A local Streamlit interface for the trained Rabbit Hole / No Rabbit Hole ensemble in `Final_Notebook_F1.ipynb`.

## What the app expects

The app accepts only the 17 original session-level inputs. It then recreates the notebook's 21 engineered features (38 total model features) in `src/features.py` before inference.

| # | Raw feature | Meaning / expected unit |
|---:|---|---|
| 1 | `duration_sec` | Session duration, seconds; must be > 0 |
| 2 | `click_per_min` | Clicks per minute |
| 3 | `scroll_per_min` | Scrolls per minute |
| 4 | `social_media_ratio` | Social media time / session duration, 0–1 |
| 5 | `visual_entertainment_ratio` | Visual entertainment ratio, 0–1 |
| 6 | `communication_ratio` | Communication ratio, 0–1 |
| 7 | `gaming_ratio` | Gaming ratio, 0–1 |
| 8 | `internet_ratio` | Internet ratio, 0–1 |
| 9 | `app_switches_session` | APP events counted in the session |
| 10 | `time_since_last_session_sec` | Seconds since previous session; may be missing/NaN |
| 11 | `glances_since_last_session` | Glances since previous session |
| 12 | `hour_of_day` | Hour encoded 0–23 |
| 13 | `is_night` | Night flag, 0 or 1 |
| 14 | `weekday` | Weekday encoded exactly as in the training data (normally 0–6) |
| 15 | `sessions_last_1h` | Number of sessions in the previous hour |
| 16 | `notif_posted` | Notifications posted during the session |
| 17 | `app_opened_after_notif` | Apps opened after a notification, as defined in the notebook |

The five category ratios must be calculated from the same source columns and with the same units as the notebook: category duration in seconds divided by session duration in seconds, clipped to [0, 1]. Do not pass raw milliseconds or percentages from 0 to 100.

## 1. Export the trained model

1. Open `Final_Notebook.ipynb` and run it through the final model-training/export section.
2. The notebook's Cell 66 already runs:

   ```python
   joblib.dump(
       {
           "pipes": pipes,
           "platt": platt,
           "threshold": threshold,
           "min_accuracy": MIN_ACCURACY,
           "objective": "positive-class F1",
           "params": best_params,
           "feature_names": list(X_tr.columns),
       },
       "final_model.joblib",
   )
   ```

3. Copy the generated `final_model.joblib` into this project's `artifacts/` folder:

   `rabbit_hole_streamlit/artifacts/final_model.joblib`

The saved object must come from the final `final = build_blend(...)` step (train + validation), not from the earlier validation-only `tv` bundle. Do not retrain or refit the calibrators in Streamlit.

## 2. Install and run locally

### Windows

Double-click `run_windows.bat`, or run these commands in PowerShell from this folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux

```bash
chmod +x run_linux_mac.sh
./run_linux_mac.sh
```

Streamlit will print a local URL, usually `http://localhost:8501`. Open it in your browser. This runs on your machine; it is not a public cloud deployment.

## 3. Using the app

- **Single session:** enter the 17 raw inputs. If `time_since_last_session_sec` is unavailable, check its missing-value box. The app shows the calibrated blend probability, saved decision threshold, and predicted class.
- **Batch CSV:** upload a CSV containing the 17 column names above. Extra columns are ignored. The app returns predictions and allows downloading a results CSV.

## Important implementation details

- Feature engineering is copied from Cell 48 of the notebook, including its formulas.
- The three base pipelines are `LogReg`, `ExtraTrees`, and `LightGBM`.
- Each model's raw positive-class probability is transformed with the same clipped logit and its corresponding saved Platt calibrator.
- The three calibrated probabilities are averaged, then compared with the threshold saved in the final bundle.
- The fitted pipelines already contain imputation and quantile transformation. Do not separately scale or impute inputs in the Streamlit app.
- `time_since_last_session_sec` can be NaN; the notebook's `ts_missing` feature and fitted imputer handle it.
- The saved model uses scikit-learn serialization. Ideally install compatible versions of scikit-learn, LightGBM, NumPy and joblib to those used when the model was trained. If loading raises a version warning/error, recreate the environment with the notebook's package versions rather than retraining only part of the pipeline.

## Project structure

```text
rabbit_hole_streamlit/
├── app.py
├── requirements.txt
├── README.md
├── run_windows.bat
├── run_linux_mac.sh
├── src/
│   ├── __init__.py
│   ├── features.py
│   └── inference.py
└── artifacts/
    └── final_model.joblib   # copy this from the notebook export
```
