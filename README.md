# نبض (Nabd) — Heart Disease Risk Assistant

A machine-learning web app that gives users a preliminary heart-disease risk estimate from basic health data. Built with **scikit-learn** and a **Flask** backend, with a fully Arabic (RTL) front end.

> ⚠️ **Disclaimer:** This is an educational graduation project, not a medical diagnostic tool. Predictions are informational only — always consult a cardiologist for real health concerns.

---

## Overview

The user fills in a short health form (age, blood pressure, cholesterol, ECG results, etc.). The trained model returns:

- A **risk probability** (0–100%)
- A **risk level** — `low` / `medium` / `high`

The model is trained on the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease).

## Features

- 🩺 Simple, guided health-data form generated dynamically from a JSON schema (no hardcoded HTML fields)
- 📊 Animated risk gauge with probability and risk-level badge
- 🇪🇬 Fully Arabic, right-to-left UI with friendly, plain-language field labels
- 🔒 Server-side input validation with clear Arabic error messages
- 🧠 Feature engineering (age bins, oldpeak severity level, resting-BP/cholesterol ratio) applied identically in training and inference via a shared scikit-learn `Pipeline` step — no train/serve skew

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, Flask |
| ML | scikit-learn, pandas, numpy, joblib |
| Frontend | HTML5, vanilla JavaScript, CSS |
| Data | UCI Heart Disease dataset (`heart.csv`) |

## Project Structure

```
HTI-Gr4/
├── heart.csv                       # Raw dataset
├── heart.ipynb                     # Exploratory data analysis / notebook
├── requirements.txt                # Python dependencies
├── model/
│   ├── train_model.py              # Full training pipeline
│   ├── feature_engineering.py      # Shared FeatureEngineer transformer
│   ├── feature_schema.json         # Form schema consumed by the frontend
│   ├── metrics.json                # Held-out test metrics + model comparison
│   ├── heart_best_model.joblib     # Trained pipeline (deployed model)
│   ├── logisticregression_model.pkl
│   └── smoke_test.py               # Sanity check for the saved pipeline
└── web/
    ├── app.py                      # Flask app (routes + inference)
    ├── templates/
    │   └── index.html
    └── static/
        ├── script.js
        └── style.css
```

## How the Model Was Trained

`model/train_model.py` follows a leakage-safe workflow:

1. **De-duplicate** the raw data — the raw CSV has 1025 rows but only **302 unique patients**; the rest are exact duplicates, which would otherwise leak into both train and test splits.
2. **Split once** into train/test (80/20, stratified) *before* any tuning.
3. **Feature engineering as a pipeline step** (`FeatureEngineer`) — age bins, an `oldpeak` severity bucket, and a resting-BP/cholesterol ratio — so training and the live web app can never drift apart.
4. **Tune with cross-validation** (`GridSearchCV`, 5-fold stratified, scored on ROC-AUC) on the training split only.
5. **Evaluate once** on the held-out test set for honest metrics.
6. **Refit on all data** with the winning hyperparameters and save the final deployable pipeline.

### Model Comparison (cross-validated ROC-AUC on train, then evaluated once on held-out test)

| Model | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** ✅ | 0.924 | 0.836 | 0.848 | 0.848 | 0.848 | 0.919 |
| Random Forest | 0.913 | 0.787 | 0.778 | 0.848 | 0.812 | 0.900 |
| Gradient Boosting | 0.900 | 0.770 | 0.771 | 0.818 | 0.794 | 0.869 |

**Selected model:** Logistic Regression (`C=0.1`, `solver=liblinear`) — best cross-validated ROC-AUC and simplest, most interpretable model.

- Dataset: 302 unique patients (241 train / 61 test)
- Confusion matrix (test set): `[[23, 5], [5, 28]]`

## Input Features

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | Male / Female |
| `cp` | Chest pain type |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl |
| `restecg` | Resting ECG results |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of the peak exercise ST segment |
| `ca` | Number of major vessels colored by fluoroscopy |
| `thal` | Thalassemia test result |

Field labels, valid ranges, and dropdown options are all defined in [`model/feature_schema.json`](model/feature_schema.json) and rendered dynamically by the frontend.

## Getting Started

### Prerequisites

- Python 3.12+

### Installation

```bash
git clone <repo-url>
cd HTI-Gr4
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### Run the web app

```bash
cd web
python app.py
```

This starts the Flask server on `http://127.0.0.1:5000` and opens it automatically in your browser.

### Retrain the model (optional)

```bash
cd model
python train_model.py
```

> **Note:** `train_model.py` expects the dataset at `../data/heart.csv` relative to the `model/` folder. The included `heart.csv` currently sits one level up at the project root — either move/copy it into a `data/` folder, or update `DATA_PATH` in `train_model.py` to point to it, before retraining.

This regenerates `heart_best_model.joblib`, `metrics.json`, and `feature_schema.json`.

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the web app |
| `GET` | `/api/schema` | Returns the form schema (fields, labels, options) |
| `POST` | `/api/predict` | Accepts a JSON payload of all 13 features, returns `{prediction, probability, risk_level}` |

**Example request:**

```json
POST /api/predict
{
  "age": 54, "sex": 1, "cp": 0, "trestbps": 130, "chol": 246,
  "fbs": 0, "restecg": 1, "thalach": 150, "exang": 0,
  "oldpeak": 1.0, "slope": 2, "ca": 0, "thal": 2
}
```

**Example response:**

```json
{
  "prediction": 0,
  "probability": 0.21,
  "risk_level": "low"
}
```

## License & Attribution

Built as a graduation project at the **Higher Technological Institute (HTI), Tenth of Ramadan City** — Group 4. Dataset courtesy of the UCI Machine Learning Repository.
