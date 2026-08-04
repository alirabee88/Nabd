import sys
from pathlib import Path

import joblib
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR))
from feature_engineering import ALL_RAW_FEATURES

model = joblib.load(MODEL_DIR / "heart_best_model.joblib")
X = pd.DataFrame([{
    "age": 50,
    "sex": "1",
    "cp": "0",
    "trestbps": 120,
    "chol": 200,
    "fbs": "0",
    "restecg": "1",
    "thalach": 160,
    "exang": "0",
    "oldpeak": 1.0,
    "slope": "2",
    "ca": "0",
    "thal": "2",
}])[ALL_RAW_FEATURES]
proba = model.predict_proba(X)[0, 1]
print(round(proba, 4))
