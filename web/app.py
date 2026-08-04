"""
app.py - Flask backend for the Heart Disease Risk web app.

Loads the trained sklearn Pipeline (model/heart_best_model.joblib) and
exposes:
  GET  /                -> the web page (index.html)
  GET  /api/schema       -> the form schema (field labels, options, ranges)
  POST /api/predict      -> {features...} -> {prediction, probability, risk_level}
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "model"

# Make the custom FeatureEngineer class importable so joblib can unpickle it
sys.path.insert(0, str(MODEL_DIR))
from feature_engineering import ALL_RAW_FEATURES, FeatureEngineer  # noqa: E402,F401

app = Flask(__name__)

MODEL_PATH = MODEL_DIR / "heart_best_model.joblib"
SCHEMA_PATH = MODEL_DIR / "feature_schema.json"

model = joblib.load(MODEL_PATH)

with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    SCHEMA = json.load(f)

NUMERIC_FIELDS = {"age", "trestbps", "chol", "thalach", "oldpeak"}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/schema")
def schema():
    return jsonify(SCHEMA)


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}

    missing = [f for f in ALL_RAW_FEATURES if f not in payload]
    if missing:
        return jsonify({"error": f"البيانات دي ناقصة: {', '.join(missing)}"}), 400

    try:
        row = {}
        for field in ALL_RAW_FEATURES:
            value = payload[field]
            row[field] = float(value) if field in NUMERIC_FIELDS else str(int(value))
    except (ValueError, TypeError):
        return jsonify({"error": "في قيمة مدخلة غير صحيحة، تأكد إنك كتبت أرقام صحيحة."}), 400

    X = pd.DataFrame([row])[ALL_RAW_FEATURES]

    try:
        proba = float(1 - model.predict_proba(X)[0, 1])
    except Exception as exc:  # pragma: no cover
        return jsonify({"error": f"حصل خطأ في المعالجة: {exc}"}), 500

    prediction = int(proba >= 0.5)
    if proba < 0.33:
        risk_level = "low"
    elif proba < 0.66:
        risk_level = "medium"
    else:
        risk_level = "high"

    return jsonify({
        "prediction": prediction,
        "probability": round(proba, 4),
        "risk_level": risk_level,
    })


import webbrowser
from threading import Timer

if __name__ == "__main__":
    Timer(1, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    app.run(debug=False, use_reloader=False, host="0.0.0.0", port=5000)
