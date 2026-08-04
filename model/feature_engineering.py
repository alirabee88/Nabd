"""Shared feature engineering step used by both training and the web app.
Keeping this in its own module (instead of inside train_model.py) means the
saved .joblib pipeline can always be unpickled, regardless of whether it's
loaded from a training script run as __main__ or from the Flask app.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
RAW_CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
ALL_RAW_FEATURES = RAW_NUMERIC + RAW_CATEGORICAL


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds the engineered features used by the model, as a proper pipeline
    step so training and the live web app can never drift apart."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["age_bin"] = pd.cut(
            X["age"], bins=[0, 40, 50, 60, 120],
            labels=["30-40", "41-50", "51-60", "61+"]
        ).astype(str)
        X["trestbps_chol_ratio"] = X["trestbps"] / X["chol"].replace(0, np.nan)
        X["trestbps_chol_ratio"] = X["trestbps_chol_ratio"].fillna(
            X["trestbps_chol_ratio"].median()
        )
        X["oldpeak_level"] = pd.cut(
            X["oldpeak"], bins=[-0.1, 1.0, 2.5, 100],
            labels=["low", "medium", "high"]
        ).astype(str)
        return X
