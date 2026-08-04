"""
train_model.py
================
Trains the heart-disease risk model correctly:
  1. Loads the raw CSV and REMOVES duplicate rows (the raw file has 1025 rows
     but only 302 are unique patients - the rest are exact copies of them.
     Training on that would silently let identical rows sit in both the
     train and test split, which inflates accuracy in a way that would not
     hold up on new/real patients).
  2. Splits into train/test ONCE, before any tuning happens.
  3. Uses feature engineering as an in-pipeline transformer (not a separate
     notebook step) so the exact same logic runs both in training and later
     inside the web app.
  4. Tunes each candidate model with cross-validation on the TRAINING set
     only (GridSearchCV) - never by peeking at test accuracy in a loop.
  5. Evaluates the single chosen model ONCE on the held-out test set and
     reports honest metrics.
  6. Refits the final pipeline on ALL cleaned data (train+test) using the
     winning hyperparameters, and saves it - this is standard practice once
     you've already validated performance, so the deployed model uses every
     available patient record.

Run:
    python train_model.py
Outputs:
    heart_best_model.joblib   -> the deployable sklearn Pipeline
    metrics.json              -> honest test-set metrics for the report
    feature_schema.json       -> input schema used by the web form
"""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                              confusion_matrix, f1_score, precision_score,
                              recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feature_engineering import ALL_RAW_FEATURES, RAW_CATEGORICAL, RAW_NUMERIC, FeatureEngineer

warnings.filterwarnings("ignore")

HERE = Path(__file__).parent
DATA_PATH = HERE.parent / "data" / "heart.csv"
RANDOM_STATE = 42


def load_clean_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    after = len(df)
    print(f"Loaded {before} rows, {before - after} duplicates removed, {after} unique patients kept.")
    return df


def build_preprocessor():
    numeric_features = RAW_NUMERIC + ["trestbps_chol_ratio"]
    categorical_features = RAW_CATEGORICAL + ["age_bin", "oldpeak_level"]

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])


def main():
    df = load_clean_data()
    X = df[ALL_RAW_FEATURES].copy()
    for col in RAW_CATEGORICAL:
        X[col] = X[col].astype(str)
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidates = {
        "LogisticRegression": (
            LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
            {"model__C": [0.01, 0.1, 1.0, 10.0], "model__solver": ["liblinear"]},
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "model__n_estimators": [100, 200, 400],
                "model__max_depth": [None, 5, 10, 20],
                "model__min_samples_split": [2, 5],
            },
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__max_depth": [2, 3, 4],
            },
        ),
    }

    results = []
    fitted_grids = {}
    for name, (estimator, grid) in candidates.items():
        pipe = Pipeline([
            ("features", FeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ])
        search = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        search.fit(X_train, y_train)  # tuning only ever sees the TRAIN split
        fitted_grids[name] = search.best_estimator_

        y_pred = search.best_estimator_.predict(X_test)
        y_prob = search.best_estimator_.predict_proba(X_test)[:, 1]
        results.append({
            "model": name,
            "cv_roc_auc": search.best_score_,
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred),
            "test_recall": recall_score(y_test, y_pred),
            "test_f1": f1_score(y_test, y_pred),
            "test_roc_auc": roc_auc_score(y_test, y_prob),
            "best_params": search.best_params_,
        })
        print(f"{name}: CV ROC-AUC={search.best_score_:.3f}  Test acc={results[-1]['test_accuracy']:.3f}  Test ROC-AUC={results[-1]['test_roc_auc']:.3f}")

    results_df = pd.DataFrame(results).sort_values("cv_roc_auc", ascending=False).reset_index(drop=True)
    print("\nModel comparison (sorted by cross-validated ROC-AUC on the train set):")
    print(results_df[["model", "cv_roc_auc", "test_accuracy", "test_roc_auc", "test_f1"]])

    best_name = results_df.iloc[0]["model"]
    best_row = [r for r in results if r["model"] == best_name][0]
    best_estimator_on_train = fitted_grids[best_name]
    print(f"\nSelected model: {best_name}")

    y_pred = best_estimator_on_train.predict(X_test)
    cm = confusion_matrix(y_test, y_pred).tolist()
    print("Confusion matrix (test set):", cm)

    # Refit the winning configuration on ALL cleaned data for deployment
    final_model = best_estimator_on_train.set_params()
    final_model.fit(X, y)

    model_path = HERE / "heart_best_model.joblib"
    joblib.dump(final_model, model_path)
    print(f"\nSaved deployable pipeline to {model_path}")

    metrics = {
        "selected_model": best_name,
        "cv_roc_auc_train": best_row["cv_roc_auc"],
        "held_out_test_metrics": {
            "accuracy": best_row["test_accuracy"],
            "balanced_accuracy": best_row["test_balanced_accuracy"],
            "precision": best_row["test_precision"],
            "recall": best_row["test_recall"],
            "f1": best_row["test_f1"],
            "roc_auc": best_row["test_roc_auc"],
        },
        "confusion_matrix_test": cm,
        "best_params": best_row["best_params"],
        "all_models_compared": results,
        "n_unique_patients_after_dedup": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }
    with open(HERE / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"Saved metrics to {HERE / 'metrics.json'}")


if __name__ == "__main__":
    main()
