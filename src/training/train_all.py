from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    mean_squared_error,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    CLASSIFICATION_THRESHOLD,
    INPUT_FEATURES,
    MODEL_DIR,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    RESULTS_DIR,
    TEST_SIZE,
)
from src.preprocessing.clean_data import clean_data
from src.preprocessing.data_loader import load_data
from src.preprocessing.feature_engineering import FeatureEngineeringTransformer


def make_pipeline(model) -> Pipeline:
    numerical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numerical", numerical, NUMERICAL_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        [
            ("features", FeatureEngineeringTransformer()),
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def _prepare_data() -> pd.DataFrame:
    data = clean_data(load_data())
    data = data.dropna(subset=["glyhb"]).copy()
    return data


def train_regression(data: pd.DataFrame) -> dict:
    X = data[INPUT_FEATURES]
    y = data["glyhb"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    candidates = {
        "random_forest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "model__n_estimators": [200, 300],
                "model__max_features": ["sqrt", 1.0],
            },
        ),
        "gradient_boosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1]},
        ),
    }
    scores = {}
    fitted = {}
    for name, (estimator, grid) in candidates.items():
        search = GridSearchCV(
            make_pipeline(estimator),
            grid,
            cv=5,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        search.fit(X_train, y_train)
        pipeline = search.best_estimator_
        test_rmse = mean_squared_error(y_test, pipeline.predict(X_test)) ** 0.5
        scores[name] = {
            "cv_rmse": float(-search.best_score_),
            "test_rmse": float(test_rmse),
            "best_params": search.best_params_,
        }
        fitted[name] = pipeline
    best_name = min(scores, key=lambda name: scores[name]["cv_rmse"])
    MODEL_DIR.joinpath("regression").mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best_name], MODEL_DIR / "regression" / "regression_pipeline.pkl")
    return {"best_model": best_name, "models": scores}


def train_classification(data: pd.DataFrame) -> dict:
    X = data[INPUT_FEATURES]
    y = (data["glyhb"] > CLASSIFICATION_THRESHOLD).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    candidates = {
        "logistic_regression": (
            LogisticRegression(
                class_weight="balanced", max_iter=2_000, random_state=RANDOM_STATE
            ),
            {"model__C": [0.1, 1.0, 10.0]},
        ),
        "random_forest": (
            RandomForestClassifier(
                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
            ),
            {"model__n_estimators": [200, 300], "model__max_features": ["sqrt", 1.0]},
        ),
    }
    scores = {}
    fitted = {}
    for name, (estimator, grid) in candidates.items():
        search = GridSearchCV(
            make_pipeline(estimator), grid, cv=5, scoring="f1", n_jobs=1
        )
        search.fit(X_train, y_train)
        pipeline = search.best_estimator_
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        scores[name] = {
            "cv_f1": float(search.best_score_),
            "test_f1": float(f1_score(y_test, predictions, zero_division=0)),
            "test_recall": float(recall_score(y_test, predictions, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y_test, probabilities)),
            "best_params": search.best_params_,
        }
        fitted[name] = pipeline
    best_name = max(scores, key=lambda name: scores[name]["cv_f1"])
    best_pipeline = CalibratedClassifierCV(
        estimator=fitted[best_name], method="sigmoid", cv=5
    )
    best_pipeline.fit(X_train, y_train)
    oof_probabilities = cross_val_predict(
        best_pipeline, X_train, y_train, cv=5, method="predict_proba"
    )[:, 1]
    threshold_candidates = np.arange(0.30, 0.71, 0.05)
    threshold_scores = {
        round(float(threshold), 2): float(
            f1_score(
                y_train, (oof_probabilities >= threshold).astype(int), zero_division=0
            )
        )
        for threshold in threshold_candidates
    }
    selected_threshold = max(threshold_scores, key=threshold_scores.get)
    test_probabilities = best_pipeline.predict_proba(X_test)[:, 1]
    selected_test_predictions = (test_probabilities >= selected_threshold).astype(int)
    scores[best_name]["selected_threshold"] = selected_threshold
    scores[best_name]["threshold_f1_scores"] = threshold_scores
    scores[best_name]["selected_test_f1"] = float(
        f1_score(y_test, selected_test_predictions, zero_division=0)
    )
    scores[best_name]["test_brier_score"] = float(
        brier_score_loss(y_test, test_probabilities)
    )
    MODEL_DIR.joinpath("classification").mkdir(parents=True, exist_ok=True)
    joblib.dump(
        best_pipeline, MODEL_DIR / "classification" / "classification_pipeline.pkl"
    )
    return {
        "best_model": best_name,
        "target_definition": f"glyhb > {CLASSIFICATION_THRESHOLD}",
        "selected_threshold": selected_threshold,
        "models": scores,
    }


def train_all() -> dict:
    data = _prepare_data()
    results = {
        "regression": train_regression(data),
        "classification": train_classification(data),
    }
    results["metadata"] = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "input_features": INPUT_FEATURES,
        "classification_target": f"glyhb > {CLASSIFICATION_THRESHOLD}",
        "classification_threshold": results["classification"]["selected_threshold"],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "model_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


if __name__ == "__main__":
    print(json.dumps(train_all(), indent=2))
