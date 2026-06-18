"""
Train and compare RUL prediction models.
Saves trained models and evaluation metrics to /models.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from features import build_features, get_feature_columns

DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_DIR = Path(__file__).parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)


def load_data():
    train = pd.read_csv(DATA_DIR / "raw" / "train.csv")
    test = pd.read_csv(DATA_DIR / "raw" / "test.csv")
    rul_true = pd.read_csv(DATA_DIR / "raw" / "rul_true.csv")
    return train, test, rul_true


def evaluate(model, X, y_true, scaler=None):
    if scaler:
        X = scaler.transform(X)
    y_pred = model.predict(X).clip(0)
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def train_all():
    print("Loading data...")
    train_raw, test_raw, rul_true = load_data()

    print("Building features...")
    train = build_features(train_raw, clip=True)
    test = build_features(test_raw, clip=False)

    feat_cols = get_feature_columns(train)
    X_train = train[feat_cols].values
    y_train = train["RUL"].values

    # For test: use last cycle per engine
    test_last = test.groupby("unit").last().reset_index()
    X_test = test_last[feat_cols].values
    y_test = rul_true.set_index("unit").loc[test_last["unit"]]["RUL"].values

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Ridge": Ridge(alpha=10),
        "RandomForest": RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=42),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                                          n_jobs=-1, random_state=42, verbosity=0)

    results = {}
    for name, model in models.items():
        print(f"Training {name}...")
        needs_scale = name == "Ridge"
        Xtr = X_train_s if needs_scale else X_train
        model.fit(Xtr, y_train)
        sc = scaler if needs_scale else None
        metrics = evaluate(model, X_test, y_test, scaler=sc)
        results[name] = metrics
        print(f"  {name}: MAE={metrics['MAE']}  RMSE={metrics['RMSE']}  R2={metrics['R2']}")

        with open(MODEL_DIR / f"{name.lower()}.pkl", "wb") as f:
            pickle.dump({"model": model, "scaler": sc, "features": feat_cols}, f)

    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    # Save processed test predictions for dashboard
    best_name = min(results, key=lambda k: results[k]["MAE"])
    best = pickle.load(open(MODEL_DIR / f"{best_name.lower()}.pkl", "rb"))
    Xb = best["scaler"].transform(X_test) if best["scaler"] else X_test
    preds = best["model"].predict(Xb).clip(0)
    test_last = test_last.copy()
    test_last["RUL_true"] = y_test
    test_last["RUL_pred"] = preds
    test_last[["unit", "cycle", "RUL_true", "RUL_pred"]].to_csv(
        DATA_DIR / "processed" / "test_predictions.csv", index=False
    )

    # Save full train with RUL for dashboard
    train[["unit", "cycle", "RUL"] + feat_cols[:5]].to_csv(
        DATA_DIR / "processed" / "train_processed.csv", index=False
    )

    print(f"\nBest model: {best_name} (MAE={results[best_name]['MAE']})")
    print("Done. Models saved to /models")


if __name__ == "__main__":
    (DATA_DIR / "processed").mkdir(exist_ok=True)
    train_all()
