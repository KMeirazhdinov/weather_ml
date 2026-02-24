from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
import mlflow

from .config import load_config


def make_toy_weather(freq: str, n_days: int) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n_days * 24, freq=freq)
    t = np.arange(len(idx))

    # Daily + weekly seasonality + noise (toy)
    daily = 10 * np.sin(2 * np.pi * t / 24)
    weekly = 3 * np.sin(2 * np.pi * t / (24 * 7))
    noise = np.random.normal(0, 1.5, size=len(idx))

    temp = 20 + daily + weekly + noise
    return pd.DataFrame({"ds": idx, "temp": temp})


def make_lag_features(df: pd.DataFrame, target: str, max_lag: int, horizon: int):
    df = df.copy()
    for lag in range(1, max_lag + 1):
        df[f"{target}_lag_{lag}"] = df[target].shift(lag)

    # Predict target at t + horizon (forecast)
    df["y"] = df[target].shift(-horizon)

    df = df.dropna().reset_index(drop=True)
    feature_cols = [c for c in df.columns if c.startswith(f"{target}_lag_")]
    X = df[feature_cols]
    y = df["y"]
    return X, y, feature_cols


def main(config_path: str | Path = "configs/base.yaml"):
    cfg = load_config(config_path)

    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)

    with mlflow.start_run(run_name=cfg.run_name):
        # log config (so you can reproduce)
        mlflow.log_artifact(str(config_path), artifact_path="config")

        # log params
        mlflow.log_params(
            {
                "freq": cfg.freq,
                "n_days": cfg.n_days,
                "target_col": cfg.target_col,
                "max_lag": cfg.max_lag,
                "horizon": cfg.horizon,
                "model_type": cfg.model_type,
                "alpha": cfg.alpha,
                "train_frac": cfg.train_frac,
            }
        )

        # data
        df = make_toy_weather(cfg.freq, cfg.n_days)
        X, y, feature_cols = make_lag_features(df, cfg.target_col, cfg.max_lag, cfg.horizon)

        # time-based split
        n = len(X)
        split = int(n * cfg.train_frac)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        # model
        if cfg.model_type != "ridge":
            raise ValueError(f"Only ridge is implemented in smoke run, got: {cfg.model_type}")

        model = Ridge(alpha=cfg.alpha)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = mean_squared_error(y_test, preds) ** 0.5

        mlflow.log_metrics({"mae": mae, "rmse": rmse})

        # log model (reproducible artifact)
        signature = mlflow.models.infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=X_train.head(5),
        )

        # small artifact: feature list
        feat_path = Path("features_used.txt")
        feat_path.write_text("\n".join(feature_cols), encoding="utf-8")
        mlflow.log_artifact(str(feat_path), artifact_path="metadata")

        print(f"Logged to MLflow. MAE={mae:.4f}, RMSE={rmse:.4f}")


if __name__ == "__main__":
    main()