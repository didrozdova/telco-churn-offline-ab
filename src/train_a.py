import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.metrics import roc_auc_score, log_loss

from src.features.feature_engineering import FeatureEngineering
from src.models.model_a import build_model_a_pipeline, ModelAConfig


DATA_DIR = Path("data/processed")
ART_DIR = Path("artifacts/model_a")
ART_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "Churn"

def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"{name}.csv")


def main():
    train = load_split("train")
    val = load_split("val")

    X_train, y_train = train.drop(columns=[TARGET_COL]), train[TARGET_COL].astype(int)
    X_val, y_val = val.drop(columns=[TARGET_COL]), val[TARGET_COL].astype(int)

    assert TARGET_COL not in X_train.columns
    assert "customerID" not in X_train.columns

    fe = FeatureEngineering()
    X_train_fe = fe.transform(X_train)

    num_cols = X_train_fe.select_dtypes(include=["float64"]).columns.tolist()
    cat_cols = X_train_fe.select_dtypes(include=["object", "category", "string"]).columns.tolist()

    missing_num = [c for c in num_cols if c not in X_train_fe.columns]
    if missing_num:
        raise ValueError(f"Missing numeric columns after FE: {missing_num}")

    cfg = ModelAConfig()
    model = build_model_a_pipeline(num_cols=num_cols, cat_cols=cat_cols, cfg=cfg)

    model.fit(X_train, y_train)

    val_proba = model.predict_proba(X_val)[:, 1]
    np.save(ART_DIR / "val_proba.npy", val_proba)
    np.save(ART_DIR / "val_y.npy", y_val.to_numpy())

    metrics = {
        "roc_auc": float(roc_auc_score(y_val, val_proba)),
        "log_loss": float(log_loss(y_val, val_proba, labels=[0, 1])),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_num": int(len(num_cols)),
        "n_cat": int(len(cat_cols)),
    }

    dump(model, ART_DIR / "pipeline.joblib")
    (ART_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (ART_DIR / "columns.json").write_text(
        json.dumps({"num_cols": num_cols, "cat_cols": cat_cols}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (ART_DIR / "config.json").write_text(json.dumps(cfg.__dict__, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()