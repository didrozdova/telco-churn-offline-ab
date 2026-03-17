from pathlib import Path

import pandas as pd
import numpy as np

from src.features.feature_engineering import FeatureEngineering
from src.features.woe import WOEEncoder

import warnings

warnings.filterwarnings(
    "ignore",
    message=".*force_all_finite.*was renamed to.*ensure_all_finite.*",
    category=FutureWarning,
)

DATA_DIR = Path("data/processed")
ART_DIR = Path("artifacts/model_b")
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


    woe = WOEEncoder(cols=cat_cols, default_woe='default')
    woe.fit(X_train_fe[cat_cols], y_train)
    iv_df = woe.get_iv_summary()
    top5 = iv_df["feature"].head(5).tolist()


if __name__ == "__main__":
    main()