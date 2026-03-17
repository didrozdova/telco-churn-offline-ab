import json
from pathlib import Path
from sklearn.metrics import roc_auc_score, log_loss

import pandas as pd
import numpy as np
from joblib import dump
from src.features.feature_engineering import FeatureEngineering
from src.features.woe import WOEEncoder
from src.models.model_b import build_model_b_pipeline, ModelBConfig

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

    OUT_DIR = Path(ART_DIR / "woe_tables")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for table in top5:
        get_binning_table_top5 = woe.get_binning_table(table)
        OUT_FILE = OUT_DIR / f"{table}.csv"
        get_binning_table_top5.to_csv(OUT_FILE, index=False)

    woe_cols = top5
    ohe_cols = [col for col in cat_cols if col not in top5]
    col_types = {'num_cols': num_cols, 'woe_cols': woe_cols, 'ohe_cols': ohe_cols}
    (ART_DIR / "columns.json").write_text(json.dumps(col_types, indent=2), encoding="utf-8")
    iv_df.to_csv(ART_DIR / "iv_summary.csv", index=False)
    cfg = ModelBConfig()
    model = build_model_b_pipeline(num_cols=num_cols, woe_cols=woe_cols, ohe_cols=ohe_cols, cfg=cfg)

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
        "n_woe": int(len(woe_cols)),
        "n_ohe": int(len(ohe_cols))
    }

    dump(model, ART_DIR / "pipeline.joblib")
    (ART_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (ART_DIR / "config.json").write_text(json.dumps(cfg.__dict__, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()