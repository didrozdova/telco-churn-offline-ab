import json
import numpy as np
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

DATA_DIR = Path("data/processed")
ART_A = Path("artifacts/model_a/pipeline.joblib")
OUT_DIR = Path("artifacts/final")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "Churn"

def main():
    model_a = joblib.load(ART_A)
    test = pd.read_csv(DATA_DIR / "test.csv")

    X_test, y_test = test.drop(columns=[TARGET_COL]), test[TARGET_COL].astype(int)
    
    assert TARGET_COL not in X_test.columns
    assert "customerID" not in X_test.columns
    
    test_proba = model_a.predict_proba(X_test)[:, 1]

    np.save(OUT_DIR / "test_proba.npy", test_proba)
    np.save(OUT_DIR / "test_y.npy", y_test.to_numpy())

    metrics = {
        "model": "model_a",
        "pipeline_path": str(ART_A),
        "roc_auc": float(roc_auc_score(y_test, test_proba)),
        "log_loss": float(log_loss(y_test, test_proba, labels=[0, 1])),
        "n_test": int(len(test))
    }
    
    (OUT_DIR / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()