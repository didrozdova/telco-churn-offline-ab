import numpy as np
from pathlib import Path
import joblib
import pandas as pd

ART_A = Path("artifacts/model_b/pipeline.joblib")
OUT_DIR = Path("artifacts/model_b")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FILE = OUT_DIR / "interpret_model_b.csv"

model_b = joblib.load(ART_A)

prep = model_b.named_steps["prep"]
clf = model_b.named_steps["clf"]

feature_names = prep.get_feature_names_out()
coefs = clf.coef_.ravel()

frame_features = pd.DataFrame({"feature": feature_names,
                               "coef": coefs,
                               "abs_coef": abs(coefs),
                               "odds_ratio": np.exp(coefs)
                              
}).sort_values(by='abs_coef', ascending=False).head(20).reset_index(drop=True)

frame_features.to_csv(OUT_FILE, index=False)