from dataclasses import dataclass

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.features.feature_engineering import FeatureEngineering
from src.preprocessing.pipeline_b import build_preprocessor_b

@dataclass(frozen=True)
class ModelBConfig:
    C: float = 1.0
    max_iter: int = 2000
    solver: str = "liblinear"
    class_weight: str | None = "balanced"
    random_state: int = 42

def build_model_b_pipeline(num_cols: list[str], woe_cols: list[str], ohe_cols: list[str], cfg: ModelBConfig) -> Pipeline:
    preprocessor = build_preprocessor_b(num_cols=num_cols, woe_cols=woe_cols, ohe_cols=ohe_cols)

    clf = LogisticRegression(
        C=cfg.C,
        max_iter=cfg.max_iter,
        solver=cfg.solver,
        class_weight=cfg.class_weight,
        random_state=cfg.random_state,
    )

    return Pipeline(
        steps=[
            ("feat", FeatureEngineering()),
            ("prep", preprocessor),
            ("clf", clf),
        ]
    )