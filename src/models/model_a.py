from dataclasses import dataclass

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.features.feature_engineering import FeatureEngineering
from src.preprocessing.pipeline_a import build_preprocessor


@dataclass(frozen=True)
class ModelAConfig:
    C: float = 1.0
    max_iter: int = 2000
    solver: str = "liblinear"
    class_weight: str | None = "balanced"
    random_state: int = 42


def build_model_a_pipeline(num_cols: list[str], cat_cols: list[str], cfg: ModelAConfig) -> Pipeline:
    preprocessor = build_preprocessor(num_cols=num_cols, cat_cols=cat_cols)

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