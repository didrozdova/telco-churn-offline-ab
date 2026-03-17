# src/features/feature_engineering.py

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


class FeatureEngineering(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        tenure_bins=(-1, 3, 6, 12, 24, 48, 100),
        tenure_labels=("0-3", "4-6", "7-12", "13-24", "25-48", "49+"),
        drop_raw_numeric: bool = True,
        remove_no_internet_level: bool = True,
    ):
        self.tenure_bins = tenure_bins
        self.tenure_labels = tenure_labels
        self.drop_raw_numeric = drop_raw_numeric
        self.remove_no_internet_level = remove_no_internet_level

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        if "SeniorCitizen" in X.columns:
            X["SeniorCitizen"] = X["SeniorCitizen"].astype("category")

        X["monthly_per_tenure"] = X["MonthlyCharges"] / (X["tenure"] + 1.0)

        X["total_residual"] = X["TotalCharges"] - X["tenure"] * X["MonthlyCharges"]

        X["tenure_bucket"] = pd.cut(
            X["tenure"],
            bins=list(self.tenure_bins),
            labels=list(self.tenure_labels),
        )

        if self.remove_no_internet_level:
            for col in SERVICE_COLS:
                if col in X.columns:
                    X[col] = X[col].replace("No internet service", np.nan)

        if self.drop_raw_numeric:
            X = X.drop(columns=["tenure", "MonthlyCharges", "TotalCharges"], errors="ignore")
        return X
