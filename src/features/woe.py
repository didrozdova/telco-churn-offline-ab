from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import pandas as pd 
from optbinning import OptimalBinning

from sklearn.utils.validation import check_is_fitted
from sklearn.base import BaseEstimator, TransformerMixin

class WOEEncoder(BaseEstimator, TransformerMixin):
    def __init__(
            self,
            cols: Optional[List[str]] = None,
            dtype: str = 'categorical',
            max_n_bins: Optional[int] = None,
            min_bin_size: Optional[float] = None,
            solver: str = "cp",
            divergence: str = "iv",
            cat_cutoff: Optional[float] = None,
            cat_unknown: Optional[float] = None,
            verbose: bool = False,
            default_woe: Optional[float | str | None] = None,
            woe_clip: Optional[float] = 5.0
    ):
        self.cols = cols
        self.dtype = dtype
        self.max_n_bins = max_n_bins
        self.min_bin_size = min_bin_size
        self.solver = solver
        self.divergence = divergence
        self.cat_cutoff = cat_cutoff
        self.cat_unknown = cat_unknown
        self.verbose = verbose
        self.default_woe = default_woe
        self.woe_clip = woe_clip
        self.n_replaced_ = {}


    def fit(self, X: pd.DataFrame, y: pd.Series)-> "WOEEncoder":

        if self.cols is None:
            self.cols_ = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
        else:
            self.cols_ = self.cols

        missing_cols = [col for col in self.cols_ if col not in X.columns]
        if missing_cols:
            raise ValueError(f"Columns not found in X: {missing_cols}")

        self.binners_ = {}
        self.iv_ = {}
        self.feature_names_out_ = []
        self.binning_tables_ = {}

        y = pd.Series(y).astype(int)
        if not set(y.unique()) <= {0, 1} or not (y.sum() > 0) or not (y.sum() < len(y)):
            raise ValueError(f"Targets must be {0, 1}")

        if self.default_woe == "default" or self.default_woe is None:
            pos = (y == 1).sum()
            neg = (y == 0).sum()
            eps = 1e-12
            self.default_woe_ = np.log((pos + eps)/(neg + eps))
        else:
            self.default_woe_ = self.default_woe

        for col in self.cols_:
            x_col = X[col].astype('object')
            optbin = OptimalBinning(
                                    name=col,
                                    divergence=self.divergence,
                                    dtype=self.dtype,
                                    solver=self.solver,
                                    max_n_bins=self.max_n_bins,
                                    min_bin_size=self.min_bin_size,
                                    cat_cutoff=self.cat_cutoff,
                                    cat_unknown=self.default_woe_
                                )
            
            optbin.fit(x_col, y)

            self.binners_[col] = optbin
            self.binning_tables_[col] = optbin.binning_table.build()
            self.iv_[col] = self.binning_tables_[col]['IV']['Totals']
            self.feature_names_out_.append(f"woe__{col}")
        
        self.iv_summary_ = (
                            pd.DataFrame(
                                [{"feature": col, "iv": self.iv_[col]} for col in self.cols_]
                            )
                            .sort_values("iv", ascending=False)
                            .reset_index(drop=True)
                        )

        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, attributes=["binners_", "feature_names_out_", "iv_"])

        missing_cols = [col for col in self.cols_ if col not in X.columns]
        if missing_cols:
            raise ValueError(f"Columns not found in X: {missing_cols}")

        self.n_replaced_ = {}

        X_out = pd.DataFrame(index=X.index)

        for col, out_col in zip(self.cols_, self.feature_names_out_):
            x_woe = self.binners_[col].transform(
                X[col].astype("object"),
                metric="woe",
            )

            x_woe = pd.Series(x_woe, index=X.index, dtype=float)
            x_woe = x_woe.replace([np.inf, -np.inf], np.nan)
            n_replaced = x_woe.isna().sum()
            self.n_replaced_[col] = n_replaced
            x_woe = x_woe.fillna(self.default_woe_)

            if self.woe_clip is not None:
                x_woe = x_woe.clip(-self.woe_clip, self.woe_clip)

            X_out[out_col] = x_woe

        return X_out

    def get_iv_summary(self) -> pd.DataFrame:
        check_is_fitted(self, attributes=['iv_summary_'])
        return self.iv_summary_.copy()
    
    def get_binning_table(self, col: str) -> pd.DataFrame:
        check_is_fitted(self, attributes=['binning_tables_'])
        if col not in self.binning_tables_:
            raise ValueError(f"Unknown column: {col}")
        return self.binning_tables_[col].copy()
    
    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, attributes=["feature_names_out_"])
        if input_features is not None:
            input_features = list(input_features)
            if not len(input_features) == len(self.feature_names_out_):
                raise ValueError("input_features length != self.feature_names_out_")
        return np.asarray(self.feature_names_out_, dtype=object)
