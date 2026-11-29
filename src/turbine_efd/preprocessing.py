"""Preprocessing for SCADA data.

The raw benchmark data is not cleaned. Following the paper and the dataset FAQ we:

1. drop counter sensors (monotonically increasing, carry no behaviour information);
2. replace angle sensors by their sine and cosine;
3. drop columns that are mostly missing or constant in the training data;
4. fill gaps (forward fill, then training median);
5. standardise with statistics of the *normal* training data only.

``training_mask`` builds the set of rows used to learn normal behaviour:
normal status AND not "wind in operating range while power is ~0"
(curtailment / stops not covered by the status codes, Section 4.2 of the paper).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def find_column(columns, prefix: str) -> str | None:
    for c in columns:
        if c.startswith(prefix):
            return c
    return None


def training_mask(x: pd.DataFrame, normal_status: pd.Series, wind_range: tuple[float, float] = (4.0, 25.0),
                  power_eps: float = 0.01) -> pd.Series:
    mask = normal_status.reindex(x.index).fillna(False).astype(bool)
    wind_col, power_col = find_column(x.columns, "wind_speed"), find_column(x.columns, "power")
    if wind_col is not None and power_col is not None:
        wind, power = x[wind_col], x[power_col]
        stopped = wind.between(*wind_range) & (power.abs() <= power_eps)
        mask &= ~stopped.fillna(False)
    return mask


@dataclass
class Preprocessor:
    angle_columns: list[str] = field(default_factory=list)
    counter_columns: list[str] = field(default_factory=list)
    max_nan_fraction: float = 0.2
    min_std: float = 1e-6

    def _transform_raw(self, x: pd.DataFrame) -> pd.DataFrame:
        x = x.drop(columns=[c for c in self.counter_columns if c in x.columns])
        for col in [c for c in self.angle_columns if c in x.columns]:
            rad = np.deg2rad(x[col])
            x = x.drop(columns=col)
            x[f"{col}_sin"], x[f"{col}_cos"] = np.sin(rad), np.cos(rad)
        return x

    def fit(self, x: pd.DataFrame) -> "Preprocessor":
        x = self._transform_raw(x)
        keep = x.columns[x.isna().mean() <= self.max_nan_fraction]
        x = x[keep]
        self.median_ = x.median()
        x = x.ffill().fillna(self.median_)
        std = x.std()
        self.columns_ = list(std.index[std > self.min_std])
        self.mean_, self.std_ = x[self.columns_].mean(), std[self.columns_]
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        x = self._transform_raw(x)
        for c in self.columns_:
            if c not in x.columns:
                x[c] = np.nan
        x = x[self.columns_].ffill().fillna(self.median_[self.columns_])
        return ((x - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, x: pd.DataFrame) -> pd.DataFrame:
        return self.fit(x).transform(x)
