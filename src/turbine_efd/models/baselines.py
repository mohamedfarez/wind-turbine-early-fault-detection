"""Reference baselines from the paper's mini-benchmark (Section 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline


class AllNormal:
    """Never raises an anomaly. Expected CARE = 0."""

    def fit(self, x_normal: pd.DataFrame, x_abnormal: pd.DataFrame | None = None):
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(x), dtype=bool)


class AllAnomaly(AllNormal):
    """Flags every timestamp. Expected CARE = 0 (accuracy on normal events is 0)."""

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.ones(len(x), dtype=bool)


class RandomDetector(AllNormal):
    """Coin flip per timestamp. Expected CARE = 0.5."""

    def __init__(self, p: float = 0.5, seed: int = 0):
        self.p, self.rng = p, np.random.default_rng(seed)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.rng.random(len(x)) < self.p


class IsolationForestDetector:
    """PCA (99 % variance) + scikit-learn Isolation Forest, 100 trees, contamination 0.09."""

    def __init__(self, n_estimators: int = 100, contamination: float = 0.09, pca_variance: float = 0.99,
                 seed: int = 0):
        self.pipe = make_pipeline(
            PCA(n_components=pca_variance, random_state=seed),
            IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=seed),
        )

    def fit(self, x_normal: pd.DataFrame, x_abnormal: pd.DataFrame | None = None):
        self.pipe.fit(x_normal.to_numpy())
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict(x.to_numpy()) == -1
