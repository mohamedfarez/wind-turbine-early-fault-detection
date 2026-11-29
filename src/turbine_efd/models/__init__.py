"""Anomaly detection models.

Every model follows the same small interface::

    model.fit(x_normal, x_abnormal=None)   # standardised DataFrames
    model.predict(x) -> np.ndarray[bool]  # True = anomaly
"""

from .autoencoder import AutoencoderDetector
from .baselines import AllAnomaly, AllNormal, IsolationForestDetector, RandomDetector

MODELS = {
    "all_normal": AllNormal,
    "all_anomaly": AllAnomaly,
    "random": RandomDetector,
    "isolation_forest": IsolationForestDetector,
    "autoencoder": AutoencoderDetector,
}

__all__ = ["MODELS", "AllNormal", "AllAnomaly", "RandomDetector", "IsolationForestDetector",
           "AutoencoderDetector"]
