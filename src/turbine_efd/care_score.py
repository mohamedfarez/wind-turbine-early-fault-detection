"""The CARE score (Coverage, Accuracy, Reliability, Earliness).

Implemented from Section 3 of Gück et al. (2024), doi:10.3390/data9120138.

For every sub-dataset ("event") of the benchmark we evaluate the boolean anomaly
predictions of a model on the prediction window and store four ingredients:

* **Coverage**  - point-wise F-beta (beta = 0.5) on *anomaly* events.
* **Accuracy**  - tn / (tn + fp) on *normal* events.
* **Earliness** - weighted share of detected points inside the event window, where
  early points weigh 1 and the weight decays linearly to 0 towards the fault.
* **Reliability** - event-wise F-beta (beta = 0.5): an event counts as "alarm" when
  the criticality counter (Algorithm 1 in the paper) reaches ``criticality_threshold``.

Only timestamps whose status is normal are used for the point-wise metrics, so a
model is neither rewarded nor punished for flagging shut-downs or service periods.

Final score::

    CARE = 0                       if no event raised an alarm
         = mean(Accuracy)          if mean(Accuracy) <= 0.5
         = (w_c*Cov + w_e*Earl + w_r*Rel + w_a*Acc) / sum(w)   otherwise
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score


def criticality(anomalies: pd.Series, normal: pd.Series | None = None, max_value: int = 1000) -> pd.Series:
    """Criticality counter (paper, Algorithm 1).

    +1 when an anomaly is predicted at a normal-status timestamp, -1 (floored at 0)
    when no anomaly is predicted at a normal-status timestamp, unchanged otherwise.
    """
    anomalies = anomalies.sort_index().astype(bool)
    if normal is None:
        normal_arr = np.ones(len(anomalies), dtype=bool)
    else:
        normal_arr = normal.reindex(anomalies.index).fillna(True).astype(bool).to_numpy()
    pred = anomalies.to_numpy()

    out = np.empty(len(pred), dtype=int)
    c = 0
    for i, (a, n) in enumerate(zip(pred, normal_arr)):
        if n:
            c = min(c + 1, max_value) if a else max(c - 1, 0)
        out[i] = c
    return pd.Series(out, index=anomalies.index, name="criticality")


def earliness_weights(n: int, start_of_descend: float = 0.5) -> np.ndarray:
    """Weights over an event window of length n: 1 until ``start_of_descend``, then linear to 0."""
    if not 0 <= start_of_descend < 1:
        raise ValueError("start_of_descend must be in [0, 1)")
    t = np.linspace(0.0, 1.0, n)
    return np.where(t <= start_of_descend, 1.0, (1.0 - t) / (1.0 - start_of_descend))


@dataclass
class CAREScore:
    coverage_beta: float = 0.5
    reliability_beta: float = 0.5
    coverage_w: float = 1.0
    earliness_w: float = 1.0
    reliability_w: float = 1.0
    accuracy_w: float = 2.0
    criticality_threshold: int = 72          # 72 x 10 min = 12 h of consecutive detections
    start_of_descend: float = 0.5            # paper: weight 1 for the first half of the event
    records: list[dict] = field(default_factory=list)

    # ------------------------------------------------------------------ per event
    def evaluate_event(self, event_id: int, event_label: str, event_start, event_end,
                       predicted: pd.Series, normal: pd.Series | None = None) -> dict:
        if event_label not in ("anomaly", "normal"):
            raise ValueError("event_label must be 'anomaly' or 'normal'")
        predicted = predicted.sort_index().astype(bool)
        normal = (pd.Series(True, index=predicted.index) if normal is None
                  else normal.reindex(predicted.index).fillna(True).astype(bool))

        # ground truth: abnormal status = anomaly (ignored below), event window = anomaly
        truth = ~normal
        if event_label == "anomaly":
            truth.loc[event_start:event_end] = True

        y_true, y_pred = truth[normal].to_numpy(), predicted[normal].to_numpy()
        tp = int(np.sum(y_true & y_pred))
        fp = int(np.sum(~y_true & y_pred))
        tn = int(np.sum(~y_true & ~y_pred))
        fn = int(np.sum(y_true & ~y_pred))

        coverage = earliness = np.nan
        if event_label == "anomaly":
            coverage = fbeta_score(y_true, y_pred, beta=self.coverage_beta, zero_division=0.0)
            window = predicted.loc[event_start:event_end].to_numpy()
            if len(window) == 0:
                raise ValueError(f"event {event_id}: event window not inside prediction data")
            w = earliness_weights(len(window), self.start_of_descend)
            earliness = float(np.sum(window * w) / np.sum(w))

        crit = criticality(predicted.loc[:event_end], normal.loc[:event_end])
        record = {
            "event_id": event_id, "event_label": event_label,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "coverage": coverage,
            "accuracy": (tn + tp) / max(tp + fp + tn + fn, 1),
            "earliness": earliness,
            "max_criticality": int(crit.max()) if len(crit) else 0,
        }
        self.records.append(record)
        return record

    # ------------------------------------------------------------------ aggregate
    @property
    def events(self) -> pd.DataFrame:
        df = pd.DataFrame(self.records)
        if not df.empty:
            df["alarm"] = df["max_criticality"] >= self.criticality_threshold
        return df

    def components(self, event_ids=None) -> dict:
        df = self.events
        if event_ids is not None:
            df = df[df["event_id"].isin(event_ids)]
        is_anom = df["event_label"] == "anomaly"
        if is_anom.all() or (~is_anom).all():
            raise ValueError("CARE needs at least one anomaly and one normal event")
        return {
            "coverage": float(df.loc[is_anom, "coverage"].mean()),
            "accuracy": float(df.loc[~is_anom, "accuracy"].mean()),
            "reliability": float(fbeta_score(is_anom, df["alarm"], beta=self.reliability_beta,
                                             zero_division=0.0)),
            "earliness": float(df.loc[is_anom, "earliness"].mean()),
            "n_alarms": int(df["alarm"].sum()),
        }

    def score(self, event_ids=None) -> float:
        c = self.components(event_ids)
        if c["n_alarms"] == 0:
            return 0.0
        if c["accuracy"] <= 0.5:
            return c["accuracy"]
        total = (self.coverage_w * c["coverage"] + self.earliness_w * c["earliness"]
                 + self.reliability_w * c["reliability"] + self.accuracy_w * c["accuracy"])
        return total / (self.coverage_w + self.earliness_w + self.reliability_w + self.accuracy_w)
