"""Generate a tiny dataset with exactly the CARE to Compare folder/column layout.

Used by the test-suite and for a quick smoke run without downloading 5.5 GB:

    python scripts/make_synthetic_dataset.py --out data/synthetic
    python scripts/run_benchmark.py --data-dir data/synthetic
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FREQ = "10min"


def _turbine_signals(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    t = np.arange(n)
    wind = np.clip(8 + 3 * np.sin(2 * np.pi * t / 144) + rng.normal(0, 1.0, n), 0, 25)
    power = np.clip((wind - 3) ** 3 / 1000, 0, 1) + rng.normal(0, 0.01, n)          # scaled by rated power
    gen_temp = 40 + 25 * power + rng.normal(0, 0.5, n)
    gear_temp = 50 + 20 * power + rng.normal(0, 0.5, n)
    bearing_temp = 35 + 15 * power + 0.3 * gear_temp / 10 + rng.normal(0, 0.5, n)
    nacelle_dir = (180 + 30 * np.sin(2 * np.pi * t / 1000) + rng.normal(0, 5, n)) % 360
    counter = np.cumsum(rng.integers(0, 3, n)).astype(float)
    return {
        "wind_speed_0": wind, "power_1": power, "sensor_2": gen_temp, "sensor_3": gear_temp,
        "sensor_4": bearing_temp, "sensor_5": nacelle_dir, "sensor_6": counter,
    }


FEATURES = pd.DataFrame({
    "sensor_name": ["wind_speed_0", "power_1", "sensor_2", "sensor_3", "sensor_4", "sensor_5", "sensor_6"],
    "statistics_type": ["average,maximum,minimum,std_dev", "average", "average", "average",
                        "average", "average", "average"],
    "description": ["Wind speed", "Active power", "Generator temperature", "Gearbox oil temperature",
                    "Main bearing temperature", "Nacelle direction", "Operating hours counter"],
    "unit": ["m/s", "-", "°C", "°C", "°C", "°", "h"],
    "is_angle": [False, False, False, False, False, True, False],
    "is_counter": [False, False, False, False, False, False, True],
})


def make_event(event_id: int, asset: int, label: str, start: pd.Timestamp, n_train: int, n_pred: int,
               rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    n = n_train + n_pred
    ts = pd.date_range(start, periods=n, freq=FREQ)
    sig = _turbine_signals(n, rng)

    status = np.zeros(n, dtype=int)
    # sprinkle some abnormal statuses into training data (derating / service)
    for _ in range(5):
        s = rng.integers(0, n_train - 50)
        status[s:s + rng.integers(10, 40)] = rng.choice([1, 3, 5])
    # some idling (status 2, still counted as normal)
    status[rng.integers(0, n_train, 30)] = 2

    ev_start_i = n_train + n_pred // 4
    ev_end_i = n_train + (3 * n_pred) // 4
    if label == "anomaly":
        # slowly developing bearing fault: temperature drifts upward inside the event window
        ramp = np.linspace(0, 12, ev_end_i - ev_start_i)
        sig["sensor_4"][ev_start_i:ev_end_i] += ramp
        sig["sensor_4"][ev_end_i:] += 12
        status[ev_end_i:ev_end_i + 20] = 4      # fault after the event
    # a curtailment period in training: wind ok but power ~ 0 (should be filtered from training)
    c = rng.integers(0, n_train - 100)
    sig["power_1"][c:c + 60] = 0.0

    df = pd.DataFrame({
        "time_stamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "asset_id": asset,
        "id": np.arange(n),
        "train_test": np.where(np.arange(n) < n_train, "train", "prediction"),
        "status_type_id": status,
    })
    for name, values in sig.items():
        col = f"{name}_avg" if name == "wind_speed_0" else name
        df[col] = np.round(values, 4)
    df["wind_speed_0_max"] = np.round(sig["wind_speed_0"] + abs(rng.normal(1, 0.3, n)), 4)
    df["wind_speed_0_min"] = np.round(sig["wind_speed_0"] - abs(rng.normal(1, 0.3, n)), 4)
    df["wind_speed_0_std"] = np.round(abs(rng.normal(0.5, 0.1, n)), 4)
    # a few missing values like in the real data
    df.loc[rng.integers(0, n, 20), "sensor_3"] = np.nan

    info = {
        "event_id": event_id, "event_label": label, "asset": asset,
        "event_start": ts[ev_start_i].strftime("%Y-%m-%d %H:%M:%S"),
        "event_end": ts[ev_end_i].strftime("%Y-%m-%d %H:%M:%S"),
        "event_start_id": ev_start_i, "event_end_id": ev_end_i,
        "event_description": "synthetic bearing fault" if label == "anomaly" else "",
    }
    return df, info


def build(out: Path, n_train: int = 3000, n_pred: int = 800, events_per_farm: int = 4, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    event_id = 0
    for wf in ("A", "B", "C"):
        farm = out / f"Wind Farm {wf}"
        (farm / "datasets").mkdir(parents=True, exist_ok=True)
        infos = []
        for k in range(events_per_farm):
            label = "anomaly" if k % 2 == 0 else "normal"
            df, info = make_event(event_id, asset=k, label=label, start=pd.Timestamp("2022-01-01"),
                                  n_train=n_train, n_pred=n_pred, rng=rng)
            df.to_csv(farm / "datasets" / f"{event_id}.csv", sep=";", index=False)
            infos.append(info)
            event_id += 1
        pd.DataFrame(infos).to_csv(farm / "event_info.csv", sep=";", index=False)
        FEATURES.to_csv(farm / "feature_description.csv", sep=";", index=False)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/synthetic"))
    p.add_argument("--events-per-farm", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    print("written to", build(a.out, events_per_farm=a.events_per_farm, seed=a.seed))
