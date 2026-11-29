"""Run models over the benchmark and compute CARE scores."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import yaml

from .care_score import CAREScore
from .data import CareToCompare, EventData
from .models import MODELS
from .preprocessing import Preprocessor, training_mask


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_model(name: str, wind_farm: str, cfg: dict, seed: int = 0):
    if name == "autoencoder":
        params = {**cfg["autoencoder"]["common"], **cfg["autoencoder"][wind_farm]}
        return MODELS[name](seed=seed, **params)
    if name == "isolation_forest":
        return MODELS[name](seed=seed, **cfg["isolation_forest"])
    if name == "random":
        return MODELS[name](seed=seed)
    return MODELS[name]()


def predict_event(ev: EventData, model_name: str, cfg: dict, seed: int = 0) -> pd.Series:
    """Train on the event's own training year, return boolean predictions for its prediction window."""
    filt = cfg.get("training_filter", {})
    mask = training_mask(ev.x_train, ev.status_train, tuple(filt.get("wind_range", (4.0, 25.0))),
                         filt.get("power_eps", 0.01))
    pre = Preprocessor(ev.angle_columns, ev.counter_columns).fit(ev.x_train[mask])
    model = make_model(model_name, ev.wind_farm, cfg, seed)
    model.fit(pre.transform(ev.x_train[mask]), x_abnormal=pre.transform(ev.x_train[~ev.status_train]))
    return pd.Series(model.predict(pre.transform(ev.x_test)), index=ev.x_test.index, name="anomaly")


def run(data_dir: str | Path, models: list[str], cfg: dict, farms: list[str] | None = None,
        out_dir: str | Path = "results", seed: int = 0, save_predictions: bool = False) -> pd.DataFrame:
    ds = CareToCompare(data_dir, normal_status=cfg.get("normal_status", (0, 2)))
    farms = farms or ds.available_farms
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scorers = {m: CAREScore(criticality_threshold=cfg.get("criticality_threshold", 72),
                            start_of_descend=cfg.get("earliness_start_of_descend", 0.5)) for m in models}
    farm_of_event: dict[int, str] = {}

    for wf in farms:
        for event_id in ds.event_ids(wf):
            ev = ds.load_event(event_id)
            farm_of_event[event_id] = wf
            for m in models:
                t0 = time.time()
                pred = predict_event(ev, m, cfg, seed)
                rec = scorers[m].evaluate_event(event_id, ev.event_label, ev.event_start, ev.event_end,
                                                pred, ev.status_test)
                print(f"[{wf}] event {event_id:>3} ({ev.event_label:7}) {m:16} "
                      f"max_crit={rec['max_criticality']:>4}  {time.time() - t0:5.1f}s", flush=True)
                if save_predictions:
                    p = out_dir / "predictions" / m
                    p.mkdir(parents=True, exist_ok=True)
                    pred.to_csv(p / f"{event_id}.csv")

    rows, per_event = [], []
    for m, sc in scorers.items():
        ev_df = sc.events.assign(model=m, wind_farm=lambda d: d["event_id"].map(farm_of_event))
        per_event.append(ev_df)
        for scope in [*farms, "all"]:
            ids = None if scope == "all" else ev_df.loc[ev_df["wind_farm"] == scope, "event_id"].tolist()
            try:
                comp = sc.components(ids)
                rows.append({"model": m, "wind_farm": scope, "care": sc.score(ids), **comp})
            except ValueError:  # a farm without both event types
                continue

    summary = pd.DataFrame(rows)
    pd.concat(per_event).to_csv(out_dir / "events.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "run_info.json").write_text(json.dumps({"models": models, "farms": farms, "seed": seed,
                                                       "config": cfg}, indent=2))
    return summary
