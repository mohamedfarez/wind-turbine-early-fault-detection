"""Loading the CARE to Compare dataset.

Expected layout (as shipped in ``CARE_To_Compare.zip`` on Zenodo, doi:10.5281/zenodo.10958774)::

    CARE_To_Compare/
        Wind Farm A/
            event_info.csv           # one row per sub-dataset (event)
            feature_description.csv  # one row per sensor
            datasets/
                0.csv
                3.csv
                ...
        Wind Farm B/
        Wind Farm C/

All CSV files use ``;`` as separator. Each dataset holds one year of training data
(``train_test == 'train'``) followed by the prediction window (``'prediction'``)
with 10-minute resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

import pandas as pd

META_COLUMNS = ["id", "time_stamp", "asset_id", "train_test", "status_type_id"]

# Paper, Section 2: status IDs 0 (normal operation) and 2 (idling) are treated as
# normal behaviour; 1, 3, 4, 5 are abnormal (derating, service, fault, other).
DEFAULT_NORMAL_STATUS = (0, 2)

_STAT_ALIASES = {
    "average": "avg", "avg": "avg",
    "minimum": "min", "min": "min",
    "maximum": "max", "max": "max",
    "std_dev": "std", "std": "std", "standard_deviation": "std",
}


def _normalise_stats(raw: str) -> list[str]:
    return [_STAT_ALIASES[s.strip().lower()] for s in str(raw).split(",") if s.strip()]


@dataclass
class EventData:
    """One sub-dataset of the benchmark, split into training and prediction part."""

    event_id: int
    wind_farm: str
    asset_id: int
    event_label: str                 # 'anomaly' or 'normal'
    event_start: pd.Timestamp
    event_end: pd.Timestamp
    x_train: pd.DataFrame            # sensor values, indexed by time_stamp
    status_train: pd.Series          # True = normal status
    x_test: pd.DataFrame
    status_test: pd.Series
    angle_columns: list[str] = field(default_factory=list)
    counter_columns: list[str] = field(default_factory=list)


class CareToCompare:
    """Thin reader for the CARE to Compare folder structure."""

    WIND_FARMS = ("A", "B", "C")

    def __init__(self, root: str | Path, normal_status: Sequence[int] = DEFAULT_NORMAL_STATUS):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(
                f"Dataset folder {self.root} not found. Download CARE_To_Compare.zip from "
                "https://doi.org/10.5281/zenodo.10958774 and unzip it there."
            )
        self.normal_status = tuple(normal_status)
        self.event_info = self._load_event_info()
        self.feature_descriptions = {
            wf: pd.read_csv(self._farm_dir(wf) / "feature_description.csv", sep=";")
            for wf in self.available_farms
        }

    # ------------------------------------------------------------------ helpers
    def _farm_dir(self, wind_farm: str) -> Path:
        return self.root / f"Wind Farm {wind_farm}"

    @property
    def available_farms(self) -> list[str]:
        return [wf for wf in self.WIND_FARMS if self._farm_dir(wf).exists()]

    def _load_event_info(self) -> pd.DataFrame:
        frames = []
        for wf in self.available_farms:
            info = pd.read_csv(self._farm_dir(wf) / "event_info.csv", sep=";")
            info = info.rename(columns={"asset": "asset_id"})
            info["event_start"] = pd.to_datetime(info["event_start"])
            info["event_end"] = pd.to_datetime(info["event_end"])
            info["wind_farm"] = wf
            frames.append(info)
        if not frames:
            raise FileNotFoundError(f"No 'Wind Farm X' folders found in {self.root}")
        return pd.concat(frames, ignore_index=True)

    def event_ids(self, wind_farm: str | None = None) -> list[int]:
        info = self.event_info
        if wind_farm is not None:
            info = info[info["wind_farm"] == wind_farm]
        return info["event_id"].astype(int).tolist()

    def sensor_columns(self, wind_farm: str, available: Sequence[str],
                       statistics: Sequence[str] = ("avg",)) -> list[str]:
        """Map feature descriptions to CSV column names for the requested statistics.

        Average values are stored either as ``sensor_x`` or ``sensor_x_avg``.
        """
        wanted = {_STAT_ALIASES[s] for s in statistics}
        available = set(available)
        cols: list[str] = []
        for _, row in self.feature_descriptions[wind_farm].iterrows():
            name = row["sensor_name"]
            for stat in _normalise_stats(row["statistics_type"]):
                if stat not in wanted:
                    continue
                for candidate in ([name, f"{name}_avg"] if stat == "avg" else [f"{name}_{stat}"]):
                    if candidate in available and candidate not in cols:
                        cols.append(candidate)
        return cols

    def _flagged_columns(self, wind_farm: str, flag: str, columns: Sequence[str]) -> list[str]:
        fd = self.feature_descriptions[wind_farm]
        if flag not in fd.columns:
            return []
        names = set(fd.loc[fd[flag].astype(bool), "sensor_name"])
        return [c for c in columns if c in names or c.rsplit("_", 1)[0] in names]

    # ------------------------------------------------------------------ loading
    def load_event(self, event_id: int, statistics: Sequence[str] = ("avg",)) -> EventData:
        row = self.event_info.loc[self.event_info["event_id"] == event_id]
        if row.empty:
            raise KeyError(f"Unknown event_id {event_id}")
        row = row.iloc[0]
        wf = row["wind_farm"]
        path = self._farm_dir(wf) / "datasets" / f"{event_id}.csv"

        header = pd.read_csv(path, sep=";", nrows=0).columns
        sensors = self.sensor_columns(wf, header, statistics)
        df = pd.read_csv(path, sep=";", usecols=[c for c in META_COLUMNS if c in header] + sensors,
                         parse_dates=["time_stamp"])
        df = df.sort_values("time_stamp").set_index("time_stamp")
        df[sensors] = df[sensors].astype(float)

        normal = df["status_type_id"].isin(self.normal_status)
        is_train = df["train_test"] == "train"

        return EventData(
            event_id=int(event_id),
            wind_farm=wf,
            asset_id=int(row["asset_id"]),
            event_label=str(row["event_label"]),
            event_start=row["event_start"],
            event_end=row["event_end"],
            x_train=df.loc[is_train, sensors],
            status_train=normal[is_train],
            x_test=df.loc[~is_train, sensors],
            status_test=normal[~is_train],
            angle_columns=self._flagged_columns(wf, "is_angle", sensors),
            counter_columns=self._flagged_columns(wf, "is_counter", sensors),
        )

    def iter_events(self, wind_farm: str | None = None, **kwargs) -> Iterator[EventData]:
        for event_id in self.event_ids(wind_farm):
            yield self.load_event(event_id, **kwargs)
