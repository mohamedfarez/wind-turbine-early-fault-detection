# Wind Turbine Early Fault Detection

[![tests](https://github.com/mohamedfarez/wind-turbine-early-fault-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/mohamedfarez/wind-turbine-early-fault-detection/actions/workflows/tests.yml)

This is a from-scratch reimplementation of

> C. Gück, C. M. A. Roelofs, S. Faulstich (Fraunhofer IEE).
> **CARE to Compare: A Real-World Benchmark Dataset for Early Fault Detection in Wind Turbine Data.**
> *Data* 9(12):138, 2024. [doi:10.3390/data9120138](https://doi.org/10.3390/data9120138) · [arXiv:2404.10320](https://arxiv.org/abs/2404.10320)

The aim is to detect component faults (gearbox, generator, bearings, hydraulics …) in wind turbines
**days before they happen**, using only 10-minute SCADA data, and to score detectors with the paper's
**CARE score** instead of plain accuracy.

## The problem

A wind turbine's SCADA system logs hundreds of sensors every 10 minutes. Faults usually build up slowly.
A bearing gets a little warmer than it should for the current wind and power, and that drift grows over
weeks. A useful detector has to:

* raise the alarm **early** (so maintenance can be planned),
* **cover** the developing anomaly,
* raise **few false alarms** on healthy turbines,
* **not** count obvious events like shut-downs, curtailment or service as anomalies.

## The dataset

| | Wind farm A | Wind farm B | Wind farm C |
|---|---|---|---|
| Turbines | 5 | 9 | 22 |
| Features | 86 | 257 | 957 |
| Sub-datasets (anomaly / normal) | 22 (11 / 11) | 15 (6 / 9) | 58 (27 / 31) |

There are 95 sub-datasets in total, about 89 turbine-years. Each one has a year of training data and a prediction
window of 4–98 days. In anomaly datasets the window ends with a real, labelled fault. The data is on
Zenodo: [doi:10.5281/zenodo.10958774](https://doi.org/10.5281/zenodo.10958774) (5.5 GB zip).

## Approach

```
raw SCADA ──► filter training data ──► preprocess ──► normal-behaviour model ──► threshold ──► CARE score
             (status 0/2, drop        (drop counters,  (autoencoder trained     (adaptive or
              curtailment)            sin/cos angles,   on healthy data only)    fixed, F0.5)
                                      impute, scale)
```

* **Normal-behaviour autoencoder** (`src/turbine_efd/models/autoencoder.py`): learns to reconstruct all sensors
  from healthy operation. High reconstruction error means the turbine is behaving abnormally.
* **Adaptive threshold** (wind farms A, B): a small MLP predicts the *expected* error at the current operating
  point. A timestamp is flagged when `error > ε(x) + γ`.
* **Fixed threshold** (wind farm C): maximises F0.5 between healthy validation data and abnormal-status data.
* **Baselines**: all-normal, all-anomaly, random, and PCA + Isolation Forest.

### CARE score (`src/turbine_efd/care_score.py`)

| Component | What it measures | Computed on |
|---|---|---|
| **C**overage | point-wise F0.5 | anomaly events |
| **A**ccuracy | tn / (tn + fp) | normal events (weight 2) |
| **R**eliability | event-wise F0.5. An alarm is raised when the *criticality* counter reaches 72 (12 h) | all events |
| **E**arliness | detections weighted 1 → 0 from the first half of the event to the fault | anomaly events |

`CARE = 0` if no alarm is ever raised, `= mean Accuracy` if that is ≤ 0.5, and otherwise the weighted mean.
Timestamps with abnormal status are excluded, so flagging a turbine that is already stopped earns nothing.

## Quick start

```bash
pip install -r requirements.txt
pip install -e .

# 1) smoke test on a synthetic dataset with the exact same layout (seconds)
python scripts/make_synthetic_dataset.py --out data/synthetic
python scripts/run_benchmark.py --data-dir data/synthetic --out results/synthetic

# 2) real benchmark: download + unzip CARE_To_Compare.zip into data/
python scripts/run_benchmark.py --data-dir data/CARE_To_Compare --out results/paper
#    a single farm / model:
python scripts/run_benchmark.py --data-dir data/CARE_To_Compare --farms A --models autoencoder

pytest
```

There is also a Colab notebook in [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb).
It downloads the data and runs everything on a free GPU.

## Results

The paper reports CARE over all 95 sub-datasets: all-normal 0, all-anomaly 0, random 0.5,
Isolation Forest < 0.5, and **autoencoder 0.66**.

| Model | A | B | C | All | Paper (all) |
|---|---|---|---|---|---|
| All normal | – | – | – | – | 0.00 |
| All anomaly | – | – | – | – | 0.00 |
| Random | – | – | – | – | 0.50 |
| Isolation Forest | – | – | – | – | < 0.5 |
| Autoencoder | – | – | – | – | 0.66 |

*Run on the full dataset still to do. The table will be filled from `results/paper/summary.csv`.*

## Differences from the paper and assumptions

* The paper does not give the autoencoder's activation. This implementation uses **tanh** hidden layers and a linear output.
* Earliness weights start decaying at **50 %** of the event, as described in the paper. The authors' newer library
  defaults to 25 %, which you can set with `earliness_start_of_descend` in `configs/paper.yaml`.
* The training filter treats "wind in operating range but power ≈ 0" as 4–25 m/s with power ≤ 1 % of rated power.
* Only average statistics are used, which the dataset FAQ recommends. Some min/max/std channels contain
  implausible values.

## Project structure

```
configs/paper.yaml               hyperparameters from the paper
scripts/make_synthetic_dataset.py
scripts/run_benchmark.py
src/turbine_efd/
    data.py                      dataset reader
    preprocessing.py             cleaning + training-data filter
    care_score.py                CARE score + criticality
    benchmark.py                 train / predict / evaluate loop
    models/                      baselines, autoencoder
tests/                           unit + end-to-end tests
```

## License

The code is MIT licensed. The dataset is published by Fraunhofer IEE under CC BY-SA 4.0.
