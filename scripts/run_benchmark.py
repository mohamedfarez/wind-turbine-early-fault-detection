"""Run the CARE to Compare mini-benchmark.

Examples
--------
Smoke test on synthetic data::

    python scripts/make_synthetic_dataset.py --out data/synthetic
    python scripts/run_benchmark.py --data-dir data/synthetic --out results/synthetic

Full benchmark (after unzipping CARE_To_Compare.zip into data/)::

    python scripts/run_benchmark.py --data-dir data/CARE_To_Compare --out results/paper
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from turbine_efd.benchmark import load_config, run  # noqa: E402
from turbine_efd.models import MODELS  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "paper.yaml")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--farms", nargs="+", choices=["A", "B", "C"])
    p.add_argument("--out", type=Path, default=ROOT / "results" / "run")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-predictions", action="store_true")
    a = p.parse_args()

    summary = run(a.data_dir, a.models, load_config(a.config), farms=a.farms, out_dir=a.out, seed=a.seed,
                  save_predictions=a.save_predictions)
    cols = ["model", "wind_farm", "care", "coverage", "accuracy", "reliability", "earliness"]
    print("\n" + summary[cols].round(3).to_string(index=False))
    print(f"\nresults written to {a.out}")


if __name__ == "__main__":
    main()
