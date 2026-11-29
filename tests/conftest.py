import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_synthetic_dataset import build  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory):
    return build(tmp_path_factory.mktemp("care") / "CARE_To_Compare", n_train=1500, n_pred=400,
                 events_per_farm=2, seed=1)
