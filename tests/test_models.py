import numpy as np
import pandas as pd
import pytest

from turbine_efd.models import MODELS, AutoencoderDetector


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(3000, 2))
    mix = rng.normal(size=(2, 8))
    normal = pd.DataFrame(latent @ mix + 0.05 * rng.normal(size=(3000, 8)))
    normal = (normal - normal.mean()) / normal.std()
    test_ok = normal.iloc[:200]
    test_bad = test_ok.copy()
    test_bad[3] += 4.0                      # one sensor drifts away from the learned relationship
    return normal, test_ok, test_bad


@pytest.mark.parametrize("name", ["all_normal", "all_anomaly", "random", "isolation_forest"])
def test_baselines_interface(name, toy):
    normal, ok, bad = toy
    pred = MODELS[name]().fit(normal).predict(bad)
    assert pred.dtype == bool and len(pred) == len(bad)


@pytest.mark.parametrize("threshold", ["adaptive", "fixed"])
def test_autoencoder_separates_drift(threshold, toy):
    normal, ok, bad = toy
    ae = AutoencoderDetector(hidden=[6, 2, 6], learning_rate=5e-3, max_epochs=40, threshold=threshold,
                             gamma=0.3).fit(normal, x_abnormal=bad.iloc[:50])
    assert ae.predict(ok).mean() < 0.1
    assert ae.predict(bad).mean() > 0.9
