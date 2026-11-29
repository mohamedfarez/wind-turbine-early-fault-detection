import numpy as np

from turbine_efd.data import CareToCompare
from turbine_efd.preprocessing import Preprocessor, training_mask


def test_training_mask_removes_status_and_curtailment(synthetic_root):
    ev = CareToCompare(synthetic_root).load_event(0)
    mask = training_mask(ev.x_train, ev.status_train)
    assert mask.sum() < ev.status_train.sum()          # curtailment removed on top of status
    assert not mask[~ev.status_train].any()


def test_preprocessor_output(synthetic_root):
    ev = CareToCompare(synthetic_root).load_event(0)
    mask = training_mask(ev.x_train, ev.status_train)
    pre = Preprocessor(ev.angle_columns, ev.counter_columns).fit(ev.x_train[mask])
    z = pre.transform(ev.x_test)
    assert "sensor_6" not in z.columns                          # counter dropped
    assert {"sensor_5_sin", "sensor_5_cos"} <= set(z.columns)   # angle encoded
    assert not z.isna().any().any()
    ztrain = pre.transform(ev.x_train[mask])
    assert np.allclose(ztrain.mean(), 0, atol=1e-4)
