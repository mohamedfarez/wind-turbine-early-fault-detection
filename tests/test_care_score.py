import numpy as np
import pandas as pd
import pytest

from turbine_efd.care_score import CAREScore, criticality, earliness_weights

IDX = pd.date_range("2023-01-01", periods=10, freq="10min")


def s(values, index=IDX):
    return pd.Series(np.asarray(values, dtype=bool), index=index)


def test_criticality_counts_up_down_and_freezes():
    pred = s([1, 1, 1, 0, 0, 0, 0, 1, 1, 1])
    normal = s([1, 1, 1, 1, 0, 0, 1, 1, 0, 1])
    assert criticality(pred, normal).tolist() == [1, 2, 3, 2, 2, 2, 1, 2, 2, 3]


def test_criticality_floor_at_zero():
    assert criticality(s([0] * 10)).tolist() == [0] * 10


def test_earliness_weights_shape():
    w = earliness_weights(5, 0.5)
    assert w.tolist() == pytest.approx([1, 1, 1, 0.5, 0])


def test_perfect_detector():
    care = CAREScore(criticality_threshold=3)
    care.evaluate_event(0, "anomaly", IDX[2], IDX[8], s([0, 0, 1, 1, 1, 1, 1, 1, 1, 0]))
    care.evaluate_event(1, "normal", IDX[2], IDX[8], s([0] * 10))
    c = care.components()
    assert c["coverage"] == 1 and c["accuracy"] == 1 and c["reliability"] == 1 and c["earliness"] == 1
    assert care.score() == 1


def test_all_normal_scores_zero_and_all_anomaly_scores_low():
    care = CAREScore(criticality_threshold=3)
    care.evaluate_event(0, "anomaly", IDX[2], IDX[8], s([0] * 10))
    care.evaluate_event(1, "normal", IDX[2], IDX[8], s([0] * 10))
    assert care.score() == 0.0                       # no alarm at all

    care = CAREScore(criticality_threshold=3)
    care.evaluate_event(0, "anomaly", IDX[2], IDX[8], s([1] * 10))
    care.evaluate_event(1, "normal", IDX[2], IDX[8], s([1] * 10))
    assert care.score() == 0.0                       # accuracy on normal events is 0


def test_abnormal_status_points_are_ignored():
    care = CAREScore(criticality_threshold=1)
    pred = s([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    normal = s([0, 1, 1, 1, 1, 1, 1, 1, 1, 1])        # false alarm happens during service
    rec = care.evaluate_event(1, "normal", IDX[2], IDX[8], pred, normal)
    assert rec["fp"] == 0 and rec["accuracy"] == 1 and rec["max_criticality"] == 0


def test_late_detection_has_lower_earliness():
    early = CAREScore().evaluate_event(0, "anomaly", IDX[0], IDX[9], s([1] * 5 + [0] * 5))
    late = CAREScore().evaluate_event(0, "anomaly", IDX[0], IDX[9], s([0] * 5 + [1] * 5))
    assert early["earliness"] > late["earliness"]


def test_matches_reference_implementation():
    """Cross-check against the authors' library (pip install energy-fault-detector)."""
    ref = pytest.importorskip("energy_fault_detector.evaluation.care_score")
    rng = np.random.default_rng(0)
    idx = pd.date_range("2023-01-01", periods=2000, freq="10min")
    ours = CAREScore(criticality_threshold=20, start_of_descend=0.25)
    theirs = ref.CAREScore(criticality_threshold=20, ws_start_of_descend=(1, 4))
    for i in range(12):
        label = "anomaly" if i % 2 == 0 else "normal"
        p = 0.3 if label == "anomaly" else 0.05
        pred = pd.Series(rng.random(2000) < p, index=idx)
        pred.iloc[1200:1400] |= label == "anomaly"
        normal = pd.Series(rng.random(2000) > 0.1, index=idx)
        start, end = idx[1000], idx[1600]
        a = ours.evaluate_event(i, label, start, end, pred, normal)
        b = theirs.evaluate_event(start, end, label, pred, normal, event_id=i)
        assert a["max_criticality"] == b["max_criticality"]
        if label == "anomaly":
            assert a["coverage"] == pytest.approx(b["f_beta_score"])
            assert a["earliness"] == pytest.approx(b["weighted_score"], abs=2e-3)
        else:
            assert a["accuracy"] == pytest.approx(b["accuracy"])
    assert ours.score() == pytest.approx(theirs.get_final_score(), abs=1e-3)
