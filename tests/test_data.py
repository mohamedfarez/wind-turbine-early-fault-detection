from turbine_efd.data import CareToCompare


def test_event_info_loaded(synthetic_root):
    ds = CareToCompare(synthetic_root)
    assert ds.available_farms == ["A", "B", "C"]
    assert len(ds.event_ids()) == 6
    assert set(ds.event_info["event_label"]) == {"anomaly", "normal"}


def test_average_columns_only(synthetic_root):
    ev = CareToCompare(synthetic_root).load_event(0)
    assert "wind_speed_0_avg" in ev.x_train.columns
    assert not any(c.endswith(("_max", "_min", "_std")) for c in ev.x_train.columns)


def test_split_and_status(synthetic_root):
    ev = CareToCompare(synthetic_root).load_event(0)
    assert len(ev.x_train) == 1500 and len(ev.x_test) == 400
    assert ev.x_train.index.max() < ev.x_test.index.min()
    # status 2 (idling) counts as normal, abnormal statuses exist in training
    assert ev.status_train.dtype == bool
    assert 0 < (~ev.status_train).sum() < len(ev.status_train)
    assert ev.event_start in ev.x_test.index


def test_flags_from_feature_description(synthetic_root):
    ev = CareToCompare(synthetic_root).load_event(1)
    assert ev.angle_columns == ["sensor_5"]
    assert ev.counter_columns == ["sensor_6"]
