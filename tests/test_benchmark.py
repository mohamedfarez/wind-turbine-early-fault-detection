from pathlib import Path

from turbine_efd.benchmark import load_config, run

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "paper.yaml"


def test_end_to_end_on_synthetic(synthetic_root, tmp_path):
    cfg = load_config(CONFIG)
    cfg["criticality_threshold"] = 36          # synthetic prediction windows are short
    summary = run(synthetic_root, ["all_normal", "all_anomaly", "autoencoder"], cfg, farms=["A", "B"],
                  out_dir=tmp_path)
    overall = summary[summary["wind_farm"] == "all"].set_index("model")["care"]
    assert overall["all_normal"] == 0 and overall["all_anomaly"] == 0
    assert overall["autoencoder"] > 0.6
    assert (tmp_path / "events.csv").exists() and (tmp_path / "summary.csv").exists()
