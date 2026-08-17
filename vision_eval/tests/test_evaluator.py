from __future__ import annotations

from vision_eval import evaluate


def test_ball_metrics_measure_accuracy_identity_latency_and_update_rate() -> None:
    scenarios = ["contact", "occlusion", "reflection", "edge", "high_speed", "blur", "exposure"]
    rows = []
    for index in range(350):
        x = 10.0 + index * 0.2
        rows.append({
            "timestamp": index * 0.02,
            "latency_ms": 24.0,
            "scenario": scenarios[index % len(scenarios)],
            "ground_truth": [{"id": "ball-1", "center_px": [x, 20.0], "center_world_cm": [x / 10, 2.0], "radius_px": 8}],
            "predictions": [{"track_id": 7, "center_px": [x + 0.5, 20.0], "center_world_cm": [x / 10 + 0.05, 2.0], "radius_px": 8.2}],
        })
    report = evaluate("ball", rows)
    assert report["passed"]
    assert report["metrics"]["precision"] == 1.0
    assert report["metrics"]["center_error_cm"]["p95"] < 0.1
    assert report["metrics"]["coordinate_update_hz"] > 49


def test_missing_real_world_labels_block_ball_acceptance() -> None:
    rows = [{"timestamp": 0.0, "scenario": "contact", "latency_ms": 10,
             "ground_truth": [{"id": "b", "center_px": [10, 10]}],
             "predictions": [{"track_id": 1, "center_px": [10, 10]}]}]
    report = evaluate("ball", rows)
    assert not report["passed"]
    assert "center_error_cm_p95" in report["blockers"]
    assert "required_scenario_coverage" in report["blockers"]


def test_navigation_metrics_do_not_confuse_runtime_success_with_accuracy() -> None:
    rows = [{
        "timestamp": index * 0.02,
        "latency_ms": 20,
        "scenario": ("straight", "curve", "intersection", "stop_line", "line_loss")[index % 5],
        "ground_truth": {"center_offset_m": 0.0, "heading_error_rad": 0.0, "event": "none"},
        "prediction": {"center_offset_m": 0.20, "heading_error_rad": 0.0, "event": "none"},
        "recovery_trial_id": "r1" if index == 299 else None,
        "recovered": True,
    } for index in range(300)]
    report = evaluate("navigation", rows)
    assert not report["passed"]
    assert report["metrics"]["lateral_error_m_p95"] == 0.2
    assert "lateral_error_m_p95" in report["blockers"]
