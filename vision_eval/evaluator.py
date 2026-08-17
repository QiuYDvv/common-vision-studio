"""Deterministic, dependency-light evaluation against human ground truth."""

from __future__ import annotations

import math
from collections import defaultdict
from functools import lru_cache
from statistics import mean
from typing import Any, Callable

PROFILE = "commercial-validation-v1"

REQUIRED_SCENARIOS = {
    "ball": {"contact", "occlusion", "reflection", "edge", "high_speed", "blur", "exposure"},
    "aiming": {"center", "ring", "target_loss", "laser_loss"},
    "navigation": {"straight", "curve", "intersection", "stop_line", "line_loss"},
    "recognition": {"distance", "angle", "reflection", "motion_blur", "partial_occlusion"},
}


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * percentile
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _point(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    point = float(value[0]), float(value[1])
    return point if all(math.isfinite(item) for item in point) else None


def _distance(first: Any, second: Any) -> float | None:
    a, b = _point(first), _point(second)
    return None if a is None or b is None else math.hypot(a[0] - b[0], a[1] - b[1])


def _latency_ms(row: dict[str, Any]) -> float | None:
    if row.get("latency_ms") is not None:
        value = float(row["latency_ms"])
        return value if math.isfinite(value) and value >= 0 else None
    capture = row.get("capture_monotonic_ns")
    emitted = row.get("emitted_monotonic_ns")
    if capture is not None and emitted is not None:
        value = (float(emitted) - float(capture)) / 1_000_000.0
        return value if math.isfinite(value) and value >= 0 else None
    return None


def _minimum_cost_matches(
    first_count: int,
    second_count: int,
    cost: Callable[[int, int], float | None],
) -> list[tuple[int, int, float]]:
    candidates = [(value, left, right) for left in range(first_count) for right in range(second_count)
                  if (value := cost(left, right)) is not None]
    if first_count > 14 or second_count > 14:
        selected: list[tuple[int, int, float]] = []
        used_left: set[int] = set()
        used_right: set[int] = set()
        for value, left, right in sorted(candidates):
            if left not in used_left and right not in used_right:
                selected.append((left, right, value))
                used_left.add(left)
                used_right.add(right)
        return selected
    by_left = {left: tuple(sorted((value, right) for value, item, right in candidates if item == left))
               for left in range(first_count)}

    @lru_cache(maxsize=None)
    def solve(left: int, mask: int) -> tuple[int, float, tuple[tuple[int, int, float], ...]]:
        if left >= first_count:
            return 0, 0.0, ()
        best = solve(left + 1, mask)
        for value, right in by_left[left]:
            bit = 1 << right
            if mask & bit:
                continue
            count, total, pairs = solve(left + 1, mask | bit)
            candidate = count + 1, total + value, ((left, right, value),) + pairs
            if candidate[0] > best[0] or (candidate[0] == best[0] and candidate[1] < best[1]):
                best = candidate
        return best

    return list(solve(0, 0)[2])


def _gate(name: str, value: float | int | None, operator: str, threshold: float | int) -> dict[str, Any]:
    if value is None:
        return {"name": name, "status": "blocked", "value": None, "operator": operator,
                "threshold": threshold, "reason": "required ground truth is missing"}
    passed = value <= threshold if operator == "<=" else value >= threshold
    return {"name": name, "status": "pass" if passed else "fail", "value": round(float(value), 6),
            "operator": operator, "threshold": threshold}


def _coverage_gate(module: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    seen = {str(row.get("scenario")) for row in rows if row.get("scenario")}
    missing = sorted(REQUIRED_SCENARIOS[module] - seen)
    return {
        "name": "required_scenario_coverage",
        "status": "pass" if not missing else "blocked",
        "value": sorted(seen),
        "operator": "contains",
        "threshold": sorted(REQUIRED_SCENARIOS[module]),
        "reason": None if not missing else f"missing scenarios: {', '.join(missing)}",
    }


def _base(module: str, rows: list[dict[str, Any]], metrics: dict[str, Any], gates: list[dict[str, Any]]) -> dict[str, Any]:
    gates.append(_coverage_gate(module, rows))
    blockers = [gate["name"] for gate in gates if gate["status"] != "pass"]
    return {
        "profile": PROFILE,
        "module": module,
        "row_count": len(rows),
        "metrics": metrics,
        "gates": gates,
        "passed": not blockers,
        "blockers": blockers,
        "warning": None if not blockers else "Do not claim commercial algorithm acceptance until every gate passes.",
    }


def _ball(rows: list[dict[str, Any]], thresholds: dict[str, float]) -> dict[str, Any]:
    true_positive = false_positive = false_negative = 0
    center_errors_px: list[float] = []
    center_errors_cm: list[float] = []
    radius_errors_px: list[float] = []
    radius_errors_cm: list[float] = []
    latencies = [value for row in rows if (value := _latency_ms(row)) is not None]
    id_history: dict[str, str] = {}
    id_switches = 0
    loss_started: dict[str, float] = {}
    reacquisition_ms: list[float] = []
    matched_times: list[float] = []
    ground_truth_count = 0
    for row in sorted(rows, key=lambda item: float(item.get("timestamp", 0.0))):
        truth = list(row.get("ground_truth") or [])
        predictions = list(row.get("predictions") or [])
        ground_truth_count += len(truth)
        maximum = float(row.get("match_distance_px", thresholds["match_distance_px"]))

        def cost(left: int, right: int) -> float | None:
            value = _distance(truth[left].get("center_px"), predictions[right].get("center_px"))
            return value if value is not None and value <= maximum else None

        matches = _minimum_cost_matches(len(truth), len(predictions), cost)
        true_positive += len(matches)
        false_negative += len(truth) - len(matches)
        false_positive += len(predictions) - len(matches)
        matched_truth = {left for left, _, _ in matches}
        timestamp = float(row.get("timestamp", 0.0))
        for left, right, pixel_error in matches:
            gt, prediction = truth[left], predictions[right]
            center_errors_px.append(pixel_error)
            world_error = _distance(gt.get("center_world_cm"), prediction.get("center_world_cm"))
            if world_error is not None:
                center_errors_cm.append(world_error)
            if gt.get("radius_px") is not None and prediction.get("radius_px") is not None:
                radius_errors_px.append(abs(float(gt["radius_px"]) - float(prediction["radius_px"])))
            if gt.get("radius_cm") is not None and prediction.get("radius_cm") is not None:
                radius_errors_cm.append(abs(float(gt["radius_cm"]) - float(prediction["radius_cm"])))
            gt_id = str(gt.get("id", f"frame-object-{left}"))
            track_id = prediction.get("track_id")
            if track_id is not None:
                track = str(track_id)
                if gt_id in id_history and id_history[gt_id] != track:
                    id_switches += 1
                id_history[gt_id] = track
            if gt_id in loss_started:
                reacquisition_ms.append(max(0.0, (timestamp - loss_started.pop(gt_id)) * 1000.0))
            matched_times.append(timestamp)
        for left, gt in enumerate(truth):
            gt_id = str(gt.get("id", f"frame-object-{left}"))
            if left not in matched_truth and gt_id not in loss_started:
                loss_started[gt_id] = timestamp
    precision = _ratio(true_positive, true_positive + false_positive)
    recall = _ratio(true_positive, true_positive + false_negative)
    update_hz = None
    unique_times = sorted(set(matched_times))
    if len(unique_times) > 1 and unique_times[-1] > unique_times[0]:
        update_hz = (len(unique_times) - 1) / (unique_times[-1] - unique_times[0])
    metrics = {
        "ground_truth_objects": ground_truth_count,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(_ratio(2 * precision * recall, precision + recall), 6),
        "center_error_px": {"mean": _percentile(center_errors_px, 0.5) if center_errors_px else None,
                            "p95": _percentile(center_errors_px, 0.95)},
        "center_error_cm": {"mean": round(mean(center_errors_cm), 6) if center_errors_cm else None,
                            "p95": _percentile(center_errors_cm, 0.95)},
        "radius_error_px_p95": _percentile(radius_errors_px, 0.95),
        "radius_error_cm_p95": _percentile(radius_errors_cm, 0.95),
        "id_switches": id_switches,
        "id_switches_per_1000": _ratio(id_switches * 1000.0, true_positive) if true_positive else None,
        "loss_ratio": _ratio(false_negative, ground_truth_count),
        "reacquisition_ms_p95": (
            _percentile(reacquisition_ms, 0.95) if reacquisition_ms
            else (0.0 if ground_truth_count and false_negative == 0 else None)
        ),
        "latency_ms_p95": _percentile(latencies, 0.95),
        "coordinate_update_hz": update_hz,
    }
    gates = [
        _gate("minimum_ground_truth_objects", ground_truth_count, ">=", thresholds["minimum_objects"]),
        _gate("precision", precision, ">=", thresholds["precision"]),
        _gate("recall", recall, ">=", thresholds["recall"]),
        _gate("center_error_cm_p95", metrics["center_error_cm"]["p95"], "<=", thresholds["center_error_cm_p95"]),
        _gate("id_switches_per_1000", metrics["id_switches_per_1000"], "<=", thresholds["id_switches_per_1000"]),
        _gate("reacquisition_ms_p95", metrics["reacquisition_ms_p95"], "<=", thresholds["reacquisition_ms_p95"]),
        _gate("latency_ms_p95", metrics["latency_ms_p95"], "<=", thresholds["latency_ms_p95"]),
        _gate("coordinate_update_hz", update_hz, ">=", thresholds["coordinate_update_hz"]),
    ]
    return _base("ball", rows, metrics, gates)


def _aiming(rows: list[dict[str, Any]], thresholds: dict[str, float]) -> dict[str, Any]:
    errors_px: list[float] = []
    errors_mm: list[float] = []
    latencies = [value for row in rows if (value := _latency_ms(row)) is not None]
    trial_starts: dict[str, float] = {}
    settling_ms: list[float] = []
    closed_loop_rows = 0
    for row in sorted(rows, key=lambda item: float(item.get("timestamp", 0.0))):
        timestamp = float(row.get("timestamp", 0.0))
        if row.get("hardware_closed_loop") is True:
            closed_loop_rows += 1
        pixel_error = _point(row.get("error_px"))
        metric_error = _point(row.get("error_mm"))
        if pixel_error is not None:
            errors_px.append(math.hypot(*pixel_error))
        if metric_error is not None:
            errors_mm.append(math.hypot(*metric_error))
        trial = str(row.get("trial_id", "default"))
        if row.get("target_changed"):
            trial_starts[trial] = timestamp
        if row.get("locked") and trial in trial_starts:
            settling_ms.append(max(0.0, (timestamp - trial_starts.pop(trial)) * 1000.0))
    trials = len({str(row.get("trial_id")) for row in rows if row.get("trial_id") is not None})
    lock_ratio = _ratio(sum(bool(row.get("locked")) for row in rows), len(rows))
    metrics = {
        "trial_count": trials,
        "hardware_closed_loop_ratio": _ratio(closed_loop_rows, len(rows)),
        "error_px_mean": round(mean(errors_px), 6) if errors_px else None,
        "error_px_p95": _percentile(errors_px, 0.95),
        "error_mm_mean": round(mean(errors_mm), 6) if errors_mm else None,
        "error_mm_p95": _percentile(errors_mm, 0.95),
        "settling_ms_p95": _percentile(settling_ms, 0.95),
        "lock_ratio": lock_ratio,
        "latency_ms_p95": _percentile(latencies, 0.95),
    }
    gates = [
        _gate("minimum_trials", trials, ">=", thresholds["minimum_trials"]),
        _gate("hardware_closed_loop_ratio", metrics["hardware_closed_loop_ratio"], ">=", 1.0),
        _gate("steady_error_mm_p95", metrics["error_mm_p95"], "<=", thresholds["error_mm_p95"]),
        _gate("settling_ms_p95", metrics["settling_ms_p95"], "<=", thresholds["settling_ms_p95"]),
        _gate("lock_ratio", lock_ratio, ">=", thresholds["lock_ratio"]),
        _gate("latency_ms_p95", metrics["latency_ms_p95"], "<=", thresholds["latency_ms_p95"]),
    ]
    return _base("aiming", rows, metrics, gates)


def _navigation(rows: list[dict[str, Any]], thresholds: dict[str, float]) -> dict[str, Any]:
    lateral_errors: list[float] = []
    heading_errors: list[float] = []
    latencies = [value for row in rows if (value := _latency_ms(row)) is not None]
    event_tp = event_fp = event_fn = 0
    recovery: dict[str, bool] = {}
    labelled = 0
    for row in rows:
        truth, prediction = row.get("ground_truth") or {}, row.get("prediction") or {}
        if truth:
            labelled += 1
        if truth.get("center_offset_m") is not None and prediction.get("center_offset_m") is not None:
            lateral_errors.append(abs(float(truth["center_offset_m"]) - float(prediction["center_offset_m"])))
        if truth.get("heading_error_rad") is not None and prediction.get("heading_error_rad") is not None:
            heading_errors.append(abs(float(truth["heading_error_rad"]) - float(prediction["heading_error_rad"])))
        expected = str(truth.get("event", "none"))
        observed = str(prediction.get("event", "none"))
        if expected != "none" and observed == expected:
            event_tp += 1
        elif observed != "none":
            event_fp += 1
        if expected != "none" and observed != expected:
            event_fn += 1
        if row.get("recovery_trial_id") is not None:
            recovery[str(row["recovery_trial_id"])] = bool(row.get("recovered", False))
    event_precision = _ratio(event_tp, event_tp + event_fp)
    event_recall = _ratio(event_tp, event_tp + event_fn)
    event_f1 = _ratio(2 * event_precision * event_recall, event_precision + event_recall)
    recovery_rate = _ratio(sum(recovery.values()), len(recovery)) if recovery else None
    metrics = {
        "labelled_frames": labelled,
        "lateral_error_m_mean": round(mean(lateral_errors), 6) if lateral_errors else None,
        "lateral_error_m_p95": _percentile(lateral_errors, 0.95),
        "heading_error_rad_p95": _percentile(heading_errors, 0.95),
        "event_precision": event_precision,
        "event_recall": event_recall,
        "event_f1": event_f1,
        "recovery_trials": len(recovery),
        "recovery_success_ratio": recovery_rate,
        "latency_ms_p95": _percentile(latencies, 0.95),
    }
    gates = [
        _gate("minimum_labelled_frames", labelled, ">=", thresholds["minimum_frames"]),
        _gate("lateral_error_m_p95", metrics["lateral_error_m_p95"], "<=", thresholds["lateral_error_m_p95"]),
        _gate("event_f1", event_f1, ">=", thresholds["event_f1"]),
        _gate("recovery_success_ratio", recovery_rate, ">=", thresholds["recovery_success_ratio"]),
        _gate("latency_ms_p95", metrics["latency_ms_p95"], "<=", thresholds["latency_ms_p95"]),
    ]
    return _base("navigation", rows, metrics, gates)


def _bbox_iou(first: Any, second: Any) -> float:
    if not isinstance(first, (list, tuple)) or not isinstance(second, (list, tuple)) or len(first) != 4 or len(second) != 4:
        return 0.0
    ax1, ay1, ax2, ay2 = map(float, first)
    bx1, by1, bx2, by2 = map(float, second)
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - intersection
    return _ratio(intersection, union)


def _recognition(rows: list[dict[str, Any]], thresholds: dict[str, float]) -> dict[str, Any]:
    tp = fp = fn = ground_truth_count = 0
    per_category: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    latencies = [value for row in rows if (value := _latency_ms(row)) is not None]
    pose_errors: list[float] = []
    for row in rows:
        truth = list(row.get("ground_truth") or [])
        predictions = list(row.get("predictions") or [])
        ground_truth_count += len(truth)

        def cost(left: int, right: int) -> float | None:
            if str(truth[left].get("category")) != str(predictions[right].get("category")):
                return None
            iou = _bbox_iou(truth[left].get("bbox"), predictions[right].get("bbox"))
            return 1.0 - iou if iou >= thresholds["iou"] else None

        matches = _minimum_cost_matches(len(truth), len(predictions), cost)
        matched_truth = {left for left, _, _ in matches}
        matched_predictions = {right for _, right, _ in matches}
        tp += len(matches)
        fp += len(predictions) - len(matches)
        fn += len(truth) - len(matches)
        for left, right, _ in matches:
            category = str(truth[left].get("category"))
            per_category[category][0] += 1
            pose = predictions[right].get("pose") or {}
            if pose.get("reprojection_error_px") is not None:
                pose_errors.append(float(pose["reprojection_error_px"]))
        for left, item in enumerate(truth):
            if left not in matched_truth:
                per_category[str(item.get("category"))][2] += 1
        for right, item in enumerate(predictions):
            if right not in matched_predictions:
                per_category[str(item.get("category"))][1] += 1
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    metrics = {
        "ground_truth_objects": ground_truth_count,
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * precision * recall, precision + recall),
        "pose_reprojection_error_px_p95": _percentile(pose_errors, 0.95),
        "latency_ms_p95": _percentile(latencies, 0.95),
        "per_category": {
            category: {"precision": _ratio(values[0], values[0] + values[1]),
                       "recall": _ratio(values[0], values[0] + values[2]), "tp": values[0], "fp": values[1], "fn": values[2]}
            for category, values in sorted(per_category.items())
        },
    }
    gates = [
        _gate("minimum_ground_truth_objects", ground_truth_count, ">=", thresholds["minimum_objects"]),
        _gate("precision", precision, ">=", thresholds["precision"]),
        _gate("recall", recall, ">=", thresholds["recall"]),
        _gate("pose_reprojection_error_px_p95", metrics["pose_reprojection_error_px_p95"], "<=", thresholds["pose_error_px_p95"]),
        _gate("latency_ms_p95", metrics["latency_ms_p95"], "<=", thresholds["latency_ms_p95"]),
    ]
    return _base("recognition", rows, metrics, gates)


DEFAULT_THRESHOLDS: dict[str, dict[str, float]] = {
    "ball": {"match_distance_px": 30.0, "minimum_objects": 300.0, "precision": 0.95, "recall": 0.95,
             "center_error_cm_p95": 1.0, "id_switches_per_1000": 5.0, "reacquisition_ms_p95": 200.0,
             "latency_ms_p95": 80.0, "coordinate_update_hz": 30.0},
    "aiming": {"minimum_trials": 5.0, "error_mm_p95": 5.0, "settling_ms_p95": 1000.0,
               "lock_ratio": 0.90, "latency_ms_p95": 80.0},
    "navigation": {"minimum_frames": 300.0, "lateral_error_m_p95": 0.05, "event_f1": 0.90,
                   "recovery_success_ratio": 0.95, "latency_ms_p95": 80.0},
    "recognition": {"iou": 0.50, "minimum_objects": 100.0, "precision": 0.90, "recall": 0.90,
                    "pose_error_px_p95": 3.0, "latency_ms_p95": 80.0},
}


def evaluate(module: str, rows: list[dict[str, Any]], overrides: dict[str, float] | None = None) -> dict[str, Any]:
    normalized = str(module).strip().lower()
    aliases = {"ball_tracking": "ball", "aiming_target": "aiming", "vehicle_navigation": "navigation",
               "target_recognition": "recognition"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in DEFAULT_THRESHOLDS:
        raise ValueError(f"unsupported evaluation module: {module}")
    if not rows:
        raise ValueError("evaluation dataset is empty")
    thresholds = dict(DEFAULT_THRESHOLDS[normalized])
    if overrides:
        unknown = sorted(set(overrides) - set(thresholds))
        if unknown:
            raise ValueError(f"unknown thresholds: {', '.join(unknown)}")
        thresholds.update({key: float(value) for key, value in overrides.items()})
    return {"ball": _ball, "aiming": _aiming, "navigation": _navigation,
            "recognition": _recognition}[normalized](rows, thresholds)
