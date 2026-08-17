"""按相同帧序列计算离线运行的稳定性与性能诊断指标。"""

from __future__ import annotations

import math
from collections.abc import Iterable
from statistics import mean
from typing import Any

SCORING_PROFILE = "diagnostic-v1"


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _stddev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    average = mean(values)
    return math.sqrt(sum((value - average) ** 2 for value in values) / len(values))


def _nested(payload: dict[str, Any], *path: str, default: Any = None) -> Any:
    value: Any = payload
    for item in path:
        if not isinstance(value, dict):
            return default
        value = value.get(item, default)
    return value


def summarize_run(module: str, rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    values = list(rows)
    successful = [row for row in values if not row.get("error")]
    latencies = [float(row.get("processing_ms", 0.0)) for row in successful]
    errors = len(values) - len(successful)
    base = {
        "scoring_profile": SCORING_PROFILE,
        "module": module,
        "total_frames": len(values),
        "successful_frames": len(successful),
        "error_frames": errors,
        "success_ratio": round(len(successful) / len(values), 6) if values else 0.0,
        "timing_ms": {
            "mean": round(mean(latencies), 3) if latencies else 0.0,
            "p50": round(_percentile(latencies, 0.50), 3),
            "p95": round(_percentile(latencies, 0.95), 3),
            "p99": round(_percentile(latencies, 0.99), 3),
            "max": round(max(latencies), 3) if latencies else 0.0,
        },
    }
    payloads = [row.get("payload") or {} for row in successful]
    details: dict[str, Any]
    if module == "ball_tracking":
        counts = [int(payload.get("count", len(payload.get("balls", [])))) for payload in payloads]
        centers = [
            ball["center_px"]
            for payload in payloads
            for ball in payload.get("balls", [])[:1]
            if isinstance(ball.get("center_px"), (list, tuple)) and len(ball["center_px"]) == 2
        ]
        jitter = [
            math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))
            for a, b in zip(centers, centers[1:])
        ]
        details = {
            "detection_ratio": round(sum(count > 0 for count in counts) / len(counts), 6) if counts else 0.0,
            "mean_target_count": round(mean(counts), 4) if counts else 0.0,
            "center_step_mean_px": round(mean(jitter), 3) if jitter else 0.0,
            "center_step_p95_px": round(_percentile(jitter, 0.95), 3),
        }
    elif module == "target_recognition":
        counts = [int(payload.get("target_count", len(payload.get("targets", [])))) for payload in payloads]
        details = {
            "detection_ratio": round(sum(count > 0 for count in counts) / len(counts), 6) if counts else 0.0,
            "mean_target_count": round(mean(counts), 4) if counts else 0.0,
            "categories": sorted({target.get("category") for payload in payloads for target in payload.get("targets", []) if target.get("category")}),
        }
    elif module == "vehicle_navigation":
        detected = [bool(_nested(payload, "line", "detected", default=False)) for payload in payloads]
        confidences = [float(_nested(payload, "line", "confidence", default=0.0) or 0.0) for payload in payloads]
        offsets = [
            float(value) for value in (_nested(payload, "line", "center_offset_norm") for payload in payloads)
            if value is not None
        ]
        states = [str(_nested(payload, "navigation", "state", default="unknown")) for payload in payloads]
        details = {
            "line_detection_ratio": round(sum(detected) / len(detected), 6) if detected else 0.0,
            "mean_line_confidence": round(mean(confidences), 4) if confidences else 0.0,
            "center_offset_stddev": round(_stddev(offsets), 6),
            "lost_or_fault_frames": sum(value in {"lost_search", "fault"} for value in states),
            "control_allowed_ratio": round(
                sum(bool(payload.get("control_allowed")) for payload in payloads) / len(payloads), 6
            ) if payloads else 0.0,
        }
    elif module == "aiming_target":
        detected = [bool(payload.get("detected")) for payload in payloads]
        errors_uv = [
            math.hypot(float(payload.get("error_u", 0.0)), float(payload.get("error_v", 0.0)))
            for payload in payloads if payload.get("detected")
        ]
        details = {
            "target_detection_ratio": round(sum(detected) / len(detected), 6) if detected else 0.0,
            "mean_control_error": round(mean(errors_uv), 6) if errors_uv else 0.0,
            "control_error_p95": round(_percentile(errors_uv, 0.95), 6),
            "control_allowed_ratio": round(
                sum(bool(payload.get("control_allowed")) for payload in payloads) / len(payloads), 6
            ) if payloads else 0.0,
        }
    else:
        details = {}

    success_ratio = float(base["success_ratio"])
    latency_p95 = float(base["timing_ms"]["p95"])
    timing_score = max(0.0, min(1.0, 1.0 - latency_p95 / 200.0))
    if module == "vehicle_navigation":
        quality = float(details.get("line_detection_ratio", 0.0))
    elif module == "aiming_target":
        quality = float(details.get("target_detection_ratio", 0.0))
    else:
        quality = float(details.get("detection_ratio", success_ratio))
    diagnostic_score = 100.0 * (0.45 * success_ratio + 0.35 * quality + 0.20 * timing_score)
    base["details"] = details
    base["diagnostic_score"] = round(diagnostic_score, 3)
    base["accuracy_warning"] = "未提供人工标注；该分数仅代表运行稳定性与性能，不是准确率。"
    return base


def compare_summaries(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    def delta(a: float, b: float) -> dict[str, float | None]:
        absolute = b - a
        percent = None if a == 0 else absolute / abs(a) * 100.0
        return {
            "absolute": round(absolute, 6),
            "percent": None if percent is None else round(percent, 3),
        }

    return {
        "scoring_profile": SCORING_PROFILE,
        "module": first.get("module"),
        "a": first,
        "b": second,
        "delta": {
            "diagnostic_score": delta(float(first.get("diagnostic_score", 0.0)), float(second.get("diagnostic_score", 0.0))),
            "timing_mean_ms": delta(float(first.get("timing_ms", {}).get("mean", 0.0)), float(second.get("timing_ms", {}).get("mean", 0.0))),
            "timing_p95_ms": delta(float(first.get("timing_ms", {}).get("p95", 0.0)), float(second.get("timing_ms", {}).get("p95", 0.0))),
            "error_frames": delta(float(first.get("error_frames", 0.0)), float(second.get("error_frames", 0.0))),
        },
    }
