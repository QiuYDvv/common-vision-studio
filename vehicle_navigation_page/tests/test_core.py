from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from vehicle_navigation_page.core import (
    LineEstimate,
    NavigationCommand,
    NavigationConfig,
    NavigationState,
    NavigationStateMachine,
    RoadEvents,
    TargetEstimate,
    VehicleNavigationPipeline,
)


def frame_with_line(x: int = 160, *, cross: bool = False, curved: bool = False) -> np.ndarray:
    frame = np.full((240, 320, 3), 230, np.uint8)
    if curved:
        points = []
        for y in range(239, -1, -3):
            forward = (239 - y) / 239
            points.append((round(160 - 60 * forward * forward), y))
        cv2.polylines(frame, [np.asarray(points, np.int32)], False, (18, 18, 18), 12)
    else:
        cv2.line(frame, (x, 239), (x, 0), (18, 18, 18), 12)
    if cross:
        cv2.line(frame, (18, 140), (302, 140), (18, 18, 18), 12)
    return frame


def pipeline(*, confirm_frames: int = 1, strict: bool = False) -> VehicleNavigationPipeline:
    config = NavigationConfig()
    config.line.roi_top_ratio = 0.0
    config.events.confirm_frames = confirm_frames
    config.events.release_frames = 1
    config.target.enabled = False
    return VehicleNavigationPipeline(
        config,
        require_calibration=strict,
        require_metric_perspective=strict,
    )


def test_straight_line_has_stable_zero_geometry() -> None:
    result = pipeline().process(frame_with_line(), frame_id=1, timestamp=1.0).result
    assert result.line.detected
    assert result.line.confidence > 0.9
    assert result.line.center_offset_norm == pytest.approx(0.0, abs=0.02)
    assert result.line.heading_error_deg == pytest.approx(0.0, abs=1.0)
    assert result.navigation.state == NavigationState.TRACKING
    assert result.navigation.command == NavigationCommand.STRAIGHT


def test_offset_sign_uses_positive_left_vehicle_coordinates() -> None:
    left = pipeline().process(frame_with_line(120), frame_id=1, timestamp=1.0).result.line
    right = pipeline().process(frame_with_line(200), frame_id=1, timestamp=1.0).result.line
    assert left.center_offset_norm is not None and left.center_offset_norm > 0.2
    assert right.center_offset_norm is not None and right.center_offset_norm < -0.2


def test_curved_line_reports_heading_and_curvature() -> None:
    line = pipeline().process(frame_with_line(curved=True), frame_id=1, timestamp=1.0).result.line
    assert line.detected
    assert line.heading_error_deg is not None and abs(line.heading_error_deg) > 1.0
    assert line.curvature_norm is not None and abs(line.curvature_norm) > 0.05
    assert line.curvature_per_m is None


def test_robust_fit_limits_single_sample_outlier() -> None:
    navigation = pipeline()
    detector = navigation.line_detector
    forward = np.linspace(0.0, 1.0, 20)
    lateral = 0.15 * forward + 0.05
    lateral[10] = -0.95
    coefficients, residual, inlier_ratio = detector._robust_fit(forward, lateral)
    assert np.polyval(coefficients, 0.5) == pytest.approx(0.125, abs=0.025)
    assert residual < 0.02
    assert inlier_ratio >= 0.9


def test_abrupt_lane_jump_is_blocked_until_confirmed() -> None:
    navigation = pipeline()
    first = navigation.process(frame_with_line(160), frame_id=1, timestamp=1.0).result
    jumped = navigation.process(frame_with_line(250), frame_id=2, timestamp=1.02).result
    confirmed = navigation.process(frame_with_line(250), frame_id=3, timestamp=1.04).result
    assert first.line.temporally_stable and first.control_allowed
    assert jumped.line.detected and not jumped.line.temporally_stable
    assert not jumped.control_allowed
    assert confirmed.line.temporally_stable and confirmed.control_allowed


def test_cross_and_stop_line_are_temporally_confirmed() -> None:
    navigation = pipeline(confirm_frames=2)
    navigation.set_route(["left"])
    first = navigation.process(frame_with_line(cross=True), frame_id=1, timestamp=1.0).result
    second = navigation.process(frame_with_line(cross=True), frame_id=2, timestamp=2.0).result
    assert first.events.intersection == "none"
    assert not first.events.stop_line
    assert second.events.intersection == "cross"
    assert set(second.events.available_directions) == {"left", "straight", "right"}
    assert second.events.stop_line
    assert second.navigation.command == NavigationCommand.STOP
    assert second.navigation.route_request == "left"


def test_strict_safety_gate_requires_calibration_and_metric_perspective() -> None:
    result = pipeline(strict=True).process(frame_with_line(), frame_id=1, timestamp=1.0).result
    assert result.line.detected
    assert not result.calibration_valid
    assert not result.perspective_valid
    assert not result.control_allowed


def test_route_decision_separates_available_paths_from_requested_turn() -> None:
    machine = NavigationStateMachine(NavigationConfig().recovery)
    machine.set_route(["right"])
    line = LineEstimate(detected=True, confidence=1.0, center_offset_norm=0.0)
    events = RoadEvents(intersection="cross", available_directions=("left", "straight", "right"))
    decision, _ = machine.update(line, events, now=1.0)
    assert decision.command == NavigationCommand.RIGHT
    assert decision.reason == "route_plan"
    assert machine.route_status()["pending"] == []
    with pytest.raises(ValueError):
        machine.set_route(["reverse"])


def test_lost_line_search_times_out_and_recovers_when_reacquired() -> None:
    config = NavigationConfig().recovery
    config.lost_after_frames = 2
    config.recovery_confirm_frames = 2
    config.search_timeout_seconds = 1.0
    machine = NavigationStateMachine(config)
    visible = LineEstimate(detected=True, confidence=1.0, center_offset_norm=0.2)
    missing = LineEstimate()
    machine.update(visible, RoadEvents(), now=0.0)
    machine.update(missing, RoadEvents(), now=0.1)
    searching, recovery = machine.update(missing, RoadEvents(), now=0.2)
    assert searching.state == NavigationState.LOST_SEARCH
    assert searching.command == NavigationCommand.SEARCH
    assert recovery.search_direction == "left"
    confirming, _ = machine.update(visible, RoadEvents(), now=0.3)
    restored, _ = machine.update(visible, RoadEvents(), now=0.4)
    assert confirming.state == NavigationState.RECOVERY
    assert restored.state == NavigationState.TRACKING


def test_debug_frame_combines_camera_bird_view_and_metrics() -> None:
    output = pipeline().process(frame_with_line(), frame_id=1, timestamp=1.0)
    assert output.debug_frame.dtype == np.uint8
    assert output.debug_frame.shape == (570, 1280, 3)
    payload = output.result.to_dict()
    assert payload["schema_version"] == 1
    assert {"line", "events", "navigation", "target", "recovery"} <= set(payload)


def test_slow_semantic_target_detection_does_not_block_line_geometry() -> None:
    navigation = pipeline()
    navigation.config.target.enabled = True

    class SlowTargetDetector:
        def detect(self, frame, frame_id, timestamp):
            time.sleep(0.12)
            return TargetEstimate(detected=True, target_id="marker:1", category="aruco", confidence=1.0)

    navigation.target_detector = SlowTargetDetector()
    started = time.perf_counter()
    first = navigation.process(frame_with_line(), frame_id=1, timestamp=1.0)
    elapsed = time.perf_counter() - started
    assert first.result.line.detected
    assert elapsed < 0.10
    deadline = time.monotonic() + 1.0
    while navigation._target_thread is not None and navigation._target_thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)
    second = navigation.process(frame_with_line(), frame_id=2, timestamp=2.0)
    assert second.result.target.detected
    assert second.result.target.target_id == "marker:1"
    navigation.close()
