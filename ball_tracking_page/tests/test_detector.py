from __future__ import annotations

from types import SimpleNamespace

import numpy as np

import ball_tracking_page.core.detector as detector_module
from ball_tracking_page.core.detector import AdaptiveBallDetector, AdaptiveBallDetectorConfig, detector_config_for_mode
from ball_tracking_page.core.models import CircleRefinement


class FakeBoxes:
    def __init__(self, boxes: list[list[float]]) -> None:
        self.xyxy = np.asarray(boxes, dtype=np.float32)
        self.conf = np.full(len(boxes), 0.9, dtype=np.float32)
        self.cls = np.zeros(len(boxes), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.xyxy)


class FakeModel:
    def __init__(self, frames: list[list[list[float]]]) -> None:
        self.frames = iter(frames)

    def predict(self, **_: object) -> list[SimpleNamespace]:
        return [SimpleNamespace(boxes=FakeBoxes(next(self.frames)))]


def successful_refiner(_: np.ndarray, box: tuple[float, float, float, float], __: object) -> CircleRefinement:
    return CircleRefinement(True, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), 20, 0.9, 0.3, 40, 50, "ok")


def test_stable_target_refines_on_interval_and_reuses_between() -> None:
    box = [[10, 10, 50, 50]]
    calls = 0

    def refiner(frame, current_box, config):
        nonlocal calls
        calls += 1
        return successful_refiner(frame, current_box, config)

    detector = AdaptiveBallDetector(AdaptiveBallDetectorConfig(refine_interval=3, detection_interval=1), model=FakeModel([box, box, box, box]), circle_refiner=refiner)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    results = [detector.detect(image) for _ in range(4)]
    assert calls == 2
    assert [(item.refined_count, item.reused_count) for item in results] == [(1, 0), (0, 1), (0, 1), (1, 0)]


def test_motion_and_low_iou_force_refinement() -> None:
    detector = AdaptiveBallDetector(AdaptiveBallDetectorConfig(refine_interval=10, max_center_shift_ratio=0.1, detection_interval=1),
                                    model=FakeModel([[[10, 10, 50, 50]], [[30, 10, 70, 50]], [[80, 10, 120, 50]]]),
                                    circle_refiner=successful_refiner)
    image = np.zeros((140, 140, 3), dtype=np.uint8)
    assert [detector.detect(image).refined_count for _ in range(3)] == [1, 1, 1]


def test_failed_refinement_is_not_reused() -> None:
    calls = 0

    def failed_refiner(frame, box, config):
        nonlocal calls
        calls += 1
        return CircleRefinement(False, (0, 0), 0, 0, None, 0, 0, "failed")

    detector = AdaptiveBallDetector(AdaptiveBallDetectorConfig(detection_interval=1), model=FakeModel([[[10, 10, 50, 50]], [[10, 10, 50, 50]]]), circle_refiner=failed_refiner)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    first, second = detector.detect(image), detector.detect(image)
    assert calls == 2
    assert first.balls[0].source == second.balls[0].source == "yolo_box"


def test_cache_expires_after_configured_missed_frames() -> None:
    calls = 0

    def refiner(frame, box, config):
        nonlocal calls
        calls += 1
        return successful_refiner(frame, box, config)

    detector = AdaptiveBallDetector(AdaptiveBallDetectorConfig(cache_max_missed_frames=2, detection_interval=1),
                                    model=FakeModel([[[10, 10, 50, 50]], [], [], [], [[10, 10, 50, 50]]]),
                                    circle_refiner=refiner)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    results = [detector.detect(image) for _ in range(5)]
    assert [result.count for result in results] == [1, 0, 0, 0, 1]
    assert calls == 2


def test_cached_circle_tracks_box_translation_and_scale() -> None:
    detector = AdaptiveBallDetector(AdaptiveBallDetectorConfig(refine_interval=10, association_iou=0.0, detection_interval=1,
                                                                association_center_distance_ratio=10,
                                                                association_scale_change_ratio=10,
                                                                max_center_shift_ratio=10, max_scale_change_ratio=10),
                                    model=FakeModel([[[10, 10, 50, 50]], [[20, 20, 100, 100]]]), circle_refiner=successful_refiner)
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    first, second = detector.detect(image), detector.detect(image)
    assert first.balls[0].center_px == (30, 30)
    assert second.balls[0].source == "cached_ransac"
    assert second.balls[0].center_px == (60, 60)
    assert second.balls[0].radius_px == 40


def test_prediction_associates_a_low_iou_moving_target() -> None:
    detector = AdaptiveBallDetector(
        AdaptiveBallDetectorConfig(refine_interval=10, association_iou=0.0, detection_interval=1,
                                   association_center_distance_ratio=1.0, association_scale_change_ratio=1.0,
                                   max_center_shift_ratio=10, max_scale_change_ratio=10),
        model=FakeModel([[[10, 10, 50, 50]], [[30, 10, 70, 50]], [[70, 10, 110, 50]]]),
        circle_refiner=successful_refiner,
    )
    image = np.zeros((140, 140, 3), dtype=np.uint8)
    first, second, third = (detector.detect(image) for _ in range(3))
    assert first.refined_count == 1
    assert second.reused_count == 1
    assert third.reused_count == 1
    assert third.associated_count == 1


def test_ambiguous_multi_ball_association_forces_refinement() -> None:
    detector = AdaptiveBallDetector(
        AdaptiveBallDetectorConfig(refine_interval=10, association_iou=0.0, detection_interval=1,
                                   association_center_distance_ratio=1.0, association_scale_change_ratio=1.0,
                                   association_ambiguity_margin=0.15,
                                   max_center_shift_ratio=10, max_scale_change_ratio=10),
        model=FakeModel([[[10, 10, 50, 50], [70, 10, 110, 50]], [[40, 10, 80, 50]]]),
        circle_refiner=successful_refiner,
    )
    image = np.zeros((140, 140, 3), dtype=np.uint8)
    detector.detect(image)
    result = detector.detect(image)
    assert result.ambiguous_count == 1
    assert result.refined_count == 1
    assert result.reused_count == 0
    assert result.balls[0].track_id is None
    assert not result.balls[0].geometry_valid
    assert not result.tracking_valid


def test_mode_presets_select_refinement_cost_and_lifetime() -> None:
    performance = detector_config_for_mode("performance")
    balanced = detector_config_for_mode("balanced")
    precision = detector_config_for_mode("precision")
    assert (performance.refine_interval, performance.circle.ransac_iterations, performance.cache_max_missed_frames) == (15, 75, 4)
    assert (balanced.refine_interval, balanced.circle.ransac_iterations, balanced.cache_max_missed_frames) == (8, 150, 3)
    assert (precision.refine_interval, precision.circle.ransac_iterations, precision.cache_max_missed_frames) == (3, 500, 2)


def _textured_frame(shift_x: int = 0) -> np.ndarray:
    image = np.zeros((100, 140, 3), dtype=np.uint8)
    for x, y in ((25, 25), (35, 25), (45, 25), (25, 35), (35, 35), (45, 35), (30, 45), (40, 45)):
        image[y:y + 3, x + shift_x:x + shift_x + 3] = 255
    return image


def test_default_interval_alternates_detect_track_detect() -> None:
    detector = AdaptiveBallDetector(
        AdaptiveBallDetectorConfig(track_min_points=3),
        model=FakeModel([[[15, 15, 60, 60]], [[19, 15, 64, 60]]]),
        circle_refiner=successful_refiner,
    )
    results = [detector.detect(_textured_frame(shift)) for shift in (0, 4, 4)]
    assert [result.frame_source for result in results] == ["detected", "tracked", "detected"]
    assert results[1].balls[0].source == "tracked"
    assert abs(results[1].balls[0].center_px[0] - results[0].balls[0].center_px[0] - 4) < 0.5


def test_missing_flow_features_requests_early_correction() -> None:
    detector = AdaptiveBallDetector(
        AdaptiveBallDetectorConfig(), model=FakeModel([[[10, 10, 50, 50]], [[10, 10, 50, 50]]]),
        circle_refiner=successful_refiner,
    )
    blank = np.zeros((80, 80, 3), dtype=np.uint8)
    first, second, third = detector.detect(blank), detector.detect(blank), detector.detect(blank)
    assert first.frame_source == "detected"
    assert second.frame_source == "tracked" and second.correction_requested
    assert second.correction_reason == "too_few_points"
    assert third.frame_source == "detected"


def test_n1_remains_every_frame_yolo() -> None:
    detector = AdaptiveBallDetector(
        AdaptiveBallDetectorConfig(detection_interval=1),
        model=FakeModel([[[10, 10, 50, 50]]] * 3), circle_refiner=successful_refiner,
    )
    blank = np.zeros((80, 80, 3), dtype=np.uint8)
    assert [detector.detect(blank).frame_source for _ in range(3)] == ["detected"] * 3


def test_multiple_balls_share_one_forward_and_backward_lk_call(monkeypatch) -> None:
    calls = 0

    def fake_lk(previous, current, points, _next):
        nonlocal calls
        calls += 1
        delta = np.array([[[2.0, 0.0]]], dtype=np.float32)
        moved = points + delta if calls == 1 else points - delta
        return moved, np.ones((len(points), 1), dtype=np.uint8), np.zeros((len(points), 1), dtype=np.float32)

    monkeypatch.setattr(detector_module.cv2, "calcOpticalFlowPyrLK", fake_lk)
    first = _textured_frame()
    first[:, 60:120] = first[:, :60]
    detector = AdaptiveBallDetector(
        AdaptiveBallDetectorConfig(track_min_points=3),
        model=FakeModel([[[15, 15, 60, 60], [75, 15, 120, 60]]]), circle_refiner=successful_refiner,
    )
    detector.detect(first)
    result = detector.detect(first)
    assert calls == 2
    assert result.frame_source == "tracked" and result.count == 2
    assert all(abs(ball.center_px[0] - expected - 4) < 0.01
               for ball, expected in zip(result.balls, (37.5, 97.5)))


def test_track_id_is_stable_and_requires_confirmation() -> None:
    detector = AdaptiveBallDetector(
        AdaptiveBallDetectorConfig(detection_interval=1, min_confirmed_hits=2),
        model=FakeModel([[[10, 10, 50, 50]], [[12, 10, 52, 50]], [[14, 10, 54, 50]]]),
        circle_refiner=successful_refiner,
    )
    image = np.zeros((80, 100, 3), np.uint8)
    results = [detector.detect(image, timestamp=value) for value in (1.0, 1.02, 1.04)]
    assert [result.balls[0].track_id for result in results] == [1, 1, 1]
    assert [result.balls[0].track_state for result in results] == ["tentative", "confirmed", "confirmed"]
    assert [result.tracking_valid for result in results] == [False, True, True]
    assert results[-1].timestamp == 1.04
    assert results[-1].balls[0].velocity_px_per_frame[0] > 0


def test_failed_circle_is_never_control_valid() -> None:
    def failed_refiner(frame, box, config):
        return CircleRefinement(False, (30, 30), 20, 0.1, 3.0, 4, 20, "failed")

    detector = AdaptiveBallDetector(
        AdaptiveBallDetectorConfig(detection_interval=1, min_confirmed_hits=1),
        model=FakeModel([[[10, 10, 50, 50]], [[10, 10, 50, 50]]]),
        circle_refiner=failed_refiner,
    )
    image = np.zeros((80, 80, 3), np.uint8)
    first, second = detector.detect(image), detector.detect(image)
    assert first.balls[0].track_id == second.balls[0].track_id
    assert not first.balls[0].geometry_valid
    assert not first.tracking_valid and not second.tracking_valid


def test_cached_circle_translation_accumulates_without_coordinate_drift() -> None:
    detector = AdaptiveBallDetector(
        AdaptiveBallDetectorConfig(
            detection_interval=1,
            refine_interval=20,
            max_center_shift_ratio=10,
            association_center_distance_ratio=10,
        ),
        model=FakeModel([[[10, 10, 50, 50]], [[20, 10, 60, 50]], [[30, 10, 70, 50]]]),
        circle_refiner=successful_refiner,
    )
    image = np.zeros((100, 100, 3), np.uint8)
    results = [detector.detect(image) for _ in range(3)]
    assert [result.balls[0].center_px for result in results] == [(30.0, 30.0), (40.0, 30.0), (50.0, 30.0)]
    assert results[1].balls[0].source == results[2].balls[0].source == "cached_ransac"


def test_confirmed_id_survives_a_short_detector_miss() -> None:
    detector = AdaptiveBallDetector(
        AdaptiveBallDetectorConfig(detection_interval=1, cache_max_missed_frames=2),
        model=FakeModel([[[10, 10, 50, 50]], [[10, 10, 50, 50]], [], [[10, 10, 50, 50]]]),
        circle_refiner=successful_refiner,
    )
    image = np.zeros((80, 80, 3), np.uint8)
    first, second, missing, recovered = (detector.detect(image) for _ in range(4))
    assert first.balls[0].track_id == second.balls[0].track_id == recovered.balls[0].track_id
    assert missing.count == 0 and not missing.tracking_valid
    assert recovered.balls[0].track_state == "confirmed"
