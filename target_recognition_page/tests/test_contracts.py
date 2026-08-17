from __future__ import annotations

import numpy as np
import pytest

from recognition_core import (
    BaseRecognizer,
    BoundingBox,
    Point2D,
    PoseEstimate,
    RecognitionContext,
    RecognitionEngine,
    TargetObservation,
)


def observation(context: RecognitionContext, recognizer: str = "ok") -> TargetObservation:
    bbox = BoundingBox(10, 20, 40, 60)
    return TargetObservation(
        category="shape.rectangle", center=bbox.center, bbox=bbox, confidence=0.8,
        pose=None, distance_m=None, timestamp=context.timestamp, recognizer=recognizer,
    )


class GoodRecognizer(BaseRecognizer):
    name = "ok"

    def recognize(self, frame, context):
        return [observation(context)]


class BadRecognizer(BaseRecognizer):
    name = "bad"

    def recognize(self, frame, context):
        raise RuntimeError("backend failed")


def test_contract_serialization_and_validation():
    pose = PoseEstimate((0.1, 0.2, 0.5), (0, 0, 0, 1), (0, 0, 0), 0.4)
    bbox = BoundingBox(1, 2, 11, 22)
    target = TargetObservation("aruco", bbox.center, bbox, 1.0, pose, pose.distance_m, 123.4, "fiducial")
    payload = target.to_dict()
    assert payload["center"] == {"x": 6.0, "y": 12.0, "unit": "pixel"}
    assert payload["pose"]["coordinate_frame"] == "camera"
    assert payload["distance_m"] == pytest.approx(np.sqrt(0.3), rel=1e-5)
    with pytest.raises(ValueError):
        BoundingBox(1, 1, 1, 2)
    with pytest.raises(ValueError):
        TargetObservation("x", Point2D(1, 1), bbox, 1.2, None, None, 1, "test")


def test_engine_isolates_failures_and_assigns_stable_track_id():
    engine = RecognitionEngine()
    engine.register(GoodRecognizer())
    engine.register(BadRecognizer())
    frame = np.zeros((80, 100, 3), np.uint8)
    first = engine.process(frame, RecognitionContext(1, 100.0, 10.0))
    second = engine.process(frame, RecognitionContext(2, 100.1, 10.1))
    assert len(first.targets) == 1
    assert first.targets[0].target_id == second.targets[0].target_id
    assert engine.status()["bad"]["last_error"] == "backend failed"
    assert engine.status()["ok"]["failed_frames"] == 0


def test_engine_marks_and_decays_interval_cached_observations():
    engine = RecognitionEngine(cache_confidence_decay=0.9)
    engine.register(GoodRecognizer(), interval=3)
    frame = np.zeros((80, 100, 3), np.uint8)
    fresh = engine.process(frame, RecognitionContext(1, 100.0, 10.0)).targets[0]
    cached = engine.process(frame, RecognitionContext(2, 100.1, 10.1)).targets[0]
    assert cached.target_id == fresh.target_id
    assert cached.attributes["cached"] is True
    assert cached.attributes["age_frames"] == 1
    assert cached.confidence == pytest.approx(fresh.confidence * 0.9)
