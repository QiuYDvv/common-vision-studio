from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np

from recognition_core import RecognitionContext
from recognition_core.recognizers import (
    CharacterRecognizer,
    ColorRecognizer,
    FiducialRecognizer,
    ModelRegistry,
    QRRecognizer,
    ShapeRecognizer,
    TemplateRecognizer,
    YoloRecognizer,
)


def context(frame_id: int = 1) -> RecognitionContext:
    return RecognitionContext(frame_id, 1000.0 + frame_id, 10.0 + frame_id)


def test_color_blocks_and_sequence():
    frame = np.full((180, 420, 3), 25, np.uint8)
    cv2.rectangle(frame, (30, 40), (120, 140), (0, 0, 255), -1)
    cv2.rectangle(frame, (165, 40), (255, 140), (0, 255, 255), -1)
    cv2.rectangle(frame, (300, 40), (390, 140), (0, 255, 0), -1)
    targets = ColorRecognizer().recognize(frame, context())
    categories = {target.category for target in targets}
    assert {"color.red", "color.yellow", "color.green", "color_sequence"} <= categories
    sequence = next(target for target in targets if target.category == "color_sequence")
    assert sequence.attributes["order"] == ["red", "yellow", "green"]


def test_shape_recognizer_finds_basic_shapes():
    frame = np.full((300, 600, 3), 255, np.uint8)
    cv2.circle(frame, (80, 90), 48, (0, 0, 0), -1)
    cv2.rectangle(frame, (180, 40), (290, 140), (0, 0, 0), -1)
    cv2.fillPoly(frame, [np.asarray([[390, 35], [330, 145], [450, 145]], np.int32)], (0, 0, 0))
    cross = np.asarray([[500, 180], [535, 180], [535, 215], [570, 215], [570, 250], [535, 250], [535, 285], [500, 285], [500, 250], [465, 250], [465, 215], [500, 215]], np.int32)
    cv2.fillPoly(frame, [cross], (0, 0, 0))
    categories = {target.category for target in ShapeRecognizer().recognize(frame, context())}
    assert {"shape.circle", "shape.rectangle", "shape.triangle", "shape.cross"} <= categories


def test_character_recognizer_finds_generated_letter():
    frame = np.full((140, 140, 3), 255, np.uint8)
    cv2.putText(frame, "A", (28, 110), cv2.FONT_HERSHEY_SIMPLEX, 3.1, (0, 0, 0), 6, cv2.LINE_AA)
    targets = CharacterRecognizer().recognize(frame, context())
    assert any(target.category == "character.A" for target in targets)


def test_qr_and_aruco_recognizers():
    qr = cv2.QRCodeEncoder_create().encode("common-vision")
    qr = cv2.resize(qr, (240, 240), interpolation=cv2.INTER_NEAREST)
    qr_frame = cv2.copyMakeBorder(qr, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
    qr_frame = cv2.cvtColor(qr_frame, cv2.COLOR_GRAY2BGR)
    qr_targets = QRRecognizer().recognize(qr_frame, context())
    assert qr_targets and qr_targets[0].attributes["payload"] == "common-vision"

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, 7, 220)
    marker = cv2.copyMakeBorder(marker, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    marker_frame = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    fiducials = FiducialRecognizer().recognize(marker_frame, context())
    assert any(target.category == "aruco" and target.attributes["marker_id"] == 7 for target in fiducials)


def test_template_manifest_and_matching(tmp_path):
    rng = np.random.default_rng(12)
    template = rng.integers(0, 256, (32, 28), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "sample.png"), template)
    (tmp_path / "sample.json").write_text(json.dumps({
        "category": "sample", "image": "sample.png", "threshold": 0.98,
        "scales": [1.0], "max_matches": 1,
    }), encoding="utf-8")
    frame = np.zeros((120, 160), np.uint8)
    frame[45:77, 70:98] = template
    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    recognizer = TemplateRecognizer(tmp_path)
    targets = recognizer.recognize(frame, context())
    assert len(targets) == 1
    assert targets[0].category == "template.sample"
    assert targets[0].center.x == 84


def test_template_matching_supports_bounded_rotation(tmp_path):
    rng = np.random.default_rng(19)
    template = rng.integers(0, 256, (30, 24), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "rotated.png"), template)
    (tmp_path / "rotated.json").write_text(json.dumps({
        "category": "rotated", "image": "rotated.png", "threshold": 0.98,
        "scales": [1.0], "angles_deg": [0, 15], "max_matches": 1,
    }), encoding="utf-8")
    transformed = TemplateRecognizer._rotate(template, 15)
    frame = np.full((120, 160), int(np.median(template)), np.uint8)
    frame[40:40 + transformed.shape[0], 60:60 + transformed.shape[1]] = transformed
    targets = TemplateRecognizer(tmp_path).recognize(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), context())
    assert len(targets) == 1
    assert targets[0].attributes["angle_deg"] == 15


class FakeBoxes:
    xyxy = np.asarray([[10, 20, 60, 80]], np.float32)
    conf = np.asarray([0.91], np.float32)
    cls = np.asarray([1], np.float32)

    def __len__(self):
        return 1


class FakeModel:
    def predict(self, **kwargs):
        return [SimpleNamespace(boxes=FakeBoxes(), names={0: "zero", 1: "widget"})]


def test_yolo_registry_warmup_and_uniform_output(tmp_path):
    model_dir = tmp_path / "generic"
    model_dir.mkdir()
    (model_dir / "manifest.json").write_text(json.dumps({
        "id": "generic", "backend": "cpp", "labels": ["zero", "widget"],
    }), encoding="utf-8")
    registry = ModelRegistry([tmp_path])
    recognizer = YoloRecognizer(registry, loader=lambda spec, threads: FakeModel())
    recognizer.activate("generic")
    targets = recognizer.recognize(np.zeros((100, 100, 3), np.uint8), context())
    assert targets[0].category == "yolo.widget"
    assert targets[0].attributes["model_id"] == "generic"
    assert recognizer.health()["active_model"] == "generic"
