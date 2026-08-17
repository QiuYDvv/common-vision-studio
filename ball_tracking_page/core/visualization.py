"""OpenCV display rendering for adaptive detection results."""

from __future__ import annotations

import cv2
import numpy as np

from .models import AdaptiveFrameDetection


def draw_detections(frame: np.ndarray, detection: AdaptiveFrameDetection, *, fps: float | None = None) -> np.ndarray:
    output = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
    for index, ball in enumerate(detection.balls, start=1):
        x1, y1, x2, y2 = (int(round(value)) for value in ball.box_xyxy)
        center = tuple(int(round(value)) for value in ball.center_px)
        radius = max(1, int(round(ball.radius_px)))
        if ball.source == "yolo_box":
            color, label_source = (0, 215, 255), "box"
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        else:
            color, label_source = ((0, 210, 0), "fit") if ball.source == "ransac" else ((255, 180, 0), "cache")
            cv2.circle(output, center, radius, color, 2, cv2.LINE_AA)
        cv2.drawMarker(output, center, (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
        track_id = getattr(ball, "track_id", None)
        identity = f"T{track_id}" if track_id is not None else f"#{index}"
        state = "C" if getattr(ball, "track_state", "confirmed") == "confirmed" else "T"
        measure_confidence = float(getattr(ball, "measurement_confidence", ball.confidence))
        cv2.putText(
            output,
            f"{identity}/{state} det={ball.confidence:.2f} measure={measure_confidence:.2f} {label_source}",
            (x1, max(18, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            color,
            1,
            cv2.LINE_AA,
        )
    status = (f"Balls: {detection.count}  infer: {detection.inference_ms:.1f} ms  refine: {detection.refinement_ms:.1f} ms  "
              f"fit/reuse: {detection.refined_count}/{detection.reused_count}  "
              f"confirmed: {getattr(detection, 'confirmed_count', 0)}  "
              f"valid: {int(bool(getattr(detection, 'tracking_valid', False)))}")
    if fps is not None:
        status += f"  FPS: {fps:.1f}"
    cv2.rectangle(output, (0, 0), (min(output.shape[1], 900), 34), (0, 0, 0), -1)
    cv2.putText(output, status, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return output
