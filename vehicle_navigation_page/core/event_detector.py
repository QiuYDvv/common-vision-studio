"""在鸟瞰二值图中检测路口分支和停止线。"""

from __future__ import annotations

import cv2
import numpy as np

from .config import EventDetectorConfig, PerspectiveConfig
from .contracts import LineEstimate, RoadEvents


class RoadEventDetector:
    def __init__(self, config: EventDetectorConfig, perspective: PerspectiveConfig) -> None:
        self.config = config
        self.perspective = perspective
        self._intersection_candidate = "none"
        self._intersection_count = 0
        self._intersection_release = 0
        self._confirmed_intersection = "none"
        self._stop_count = 0
        self._stop_release = 0
        self._confirmed_stop = False

    def reset(self) -> None:
        self._intersection_candidate = "none"
        self._intersection_count = self._intersection_release = 0
        self._confirmed_intersection = "none"
        self._stop_count = self._stop_release = 0
        self._confirmed_stop = False

    def _confirm_intersection(self, candidate: str) -> str:
        if candidate != "none":
            self._intersection_release = 0
            if candidate == self._intersection_candidate:
                self._intersection_count += 1
            else:
                self._intersection_candidate = candidate
                self._intersection_count = 1
            if self._intersection_count >= self.config.confirm_frames:
                self._confirmed_intersection = candidate
        else:
            self._intersection_count = 0
            self._intersection_candidate = "none"
            self._intersection_release += 1
            if self._intersection_release >= self.config.release_frames:
                self._confirmed_intersection = "none"
        return self._confirmed_intersection

    def _confirm_stop(self, candidate: bool) -> bool:
        if candidate:
            self._stop_count += 1
            self._stop_release = 0
            if self._stop_count >= self.config.confirm_frames:
                self._confirmed_stop = True
        else:
            self._stop_count = 0
            self._stop_release += 1
            if self._stop_release >= self.config.release_frames:
                self._confirmed_stop = False
        return self._confirmed_stop

    @staticmethod
    def _path_center(line: LineEstimate, y: float, width: int) -> float:
        if not line.path_points:
            return width / 2.0
        return min(line.path_points, key=lambda point: abs(point[1] - y))[0]

    def detect(self, mask: np.ndarray, line: LineEstimate) -> RoadEvents:
        height, width = mask.shape
        kernel_width = max(11, round(width * 0.20))
        horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, kernel_width), np.uint8))
        contours, _ = cv2.findContours(horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[tuple[float, int, int, int, int]] = []
        for contour in contours:
            x, y, item_width, item_height = cv2.boundingRect(contour)
            width_ratio = item_width / max(1, width)
            if width_ratio >= min(self.config.branch_width_ratio, self.config.stop_line_width_ratio):
                center_y = y + item_height / 2.0
                if height * 0.07 <= center_y <= height * 0.92:
                    candidates.append((width_ratio, x, y, item_width, item_height))

        if not candidates:
            self._confirm_intersection("none")
            self._confirm_stop(False)
            return RoadEvents(intersection=self._confirmed_intersection, stop_line=self._confirmed_stop)

        width_ratio, x, y, item_width, item_height = max(candidates, key=lambda item: (item[2], item[0]))
        center_y = y + item_height / 2.0
        center_x = self._path_center(line, center_y, width)
        band = mask[max(0, y - 2):min(height, y + item_height + 3)]
        xs = np.flatnonzero(np.any(band > 0, axis=0))
        left = bool(len(xs) and xs.min() < center_x - width * 0.16)
        right = bool(len(xs) and xs.max() > center_x + width * 0.16)
        ahead = mask[max(0, round(center_y - height * 0.24)):max(1, round(center_y - height * 0.04))]
        corridor_left = max(0, round(center_x - width * 0.10))
        corridor_right = min(width, round(center_x + width * 0.10))
        straight = bool(ahead.size and np.count_nonzero(ahead[:, corridor_left:corridor_right]) >= max(3, ahead.shape[0]))

        if left and right and straight:
            raw_intersection = "cross"
        elif left and right:
            raw_intersection = "t"
        elif left and straight:
            raw_intersection = "left"
        elif right and straight:
            raw_intersection = "right"
        elif left or right:
            raw_intersection = "fork"
        else:
            raw_intersection = "none"
        directions = tuple(name for name, present in (("left", left), ("straight", straight), ("right", right)) if present)
        intersection = self._confirm_intersection(raw_intersection)

        thickness_ratio = item_height / max(1, height)
        raw_stop = width_ratio >= self.config.stop_line_width_ratio and thickness_ratio >= self.config.stop_line_min_thickness_ratio
        stop = self._confirm_stop(raw_stop)
        distance_norm = float((height - 1 - center_y) / max(1, height - 1))
        distance_m = distance_norm * self.perspective.ground_depth_m if self.perspective.metric_valid else None
        return RoadEvents(
            intersection=intersection,
            intersection_confidence=min(1.0, width_ratio) if intersection != "none" else 0.0,
            available_directions=directions if intersection != "none" else (),
            stop_line=stop,
            stop_line_confidence=min(1.0, width_ratio * 1.2) if stop else 0.0,
            stop_line_distance_norm=distance_norm if stop else None,
            stop_line_distance_m=distance_m if stop else None,
        )
