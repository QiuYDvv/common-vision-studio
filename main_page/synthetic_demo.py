"""Deterministic no-hardware scene for the safe demo."""

from __future__ import annotations

from typing import Any


def build_synthetic_demo_scene() -> dict[str, Any]:
    """Return a fixed scene that describes one demo vision workflow."""

    return {
        "label": "DEMO / SYNTHETIC",
        "workflow": "target recognition",
        "title": "Synthetic target recognition scene",
        "resolution": {"width": 640, "height": 360},
        "hardware_enabled": False,
        "safety": {
            "camera": "synthetic frame only",
            "serial": "disabled",
            "gimbal": "disabled",
            "laser": "disabled",
        },
        "objects": [
            {
                "name": "green-calibration-board",
                "shape": "rectangle",
                "bbox": [64, 72, 220, 156],
                "confidence": 1.0,
            },
            {
                "name": "blue-target",
                "shape": "circle",
                "center": [410, 168],
                "radius": 42,
                "confidence": 1.0,
            },
            {
                "name": "amber-obstacle",
                "shape": "triangle",
                "points": [[500, 260], [560, 260], [530, 202]],
                "confidence": 1.0,
            },
        ],
    }
