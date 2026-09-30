from __future__ import annotations

from main_page.synthetic_demo import build_synthetic_demo_scene


def test_synthetic_demo_scene_is_reproducible_and_marked_demo() -> None:
    first = build_synthetic_demo_scene()
    second = build_synthetic_demo_scene()

    assert first == second
    assert first["label"] == "DEMO / SYNTHETIC"
    assert first["workflow"] == "target recognition"
    assert first["resolution"] == {"width": 640, "height": 360}
    assert first["hardware_enabled"] is False


def test_synthetic_demo_scene_describes_no_hardware_outputs() -> None:
    scene = build_synthetic_demo_scene()

    assert scene["safety"] == {
        "camera": "synthetic frame only",
        "serial": "disabled",
        "gimbal": "disabled",
        "laser": "disabled",
    }
    assert [item["name"] for item in scene["objects"]] == [
        "green-calibration-board",
        "blue-target",
        "amber-obstacle",
    ]
