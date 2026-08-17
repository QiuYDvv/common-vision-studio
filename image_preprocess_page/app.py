"""浏览器图像预处理调试页面。"""

from __future__ import annotations

import base64
import json
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, render_template, request

from camera_capture_page.app import CameraCaptureService
from session_core.events import ResultEvent, config_revision, event_bus
from video_source_page.core.compat import wait_for_frame
from vision_core.preprocess import apply_clahe, apply_gamma, gaussian_background_correct, resolve_roi

ROOT = Path(__file__).resolve().parent
PROFILE_DIR = ROOT / "profiles"
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
PREVIEW_WIDTH = 640
STREAM_FPS = 12
PROFILE_NAME = re.compile(r"[\w-]{1,40}", re.UNICODE)
SAMPLE_NAMES = ("gradient", "shadow", "highlight")


@dataclass
class PreprocessSettings:
    roi_enabled: bool = False
    roi_x: int = 0
    roi_y: int = 0
    roi_width: int = 0
    roi_height: int = 0
    background_enabled: bool = False
    background_sigma: float = 21.0
    background_offset: float = 0.0
    gamma_enabled: bool = False
    gamma: float = 1.0
    clahe_enabled: bool = False
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"} if isinstance(value, str) else bool(value)


def _preview(image: np.ndarray, max_width: int = PREVIEW_WIDTH) -> np.ndarray:
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    scale = max_width / width
    return cv2.resize(image, (max_width, max(1, int(height * scale))), cv2.INTER_AREA)

def _data_url(image: np.ndarray, extension: str = ".jpg") -> str:
    params = [cv2.IMWRITE_JPEG_QUALITY, 82] if extension == ".jpg" else []
    ok, encoded = cv2.imencode(extension, image, params)
    if not ok:
        raise RuntimeError("图像编码失败")
    mime = "image/jpeg" if extension == ".jpg" else "image/png"
    return f"data:{mime};base64,{base64.b64encode(encoded.tobytes()).decode('ascii')}"


def _to_bgr(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("图像为空")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR) if image.shape[2] == 4 else image


def make_sample(name: str) -> np.ndarray:
    """Create deterministic scenes that expose common illumination problems."""
    if name not in SAMPLE_NAMES:
        raise ValueError("样例不存在")
    height, width = 360, 640
    x, y = np.linspace(0, 1, width, dtype=np.float32)[None, :], np.linspace(0, 1, height, dtype=np.float32)[:, None]
    if name == "gradient":
        illumination = 35 + 170 * (0.15 + 0.85 * x)
        base = np.broadcast_to(illumination, (height, width)).copy()
    elif name == "shadow":
        illumination = 55 + 150 * (0.2 + 0.8 * x) * (0.35 + 0.65 * y)
        base = illumination
    else:
        distance = np.sqrt((x - 0.68) ** 2 + (y - 0.32) ** 2)
        hotspot = np.clip(1.0 - distance * 1.5, 0, 1)
        base = 38 + 105 * (0.7 + hotspot)

    image = np.dstack([np.clip(base * factor, 0, 255) for factor in (0.88, 1.0, 1.08)]).astype(np.uint8)
    cv2.rectangle(image, (76, 85), (264, 265), (42, 135, 205), -1)
    cv2.circle(image, (475, 205), 72, (58, 190, 112), -1)
    cv2.line(image, (310, 70), (585, 300), (230, 215, 75), 8)
    cv2.putText(image, "VISION", (205, 325), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (235, 235, 235), 2, cv2.LINE_AA)
    return image


class ImagePreprocessService:
    def __init__(
        self,
        camera_service: CameraCaptureService | None = None,
        profile_dir: Path = PROFILE_DIR,
    ) -> None:
        self.camera_service = camera_service or CameraCaptureService()
        self.profile_dir = Path(profile_dir)
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self.settings = PreprocessSettings()
        self.source_mode, self.source_name = "sample", "gradient"
        self.source_frame = make_sample(self.source_name)

    @property
    def settings_dict(self) -> dict[str, Any]:
        return asdict(self.settings)

    def _profile_path(self, name: str, message: str = "配置名称无效") -> Path:
        if not PROFILE_NAME.fullmatch(name):
            raise ValueError(message)
        return self.profile_dir / f"{name}.json"

    def update_settings(self, data: dict[str, Any]) -> dict[str, Any]:
        def number(name: str, cast: type[int] | type[float], minimum: float, maximum: float | None = None) -> int | float:
            value = cast(data.get(name, getattr(self.settings, name)))
            if not np.isfinite(float(value)) or value < minimum or (maximum is not None and value > maximum):
                raise ValueError(f"{name} 参数无效")
            return value

        limits = {
            "roi_x": (int, 0, 10000), "roi_y": (int, 0, 10000),
            "roi_width": (int, 0, 10000), "roi_height": (int, 0, 10000),
            "background_sigma": (float, 0.5, 200.0), "background_offset": (float, -100.0, 100.0),
            "gamma": (float, 0.1, 4.0), "clahe_clip_limit": (float, 0.1, 40.0), "clahe_grid_size": (int, 2, 32),
        }
        values = {name: cast(number(name, cast, low, high)) for name, (cast, low, high) in limits.items()}
        self.settings = PreprocessSettings(
            roi_enabled=_as_bool(data.get("roi_enabled"), self.settings.roi_enabled),
            background_enabled=_as_bool(data.get("background_enabled"), self.settings.background_enabled),
            gamma_enabled=_as_bool(data.get("gamma_enabled"), self.settings.gamma_enabled),
            clahe_enabled=_as_bool(data.get("clahe_enabled"), self.settings.clahe_enabled),
            **values,
        )
        return self.settings_dict

    def select_sample(self, name: str) -> dict[str, Any]:
        return self._select_source("sample", name, make_sample(name))

    def select_camera(self) -> dict[str, Any]:
        return self._select_source("camera", "camera", None)

    def _select_source(self, mode: str, name: str, frame: np.ndarray | None) -> dict[str, Any]:
        self.source_mode, self.source_name, self.source_frame = mode, name, frame
        return self.source_status()

    def upload(self, payload: bytes, filename: str = "upload") -> dict[str, Any]:
        if not payload:
            raise ValueError("上传文件为空")
        if len(payload) > MAX_UPLOAD_BYTES:
            raise ValueError("图片不能超过 12 MB")
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("无法读取图片，请选择 JPG、PNG 或 BMP 文件")
        image = _to_bgr(_preview(image, 1600))
        return self._select_source("upload", Path(filename).name or "upload", image)

    def source_status(self) -> dict[str, Any]:
        frame = self._current_frame(raise_error=False)
        return {"mode": self.source_mode, "name": self.source_name,
                "size": None if frame is None else {"width": int(frame.shape[1]), "height": int(frame.shape[0])}}

    def _current_frame(self, raise_error: bool = True) -> np.ndarray | None:
        if self.source_mode != "camera":
            if self.source_frame is None and raise_error:
                raise RuntimeError("尚未选择图像")
            return None if self.source_frame is None else self.source_frame.copy()
        frame = self.camera_service.latest_frame_copy()
        if frame is None and raise_error:
            raise RuntimeError("摄像头尚未提供有效画面")
        return frame

    def _crop_roi(self, image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        settings = self.settings
        roi = resolve_roi(
            image,
            enabled=settings.roi_enabled,
            x=settings.roi_x,
            y=settings.roi_y,
            width=settings.roi_width,
            height=settings.roi_height,
        )
        return image[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width].copy(), roi.to_dict()

    @staticmethod
    def _roi_overlay(image: np.ndarray, roi: dict[str, Any]) -> np.ndarray:
        preview = image.copy()
        x, y = int(roi["x"]), int(roi["y"])
        width, height = int(roi["width"]), int(roi["height"])
        cv2.rectangle(preview, (x, y), (x + width - 1, y + height - 1), (45, 210, 165), 3)
        cv2.putText(
            preview, f"ROI {width}x{height}", (x + 8, max(24, y + 26)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (45, 210, 165), 2, cv2.LINE_AA,
        )
        return preview

    @staticmethod
    def _replace_luminance(image: np.ndarray, luminance: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = np.clip(luminance, 0, 255).astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _process(self, image: np.ndarray, stages: bool = True) -> dict[str, np.ndarray] | np.ndarray:
        background = self._apply_background(image)
        gamma = self._apply_gamma(background)
        clahe = self._apply_clahe(gamma)
        return {"original": image, "background": background, "gamma": gamma, "clahe": clahe, "output": clahe} if stages else clahe

    def _apply_background(self, image: np.ndarray) -> np.ndarray:
        settings = self.settings
        if not settings.background_enabled:
            return image.copy()
        return gaussian_background_correct(image, settings.background_sigma, settings.background_offset)

    def _apply_gamma(self, image: np.ndarray) -> np.ndarray:
        settings = self.settings
        if not settings.gamma_enabled or abs(settings.gamma - 1.0) <= 1e-6:
            return image.copy()
        return apply_gamma(image, settings.gamma)

    def _apply_clahe(self, image: np.ndarray) -> np.ndarray:
        settings = self.settings
        if not settings.clahe_enabled:
            return image.copy()
        return apply_clahe(image, settings.clahe_clip_limit, settings.clahe_grid_size)

    @staticmethod
    def _stats(
        source: np.ndarray,
        roi: np.ndarray,
        output: np.ndarray,
        elapsed_ms: float,
        roi_info: dict[str, Any],
    ) -> dict[str, Any]:
        def values(image: np.ndarray) -> dict[str, Any]:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            return {"mean": round(float(gray.mean()), 2), "std": round(float(gray.std()), 2),
                    "dark_percent": round(float(np.mean(gray <= 16) * 100), 2),
                    "bright_percent": round(float(np.mean(gray >= 239) * 100), 2),
                    "min": int(gray.min()), "max": int(gray.max())}

        source_height, source_width = source.shape[:2]
        roi_height, roi_width = roi.shape[:2]
        source_pixels = source_width * source_height
        roi_pixels = roi_width * roi_height
        return {
            "width": int(source_width), "height": int(source_height),
            "processing_ms": round(elapsed_ms, 2),
            "source": {"width": int(source_width), "height": int(source_height)},
            "roi": roi_info,
            "processed_pixels": int(roi_pixels),
            "pixel_reduction_percent": round((1 - roi_pixels / max(source_pixels, 1)) * 100, 2),
            "original": values(roi), "output": values(output),
        }

    @staticmethod
    def _histogram(original: np.ndarray, output: np.ndarray) -> np.ndarray:
        canvas = np.full((190, 540, 3), (30, 36, 44), dtype=np.uint8)
        for image, color in ((original, (150, 170, 185)), (output, (70, 210, 150))):
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
            histogram = histogram / max(float(histogram.max()), 1.0) * 150
            points = np.column_stack((np.arange(256) * 2 + 10, 170 - histogram)).astype(np.int32)
            cv2.polylines(canvas, [points], False, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, "Original", (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 170, 185), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Output", (95, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 210, 150), 1, cv2.LINE_AA)
        cv2.line(canvas, (10, 170), (522, 170), (95, 105, 112), 1)
        return canvas

    def process(self) -> dict[str, Any]:
        started = time.perf_counter()
        source = self._current_frame()
        assert source is not None
        source = _to_bgr(source)
        roi, roi_info = self._crop_roi(source)
        stages = self._process(roi)
        assert isinstance(stages, dict)
        elapsed = (time.perf_counter() - started) * 1000
        return {
            "source": self.source_status(),
            "settings": self.settings_dict,
            "images": {
                "source": _data_url(_preview(source)),
                "original": _data_url(_preview(self._roi_overlay(source, roi_info))),
                "roi": _data_url(_preview(roi)),
                **{name: _data_url(_preview(stage)) for name, stage in stages.items() if name != "original"},
            },
            "histogram": _data_url(self._histogram(stages["original"], stages["output"]), ".png"),
            "stats": self._stats(source, roi, stages["output"], elapsed, roi_info),
        }

    def frames(self) -> Iterator[bytes]:
        """Yield a bounded-rate MJPEG stream containing only the final output."""
        next_frame = time.perf_counter()
        last_frame_id = -1
        while self.source_mode == "camera" and self.camera_service.running:
            packet = wait_for_frame(self.camera_service, last_frame_id, timeout=0.25)
            if packet is None:
                continue
            last_frame_id = packet.frame_id
            source = packet.image

            try:
                started = time.perf_counter()
                source = _to_bgr(source)
                roi, roi_info = self._crop_roi(source)
                output = self._process(roi, stages=False)
                assert isinstance(output, np.ndarray)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                preview = _preview(output)
                ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 78])
            except (RuntimeError, ValueError, cv2.error):
                time.sleep(0.05)
                continue
            if not ok:
                time.sleep(0.05)
                continue

            jpeg = encoded.tobytes()
            if event_bus.has_subscribers("result"):
                event_bus.publish(
                    "result",
                    ResultEvent(
                        module="image_preprocess",
                        input_frame_id=packet.frame_id,
                        capture_monotonic_ns=int(packet.received_monotonic * 1_000_000_000),
                        emitted_monotonic_ns=time.monotonic_ns(),
                        emitted_wall_time_ns=time.time_ns(),
                        config_revision=config_revision(self.settings_dict),
                        payload={
                            "frame_id": packet.frame_id,
                            "source_id": packet.source_id,
                            "source_generation": packet.source_generation,
                            "settings": self.settings_dict,
                            "stats": self._stats(source, roi, output, elapsed_ms, roi_info),
                        },
                        processing_ms=elapsed_ms,
                        preview_jpeg=jpeg,
                    ),
                )
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                + jpeg
                + b"\r\n"
            )
            next_frame += 1 / STREAM_FPS
            time.sleep(max(0.0, next_frame - time.perf_counter()))

    def status(self) -> dict[str, Any]:
        camera = self.camera_service.status()
        return {
            "source": self.source_status(),
            "settings": self.settings_dict,
            "camera": {
                "running": camera["running"], "frame_ready": camera["frame_ready"],
                "active_backend": camera["active_backend"], "camera_error": camera["camera_error"],
            },
            "profiles": self.list_profiles(),
        }

    def list_profiles(self) -> list[str]:
        return sorted(path.stem for path in self.profile_dir.glob("*.json") if path.is_file())

    def save_profile(self, name: str) -> dict[str, Any]:
        path = self._profile_path(name, "配置名称只能包含中文、字母、数字、下划线或短横线")
        path.write_text(json.dumps(self.settings_dict, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"name": name, "settings": self.settings_dict}

    def load_profile(self, name: str) -> dict[str, Any]:
        path = self._profile_path(name)
        if not path.is_file():
            raise ValueError("配置不存在")
        settings = json.loads(path.read_text(encoding="utf-8"))
        return self.update_settings(settings)


def create_blueprint(
    service: ImagePreprocessService | None = None,
    camera_service: CameraCaptureService | None = None,
) -> Blueprint:
    service = service or ImagePreprocessService(camera_service)
    page = Blueprint(
        "image_preprocess", __name__, url_prefix="/image-preprocess",
        template_folder="templates", static_folder="static",
    )

    def action(callback: Callable[[], Any], error: int = 400) -> Response:
        try:
            return jsonify(callback())
        except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return jsonify({"error": str(exc)}), error

    def add_api(rule: str, endpoint: str, callback: Callable[[], Any], methods: list[str] | None = None) -> None:
        page.add_url_rule(rule, endpoint, lambda: action(callback), methods=methods)

    def body() -> dict[str, Any]:
        return request.get_json(silent=True) or {}

    page.add_url_rule(
        "/", "index",
        lambda: render_template("image_preprocess/index.html", base_url=page.url_prefix),
    )
    page.add_url_rule("/api/status", "status", lambda: jsonify(service.status()))
    page.add_url_rule("/api/sources", "sources", lambda: jsonify({"samples": list(SAMPLE_NAMES)}))
    add_api("/api/process", "process", service.process)
    page.add_url_rule("/video_feed", "video_feed", lambda: Response(service.frames(), mimetype="multipart/x-mixed-replace; boundary=frame"))
    add_api("/api/settings", "settings", lambda: {"settings": service.update_settings(body())}, ["POST"])
    add_api("/api/source/sample", "sample", lambda: {"source": service.select_sample(body().get("name", "gradient"))}, ["POST"])
    add_api("/api/source/camera", "camera_source", lambda: {"source": service.select_camera()}, ["POST"])

    def upload() -> Response:
        file = request.files.get("file")
        if file is None:
            return jsonify({"error": "请选择图片文件"}), 400
        return action(lambda: {"source": service.upload(file.read(), file.filename or "upload")})

    page.add_url_rule("/api/source/upload", "upload", upload, methods=["POST"])
    add_api("/api/camera/start", "camera_start", lambda: _camera_action(service.camera_service, "start"), ["POST"])
    add_api("/api/camera/stop", "camera_stop", lambda: _camera_action(service.camera_service, "stop"), ["POST"])
    page.add_url_rule("/api/profiles", "profiles", lambda: jsonify({"profiles": service.list_profiles()}))
    add_api("/api/profiles", "save_profile", lambda: service.save_profile(str(body().get("name", "")).strip()), ["POST"])

    def load_profile(name: str) -> Response:
        return action(lambda: {"settings": service.load_profile(name)})

    page.add_url_rule("/api/profiles/<name>", "load_profile", load_profile, methods=["GET"])
    return page


def _camera_action(camera_service: CameraCaptureService, method: str) -> dict[str, Any]:
    acquire = getattr(camera_service, "acquire", None)
    release = getattr(camera_service, "release", None)
    if method == "start" and callable(acquire):
        acquire("image_preprocess")
    elif method == "stop" and callable(release):
        release("image_preprocess")
    else:
        getattr(camera_service, method)()
    return camera_service.status()
