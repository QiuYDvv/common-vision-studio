"""公共视觉功能主页面。"""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from flask import Flask, render_template

from aiming_target_page.app import AimingSettings, AimingTargetService
from aiming_target_page.app import create_blueprint as create_aiming_blueprint
from ball_tracking_page.app import BallTrackingService, TrackingSettings
from ball_tracking_page.app import create_blueprint as create_tracking_blueprint
from camera_calibration_page.app import (
    CalibrationSettings,
    CameraCalibrationService,
    create_blueprint,
)
from camera_capture_page.app import CameraCaptureService, CaptureSettings
from camera_capture_page.app import create_blueprint as create_capture_blueprint
from gimbal_comm import GimbalClient, GimbalCommConfig
from gimbal_comm.mock_transport import MockTransport
from gimbal_control_page.app import GimbalControlService, GimbalControlSettings
from gimbal_control_page.app import create_blueprint as create_gimbal_blueprint
from image_preprocess_page.app import ImagePreprocessService
from image_preprocess_page.app import create_blueprint as create_preprocess_blueprint
from record_replay_page.app import create_blueprint as create_record_replay_blueprint
from record_replay_page.service import RecordReplayService
from target_recognition_page.app import RecognitionSettings, TargetRecognitionService
from target_recognition_page.app import create_blueprint as create_recognition_blueprint
from vehicle_navigation_page.app import VehicleNavigationService
from vehicle_navigation_page.app import (
    create_blueprint as create_vehicle_navigation_blueprint,
)
from video_source_page.app import create_blueprint as create_video_source_blueprint
from video_source_page.core import VideoSourceManager, VideoSourceSettings
from world_measurement_page.app import WorldMeasurementService, WorldMeasurementSettings
from world_measurement_page.app import (
    create_blueprint as create_world_measurement_blueprint,
)

from .console import configure_utf8_stdio
from .paths import RuntimePaths
from .platform import MODULES, PlatformSettings, configure_logging, register_platform
from .runtime import RuntimeSettings, argument_parser
from .synthetic_demo import build_synthetic_demo_scene
from .version import __version__


def create_app(
    service: CameraCalibrationService | None = None,
    capture_service: CameraCaptureService | None = None,
    preprocess_service: ImagePreprocessService | None = None,
    recognition_service: TargetRecognitionService | None = None,
    tracking_service: BallTrackingService | None = None,
    aiming_service: AimingTargetService | None = None,
    gimbal_service: GimbalControlService | None = None,
    vehicle_navigation_service: VehicleNavigationService | None = None,
    world_measurement_service: WorldMeasurementService | None = None,
    video_source_service: VideoSourceManager | None = None,
    record_replay_service: RecordReplayService | None = None,
    platform_settings: PlatformSettings | None = None,
    video_profile_root: Path | None = None,
) -> Flask:
    platform_settings = platform_settings or PlatformSettings.from_env()
    app = Flask(__name__, template_folder="templates", static_folder="static")
    service = service or CameraCalibrationService()
    local_capture_service = capture_service or CameraCaptureService()
    if isinstance(local_capture_service, VideoSourceManager):
        video_source_service = local_capture_service
    else:
        video_source_service = video_source_service or VideoSourceManager(local_capture_service)
    capture_service = video_source_service
    app.extensions["video_source_manager"] = video_source_service
    if preprocess_service is None:
        preprocess_service = ImagePreprocessService(camera_service=capture_service)
    if recognition_service is None:
        recognition_service = TargetRecognitionService(camera_service=capture_service)
    if vehicle_navigation_service is None:
        vehicle_navigation_service = VehicleNavigationService(camera_service=capture_service)
    if world_measurement_service is None:
        world_measurement_service = WorldMeasurementService(camera_service=capture_service)
    if tracking_service is None:
        tracking_service = BallTrackingService(camera_service=capture_service)
    if gimbal_service is None and aiming_service is not None:
        gimbal_service = aiming_service.gimbal_service
    gimbal_service = gimbal_service or GimbalControlService()
    aiming_service = aiming_service or AimingTargetService(
        camera_service=capture_service,
        gimbal_service=gimbal_service,
    )
    record_replay_service = record_replay_service or RecordReplayService(
        calibration_service=service,
        capture_service=capture_service,
        preprocess_service=preprocess_service,
        recognition_service=recognition_service,
        tracking_service=tracking_service,
        aiming_service=aiming_service,
        gimbal_service=gimbal_service,
        navigation_service=vehicle_navigation_service,
        world_measurement_service=world_measurement_service,
    )
    app.register_blueprint(create_blueprint(service))
    app.register_blueprint(create_capture_blueprint(capture_service))
    if video_profile_root is None:
        app.register_blueprint(create_video_source_blueprint(video_source_service))
    else:
        app.register_blueprint(create_video_source_blueprint(video_source_service, video_profile_root))
    app.register_blueprint(create_preprocess_blueprint(preprocess_service))
    app.register_blueprint(create_world_measurement_blueprint(world_measurement_service))
    app.register_blueprint(create_recognition_blueprint(recognition_service))
    app.register_blueprint(create_vehicle_navigation_blueprint(vehicle_navigation_service))
    app.register_blueprint(create_tracking_blueprint(tracking_service))
    app.register_blueprint(create_aiming_blueprint(aiming_service))
    app.register_blueprint(create_gimbal_blueprint(gimbal_service))
    app.register_blueprint(create_record_replay_blueprint(record_replay_service))
    app.extensions["record_replay_service"] = record_replay_service

    services = {
        "camera_calibration": service,
        "camera_capture": capture_service,
        "video_source": video_source_service,
        "image_preprocess": preprocess_service,
        "world_measurement": world_measurement_service,
        "target_recognition": recognition_service,
        "vehicle_navigation": vehicle_navigation_service,
        "ball_tracking": tracking_service,
        "aiming_target": aiming_service,
        "gimbal_control": gimbal_service,
        "record_replay": record_replay_service,
    }
    register_platform(app, platform_settings, services)

    @app.get("/")
    def home() -> str:
        return render_template(
            "home.html",
            modules=MODULES,
            product=platform_settings.public(),
            synthetic_demo_scene=(
                build_synthetic_demo_scene()
                if platform_settings.environment == "demo"
                else None
            ),
        )

    return app


def build_runtime_app(
    settings: RuntimeSettings,
    platform_settings: PlatformSettings | None = None,
) -> Flask:
    """Build the complete application from validated CLI/environment settings."""

    platform_settings = platform_settings or PlatformSettings.from_env()
    if settings.demo and platform_settings.environment != "demo":
        platform_settings = replace(platform_settings, environment="demo")
    paths = RuntimePaths.from_value(settings.data_dir)
    paths.root.mkdir(parents=True, exist_ok=True)
    calibration_settings = CalibrationSettings(
        width=settings.width,
        height=settings.height,
        camera_index=settings.camera_index,
        camera_backend=settings.camera_backend,
        detect_every=settings.detect_every,
    )
    service = CameraCalibrationService(
        settings=calibration_settings,
        capture_dir=paths.calibration_captures,
        output_dir=paths.calibration_outputs,
        synthetic=settings.synthetic,
    )
    local_capture_service = CameraCaptureService(
        CaptureSettings(
            camera_backend=settings.camera_backend,
            camera_index=settings.camera_index,
            width=settings.width,
            height=settings.height,
            fps=settings.camera_fps,
        ),
        capture_dir=paths.camera_captures,
        synthetic=settings.synthetic,
    )
    capture_service = VideoSourceManager(
        local_capture_service,
        VideoSourceSettings(
            kind=settings.video_source_type,
            uri=settings.video_source_uri,
            rtsp_transport=settings.video_rtsp_transport,
            udp_format=settings.video_udp_format,
            file_loop=settings.video_file_loop,
            file_realtime=not settings.video_file_fast,
            open_timeout_seconds=settings.video_open_timeout,
            stall_timeout_seconds=settings.video_stall_timeout,
            max_frame_age_ms=settings.video_max_frame_age_ms,
        ),
        media_root=paths.video_media,
    )
    tracking_values = {
        "mode": settings.tracking_mode,
        "detection_interval": settings.tracking_detection_interval,
        "track_scale": settings.tracking_track_scale,
        "ncnn_backend": settings.tracking_ncnn_backend,
        "ncnn_threads": settings.tracking_ncnn_threads,
        "circle_backend": settings.tracking_circle_backend,
    }
    tracking_values["model_path"] = str(
        paths.path(settings.tracking_model)
        if settings.tracking_model
        else paths.tracking_models / "balls_ncnn_model"
    )
    tracking_service = BallTrackingService(capture_service, TrackingSettings(**tracking_values))
    recognition_service = TargetRecognitionService(
        capture_service,
        RecognitionSettings(camera_calibration_path=str(paths.path("camera_calibration_page/outputs/calibration_result.npz"))),
        template_root=paths.recognition_templates,
        model_roots=[paths.recognition_models, paths.tracking_models],
    )
    preprocess_service = ImagePreprocessService(camera_service=capture_service, profile_dir=paths.preprocess_profiles)
    vehicle_navigation_service = VehicleNavigationService(capture_service)
    world_measurement_service = WorldMeasurementService(
        capture_service,
        WorldMeasurementSettings(
            camera_calibration_path=str(paths.path(settings.world_calibration)),
            profile_path=str(paths.path(settings.world_profile)),
        ),
    )
    if settings.demo:
        gimbal_client = GimbalClient(
            GimbalCommConfig(
                port=settings.gimbal_port,
                baudrate=settings.gimbal_baudrate,
                heartbeat_period_seconds=settings.gimbal_heartbeat,
                link_timeout_seconds=settings.gimbal_link_timeout,
            ),
            transport=MockTransport(),
        )
    else:
        gimbal_client = None
    aiming_service = AimingTargetService(
        capture_service,
        AimingSettings(
            camera_calibration_path=str(paths.path(settings.aiming_calibration)),
            laser_reference_path=str(paths.path(settings.aiming_laser_reference)),
            require_calibration=settings.aiming_require_calibration,
        ),
        gimbal_service=GimbalControlService(
            client=gimbal_client,
            config=GimbalCommConfig(
                port=settings.gimbal_port,
                baudrate=settings.gimbal_baudrate,
                heartbeat_period_seconds=settings.gimbal_heartbeat,
                link_timeout_seconds=settings.gimbal_link_timeout,
            ),
            settings=GimbalControlSettings(
                output_hz=settings.gimbal_output_hz,
                stale_after_seconds=settings.gimbal_stale_after,
            ),
        ),
    )
    gimbal_service = aiming_service.gimbal_service
    record_replay_service = RecordReplayService(
        calibration_service=service,
        capture_service=capture_service,
        preprocess_service=preprocess_service,
        recognition_service=recognition_service,
        tracking_service=tracking_service,
        aiming_service=aiming_service,
        gimbal_service=gimbal_service,
        navigation_service=vehicle_navigation_service,
        world_measurement_service=world_measurement_service,
        data_root=paths.record_replay_data,
        asset_root=paths.root,
    )
    app = create_app(
        service,
        capture_service,
        preprocess_service=preprocess_service,
        recognition_service=recognition_service,
        vehicle_navigation_service=vehicle_navigation_service,
        world_measurement_service=world_measurement_service,
        tracking_service=tracking_service,
        aiming_service=aiming_service,
        gimbal_service=gimbal_service,
        video_source_service=capture_service,
        record_replay_service=record_replay_service,
        platform_settings=platform_settings,
        video_profile_root=paths.video_profiles,
    )
    app.config["COMMON_VISION_RUNTIME_SETTINGS"] = settings.public()
    return app


def _serve(app: Flask, settings: RuntimeSettings) -> None:
    selected = settings.server
    if selected in {"auto", "waitress"}:
        try:
            from waitress import serve
        except ImportError:
            if selected == "waitress":
                raise RuntimeError("未安装生产服务器，请安装 common-vision-studio[production]") from None
            app.logger.warning("waitress_unavailable falling_back_to_development_server")
        else:
            threads = max(4, int(os.getenv("COMMON_VISION_SERVER_THREADS", "12")))
            app.logger.info("server_start type=waitress host=%s port=%s threads=%s", settings.host, settings.port, threads)
            serve(
                app,
                host=settings.host,
                port=settings.port,
                threads=threads,
                channel_timeout=120,
                cleanup_interval=30,
                expose_tracebacks=False,
                ident="Common-Vision",
            )
            return
    app.logger.warning("server_start type=development host=%s port=%s", settings.host, settings.port)
    app.run(host=settings.host, port=settings.port, threaded=True, use_reloader=False, debug=False)


def main() -> None:
    configure_utf8_stdio()
    defaults = RuntimeSettings.from_env()
    parser = argument_parser(defaults)
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args()
    demo_data: TemporaryDirectory[str] | None = None
    if args.demo:
        demo_data = TemporaryDirectory(prefix="common-vision-demo-")
        args.data_dir = demo_data.name
    settings = RuntimeSettings.from_namespace(args)
    platform_settings = PlatformSettings.from_env()
    if settings.demo:
        platform_settings = replace(platform_settings, environment="demo")
    configure_logging(platform_settings)
    if settings.demo:
        logging.getLogger(__name__).warning(
            "demo_mode_enabled synthetic_input=true hardware_output=false data_dir=%s",
            settings.data_dir,
        )
    elif settings.host not in {"127.0.0.1", "localhost", "::1"} and not platform_settings.access_token:
        logging.getLogger(__name__).warning(
            "external_bind_without_auth host=%s; set COMMON_VISION_ACCESS_TOKEN before deployment",
            settings.host,
        )
    app = build_runtime_app(settings, platform_settings)
    try:
        _serve(app, settings)
    finally:
        app.extensions["common_vision_runtime"].close()
        if demo_data is not None:
            demo_data.cleanup()


if __name__ == "__main__":
    main()
