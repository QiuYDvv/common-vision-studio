"""Runtime data paths kept outside the installed Python packages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_data_path


def default_data_dir() -> Path:
    """Return the per-user data directory used by installed applications."""

    return user_data_path("common-vision-studio", "Common Vision Studio", ensure_exists=False)


@dataclass(frozen=True, slots=True)
class RuntimePaths:
    """Resolve all mutable assets below one explicit root directory."""

    root: Path

    @classmethod
    def from_value(cls, value: str | Path) -> RuntimePaths:
        return cls(Path(value).expanduser().resolve())

    def path(self, relative: str | Path) -> Path:
        value = Path(relative).expanduser()
        return value.resolve() if value.is_absolute() else (self.root / value).resolve()

    @property
    def calibration_captures(self) -> Path:
        return self.path("camera_calibration_page/data/calibration")

    @property
    def calibration_outputs(self) -> Path:
        return self.path("camera_calibration_page/outputs")

    @property
    def camera_captures(self) -> Path:
        return self.path("camera_capture_page/data/captures")

    @property
    def preprocess_profiles(self) -> Path:
        return self.path("image_preprocess_page/profiles")

    @property
    def video_media(self) -> Path:
        return self.path("video_source_page/data/videos")

    @property
    def video_profiles(self) -> Path:
        return self.path("video_source_page/profiles")

    @property
    def recognition_templates(self) -> Path:
        return self.path("target_recognition_page/reference_templates")

    @property
    def recognition_models(self) -> Path:
        return self.path("target_recognition_page/models")

    @property
    def tracking_models(self) -> Path:
        return self.path("ball_tracking_page/models")

    @property
    def record_replay_data(self) -> Path:
        return self.path("record_replay_page/data")
