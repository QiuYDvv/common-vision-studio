#!/usr/bin/env python3
"""Build a deterministic, clean source release with an embedded manifest."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import tarfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VERSION_FILE = PROJECT_ROOT / "main_page/version.py"
EXCLUDED_PARTS = {
    ".git",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "build",
    "dist",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pyd", ".so", ".dll", ".log"}
FORBIDDEN_RELEASE_SUFFIXES = {
    ".bin",
    ".engine",
    ".ncnn",
    ".onnx",
    ".param",
    ".pt",
    ".pth",
    ".tflite",
    ".weights",
}
MAX_SOURCE_FILE_BYTES = 10 * 1024 * 1024
TEXT_SUFFIXES = {
    ".c",
    ".conf",
    ".css",
    ".h",
    ".html",
    ".ini",
    ".js",
    ".json",
    ".md",
    ".ps1",
    ".py",
    ".service",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
FORBIDDEN_TEXT_PATTERNS = (
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("GitHub token", re.compile("ghp" + r"_[A-Za-z0-9]{20,}")),
    ("GitHub token", re.compile("github_pat" + r"_[A-Za-z0-9_]{20,}")),
    ("AWS access key", re.compile("AKIA" + r"[0-9A-Z]{16}")),
    ("OpenAI-style secret", re.compile("sk" + r"-[A-Za-z0-9]{20,}")),
    ("Windows user path", re.compile(r"[A-Za-z]:\\Users\\[^\\\r\n]+")),
    ("Linux user path", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    ("macOS user path", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
)
RUNTIME_PREFIXES = (
    "camera_calibration_page/data/",
    "camera_calibration_page/outputs/",
    "camera_capture_page/data/captures/",
    "record_replay_page/data/sessions/",
    "record_replay_page/data/presets/",
    "video_source_page/data/videos/",
    "video_source_page/profiles/",
    "world_measurement_page/profiles/",
    "aiming_target_page/data/",
    "aiming_target_page/outputs/",
    "ball_tracking_page/data/",
    "ball_tracking_page/outputs/",
    "validation_reports/",
)


def version() -> str:
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', VERSION_FILE.read_text(encoding="utf-8"), re.MULTILINE)
    if not match:
        raise RuntimeError("无法读取发布版本")
    return match.group(1)


def excluded(path: Path, include_device_data: bool) -> bool:
    relative = path.relative_to(PROJECT_ROOT).as_posix()
    if path.name in {".env", "RELEASE_MANIFEST.json"} or path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    if any(
        part in EXCLUDED_PARTS
        or part.startswith(".venv")
        or part.endswith(".egg-info")
        or part == ".diagnostics"
        for part in path.parts
    ):
        return True
    if relative.startswith("ball_tracking_page/cpp/build/"):
        return True
    if not include_device_data and any(relative.startswith(prefix) for prefix in RUNTIME_PREFIXES):
        return path.name != ".gitkeep"
    return False


def tracked_snapshot() -> list[tuple[Path, bytes]]:
    """Return canonical file bytes from HEAD, never from a directory walk."""

    try:
        top_level = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("发布包必须从独立 Git 仓库构建") from exc
    if Path(top_level).resolve() != PROJECT_ROOT.resolve():
        raise RuntimeError("项目不是独立 Git 仓库；拒绝从上级仓库构建发布包")
    dirty = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "status", "--porcelain", "--untracked-files=no"],
        check=True,
        capture_output=True,
    )
    if dirty.stdout:
        raise RuntimeError("tracked files differ from HEAD; commit or restore them before building a release")
    snapshot = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "archive", "--format=tar", "HEAD"],
        check=True,
        capture_output=True,
    )
    files: list[tuple[Path, bytes]] = []
    with tarfile.open(fileobj=io.BytesIO(snapshot.stdout), mode="r:") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"unable to read tracked file from Git archive: {member.name}")
            files.append((PROJECT_ROOT / member.name, source.read()))
    return files


def validate_source_file(path: Path, data: bytes) -> None:
    relative = path.relative_to(PROJECT_ROOT).as_posix()
    if len(data) > MAX_SOURCE_FILE_BYTES:
        raise RuntimeError(f"源码文件超过 10 MiB：{relative}")
    if path.suffix.lower() in FORBIDDEN_RELEASE_SUFFIXES:
        raise RuntimeError(f"源码仓库包含禁止发布的模型文件：{relative}")
    if path.suffix.lower() in TEXT_SUFFIXES or path.name in {"LICENSE", "NOTICE"}:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RuntimeError(f"text source is not UTF-8: {relative}") from exc
        for label, pattern in FORBIDDEN_TEXT_PATTERNS:
            if pattern.search(text):
                raise RuntimeError(f"source contains a forbidden {label}: {relative}")


def zip_info(name: str, executable: bool = False) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
    mode = 0o755 if executable else 0o644
    info.external_attr = (stat.S_IFREG | mode) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    return info


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(output_dir: Path, include_device_data: bool) -> tuple[Path, Path]:
    release_version = version()
    prefix = f"common_vision_studio-{release_version}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{prefix}.zip"
    records: list[dict[str, object]] = []
    files = sorted(
        (path, data)
        for path, data in tracked_snapshot()
        if not excluded(path, include_device_data)
    )
    for path, data in files:
        validate_source_file(path, data)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9, allowZip64=True) as archive:
        for path, data in files:
            relative = path.relative_to(PROJECT_ROOT).as_posix()
            records.append({"path": relative, "size": len(data), "sha256": sha256(data)})
            executable = relative.startswith("scripts/") and path.suffix in {".py", ".sh"}
            archive.writestr(zip_info(f"{prefix}/{relative}", executable), data)
        manifest = {
            "product": "Common Vision Studio",
            "version": release_version,
            "format": 1,
            "device_data_included": include_device_data,
            "generated_at": datetime.fromtimestamp(int(os.getenv("SOURCE_DATE_EPOCH", "1767225600")), UTC).isoformat(),
            "files": records,
        }
        archive.writestr(
            zip_info(f"{prefix}/RELEASE_MANIFEST.json"),
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8"),
        )
    checksum = sha256(output.read_bytes())
    checksum_path = output.with_suffix(output.suffix + ".sha256")
    checksum_path.write_text(f"{checksum}  {output.name}\n", encoding="utf-8")
    return output, checksum_path


def main() -> None:
    parser = argparse.ArgumentParser(description="构建干净、可校验的 Common Vision 发布包")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "dist")
    parser.add_argument("--include-device-data", action="store_true", help="包含当前设备的标定、配置和任务数据")
    args = parser.parse_args()
    output, checksum = build(args.output_dir.resolve(), args.include_device_data)
    print(output)
    print(checksum)


if __name__ == "__main__":
    main()
