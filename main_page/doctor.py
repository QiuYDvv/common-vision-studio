"""Preflight diagnostics for deployment and after-sales support."""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib import metadata, util
from pathlib import Path
from typing import Any

import numpy as np

from .console import configure_utf8_stdio
from .paths import RuntimePaths, default_data_dir
from .runtime import RuntimeSettings
from .version import PRODUCT_NAME, __version__

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True, slots=True)
class Check:
    key: str
    ok: bool
    severity: str
    message: str
    remediation: str | None = None


def _distribution_version(*names: str) -> str | None:
    for name in names:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def _dependency_check(key: str, import_name: str, distributions: tuple[str, ...], required: bool) -> Check:
    found = util.find_spec(import_name) is not None
    version = _distribution_version(*distributions)
    severity = "critical" if required else "warning"
    return Check(
        key,
        found,
        severity,
        f"{key}: {version or ('available' if found else 'not installed')}",
        None if found else f"安装包含 {distributions[0]} 的依赖配置",
    )


def _writable_check(root: Path, relative: str) -> Check:
    path = (root / relative).resolve()
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=".doctor-", dir=path, delete=True):
            pass
    except OSError as exc:
        return Check(f"writable:{relative}", False, "critical", f"{relative} 不可写：{exc}", "修正服务用户和目录权限")
    return Check(f"writable:{relative}", True, "critical", f"{relative} 可写")


def _operating_system() -> str:
    return os.name


def _serial_devices(system_name: str) -> tuple[list[str], str | None]:
    try:
        from serial.tools import list_ports

        devices = {port.device for port in list_ports.comports() if port.device}
    except (ImportError, OSError, RuntimeError) as exc:
        return [], str(exc)

    if system_name == "posix":
        devices.update(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
        devices.update(glob.glob("/dev/serial/by-id/*") + glob.glob("/dev/serial/by-path/*"))
    return sorted(devices), None


def _windows_camera_devices() -> tuple[list[str], str | None]:
    """Enumerate Windows PnP camera names without opening a video stream."""

    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    if powershell is None:
        return [], "PowerShell not found"
    script = (
        "$ErrorActionPreference = 'Stop'; "
        "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
        "$devices = @(Get-CimInstance Win32_PnPEntity "
        "-Filter \"PNPClass='Camera' OR PNPClass='Image'\" | "
        "ForEach-Object { $_.Name } | Where-Object { $_ }); "
        "ConvertTo-Json -Compress -InputObject $devices"
    )
    try:
        completed = subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return [], str(exc)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"PowerShell exited with {completed.returncode}"
        return [], detail[:240]
    try:
        payload = json.loads(completed.stdout.strip() or "[]")
    except json.JSONDecodeError as exc:
        return [], f"invalid PowerShell output: {exc}"
    if isinstance(payload, str):
        payload = [payload]
    if not isinstance(payload, list):
        return [], "unexpected PowerShell output"
    return sorted({str(name).strip() for name in payload if str(name).strip()}), None


def _device_checks(settings: RuntimeSettings | None) -> list[Check]:
    system_name = _operating_system()
    if system_name == "nt":
        cameras, camera_error = _windows_camera_devices()
    elif system_name == "posix":
        cameras = sorted(glob.glob("/dev/video*"))
        camera_error = None
    else:
        cameras, camera_error = [], f"unsupported platform: {system_name}"

    serial_ports, serial_error = _serial_devices(system_name)
    camera_detail = ", ".join(cameras) if cameras else "none"
    if camera_error:
        camera_detail = f"{camera_detail}（枚举失败：{camera_error}）"
    serial_detail = ", ".join(serial_ports) if serial_ports else "none"
    if serial_error:
        serial_detail = f"{serial_detail}（枚举失败：{serial_error}）"
    synthetic = bool(settings and settings.synthetic)
    return [
        Check(
            "camera_devices",
            bool(cameras) or synthetic,
            "warning",
            f"相机设备：{camera_detail}",
            None if cameras or synthetic else "连接摄像头，或使用合成模式进行软件验收",
        ),
        Check(
            "serial_devices",
            bool(serial_ports),
            "warning",
            f"串口设备：{serial_detail}",
            None if serial_ports else "仅在需要真实云台控制时连接串口",
        ),
    ]


def collect_checks() -> list[Check]:
    checks: list[Check] = []
    python_ok = sys.version_info >= (3, 11)
    checks.append(Check("python", python_ok, "critical", f"Python {platform.python_version()}", "安装 Python 3.11 或更高版本" if not python_ok else None))
    for spec in (
        ("flask", "flask", ("Flask",), True),
        ("numpy", "numpy", ("numpy",), True),
        ("opencv", "cv2", ("opencv-python", "opencv-python-headless"), True),
        ("serial", "serial", ("pyserial",), True),
        ("waitress", "waitress", ("waitress",), False),
        ("ultralytics", "ultralytics", ("ultralytics",), False),
        ("ncnn", "ncnn", ("ncnn",), False),
    ):
        checks.append(_dependency_check(*spec))

    try:
        settings = RuntimeSettings.from_env()
    except (TypeError, ValueError) as exc:
        checks.append(Check("configuration", False, "critical", f"环境配置无效：{exc}", "检查 .env 与部署环境变量"))
        settings = None
    else:
        checks.append(Check("configuration", True, "critical", "环境配置通过严格校验"))

    data_root = Path(settings.data_dir) if settings is not None else default_data_dir()
    paths = RuntimePaths.from_value(data_root)
    for relative in (
        "camera_calibration_page/data",
        "camera_calibration_page/outputs",
        "camera_capture_page/data",
        "record_replay_page/data",
        "validation_reports",
    ):
        checks.append(_writable_check(paths.root, relative))

    legacy_roots = (
        "camera_calibration_page/data",
        "camera_calibration_page/outputs",
        "camera_capture_page/data",
        "record_replay_page/data",
        "validation_reports",
    )
    legacy_files = sum(
        1
        for relative in legacy_roots
        for candidate in (PROJECT_ROOT / relative).rglob("*")
        if candidate.is_file() and candidate.name != ".gitkeep"
    )
    checks.append(Check(
        "legacy_data",
        legacy_files == 0 or paths.root == PROJECT_ROOT,
        "warning",
        f"旧源码目录中的运行数据：{legacy_files} 个文件；当前数据目录：{paths.root}",
        None if legacy_files == 0 or paths.root == PROJECT_ROOT else (
            f"将旧数据复制到 {paths.root}，或临时设置 COMMON_VISION_DATA_DIR={PROJECT_ROOT}"
        ),
    ))

    ffmpeg = shutil.which("ffmpeg")
    checks.append(Check("ffmpeg", bool(ffmpeg), "warning", f"FFmpeg: {ffmpeg or 'not found'}", None if ffmpeg else "网络视频源需要安装 ffmpeg"))
    calibration = paths.path("camera_calibration_page/outputs/calibration_result.npz")
    calibration_quality = False
    calibration_message = "missing"
    if calibration.is_file():
        try:
            with np.load(calibration, allow_pickle=False) as data:
                calibration_quality = "quality_pass" in data.files and bool(np.asarray(data["quality_pass"]).item())
            calibration_message = "quality passed" if calibration_quality else "present but quality not passed"
        except (OSError, KeyError, TypeError, ValueError) as exc:
            calibration_message = f"invalid: {exc}"
    checks.append(Check(
        "calibration", calibration_quality, "warning", f"相机标定：{calibration_message}",
        None if calibration_quality else "使用最终安装位置采集多样姿态，直至 quality_pass=true",
    ))

    model_root = paths.tracking_models / "balls_ncnn_model"
    param_files, bin_files = list(model_root.glob("*.param")), list(model_root.glob("*.bin"))
    model_ok = bool(param_files and bin_files)
    checks.append(Check("tracking_model", model_ok, "warning",
                        f"球体模型：param={len(param_files)}, bin={len(bin_files)}",
                        None if model_ok else "复制训练并导出的 NCNN param/bin 后再启用钢球追踪"))

    report_root = paths.path("validation_reports")
    for module in ("ball", "aiming", "navigation", "recognition"):
        path = report_root / f"{module}.json"
        passed = False
        message = "missing"
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                passed = payload.get("profile") == "commercial-validation-v1" and payload.get("passed") is True
                message = "passed" if passed else "present but gates failed"
            except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                message = f"invalid: {exc}"
        checks.append(Check(
            f"algorithm_validation:{module}", passed, "warning", f"{module} 算法验收报告：{message}",
            None if passed else f"运行 common-vision-eval {module} <annotations.jsonl> --output {path} --strict",
        ))

    native_suffix = "*.pyd" if os.name == "nt" else "*.so"
    native_candidates = list((PROJECT_ROOT / "ball_tracking_page/core").glob(f"_ncnn_cpp{native_suffix}"))
    checks.append(Check("native_backend", bool(native_candidates), "warning", f"本机原生后端：{len(native_candidates)} 个候选", None if native_candidates else "需要 C++ 加速时在目标设备重新编译"))

    checks.extend(_device_checks(settings))
    return checks


def report() -> dict[str, Any]:
    checks = collect_checks()
    critical_failures = [item for item in checks if not item.ok and item.severity == "critical"]
    warnings = [item for item in checks if not item.ok and item.severity == "warning"]
    return {
        "product": PRODUCT_NAME,
        "version": __version__,
        "generated_at": datetime.now(UTC).isoformat(),
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "ok": not critical_failures,
        "summary": {"checks": len(checks), "critical_failures": len(critical_failures), "warnings": len(warnings)},
        "checks": [asdict(item) for item in checks],
    }


def main() -> None:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="检查 Common Vision 的依赖、配置、目录和设备")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument("--strict", action="store_true", help="存在可选项警告时也返回非零状态")
    args = parser.parse_args()
    payload = report()
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        state = "PASS" if payload["ok"] else "FAIL"
        print(f"{payload['product']} {payload['version']} · {state}")
        for item in payload["checks"]:
            marker = "OK" if item["ok"] else ("ERROR" if item["severity"] == "critical" else "WARN")
            print(f"[{marker:5}] {item['message']}")
            if not item["ok"] and item["remediation"]:
                print(f"        建议：{item['remediation']}")
        summary = payload["summary"]
        print(f"检查 {summary['checks']} 项；严重错误 {summary['critical_failures']}；警告 {summary['warnings']}")
    if not payload["ok"]:
        raise SystemExit(2)
    if args.strict and payload["summary"]["warnings"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
