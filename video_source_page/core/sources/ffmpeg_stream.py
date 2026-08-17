"""FFmpeg-backed file, RTSP, MJPEG and UDP video sources."""

from __future__ import annotations

import json
import os
import queue
import shutil

# The executable is resolved locally and every invocation uses an argument vector.
import subprocess  # nosec B404
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlsplit

import numpy as np

from ..models import SourceFrame, SourceInfo, VideoSourceSettings, redact_uri
from .base import EndOfSource, SourceError, SourceStalled, VideoSource


def _fraction(value: str | None) -> float:
    try:
        numerator, denominator = str(value or "0/1").split("/", 1)
        return float(numerator) / float(denominator) if float(denominator) else 0.0
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


class FfmpegVideoSource(VideoSource):
    """Decode one source into fixed-size BGR frames through an FFmpeg child process."""

    def __init__(
        self,
        settings: VideoSourceSettings,
        media_root: Path,
        *,
        ffmpeg_path: str | None = None,
        ffprobe_path: str | None = None,
    ) -> None:
        self.settings = settings
        self.media_root = Path(media_root).resolve()
        self.ffmpeg_path = ffmpeg_path or shutil.which("ffmpeg") or "ffmpeg"
        self.ffprobe_path = ffprobe_path or shutil.which("ffprobe") or "ffprobe"
        self.info: SourceInfo | None = None
        self.process: subprocess.Popen[bytes] | None = None
        self._frames: queue.Queue[SourceFrame] = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()
        self._reader_done = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr: deque[str] = deque(maxlen=12)
        self.queue_drops = 0
        self._input = ""

    def _resolve_local_path(self, value: str) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = self.media_root / path
        resolved = path.resolve()
        try:
            resolved.relative_to(self.media_root)
        except ValueError as exc:
            raise SourceError(f"文件必须位于 {self.media_root}") from exc
        if not resolved.is_file():
            raise SourceError(f"视频文件不存在：{resolved.name}")
        return resolved

    def _input_value(self) -> str:
        kind, uri = self.settings.kind, self.settings.uri
        if kind == "file" or (kind == "udp" and self.settings.udp_format == "rtp_sdp"):
            return str(self._resolve_local_path(uri))
        parsed = urlsplit(uri)
        allowed = {
            "rtsp": {"rtsp", "rtsps"},
            "mjpeg": {"http", "https"},
            "udp": {"udp", "rtp"},
        }[kind]
        if parsed.scheme.lower() not in allowed:
            raise SourceError(f"{kind} 视频源不支持协议 {parsed.scheme or '(空)'}")
        return uri

    def _input_options(self) -> list[str]:
        settings = self.settings
        timeout_us = str(max(1, round(settings.open_timeout_seconds * 1_000_000)))
        options: list[str] = []
        if settings.kind == "file":
            if settings.file_loop:
                options += ["-stream_loop", "-1"]
            if settings.file_realtime:
                options.append("-re")
        elif settings.kind == "rtsp":
            options += ["-rtsp_transport", settings.rtsp_transport, "-rw_timeout", timeout_us]
        elif settings.kind == "mjpeg":
            options += [
                "-rw_timeout", timeout_us,
                "-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "2",
            ]
        elif settings.kind == "udp":
            if settings.udp_format == "rtp_sdp":
                options += ["-protocol_whitelist", "file,udp,rtp"]
            else:
                options += ["-f", settings.udp_format]
        if settings.kind in {"rtsp", "mjpeg", "udp"}:
            # FFmpeg 7 can discard the MPEG-TS codec header when `nobuffer`
            # is used, leaving a live decoder running forever without frames.
            # Decoder low-delay mode is safe; availability takes precedence
            # over removing the demuxer's small initialization buffer.
            analyze_us = min(
                max(500_000, round(settings.open_timeout_seconds * 500_000)),
                2_000_000,
            )
            options += [
                "-analyzeduration", str(analyze_us),
                "-probesize", "2000000",
                "-flags", "low_delay",
            ]
        return options

    def _probe_options(self) -> list[str]:
        timeout_us = str(max(1, round(self.settings.open_timeout_seconds * 1_000_000)))
        if self.settings.kind == "rtsp":
            return ["-rtsp_transport", self.settings.rtsp_transport, "-rw_timeout", timeout_us]
        if self.settings.kind == "mjpeg":
            return ["-rw_timeout", timeout_us]
        if self.settings.kind == "udp":
            if self.settings.udp_format == "rtp_sdp":
                return ["-protocol_whitelist", "file,udp,rtp"]
            return ["-f", self.settings.udp_format]
        return []

    def _safe_error(self, value: str) -> str:
        text = str(value).strip()
        if self.settings.uri:
            text = text.replace(self.settings.uri, redact_uri(self.settings.uri))
        return text[-1200:]

    def _probe(self) -> SourceInfo:
        live_probe_options: list[str] = []
        if self.settings.kind != "file":
            # ffprobe normally reads a live input until EOF.  Bound both its
            # analysis phase and packet interval so opening a never-ending
            # RTSP/MJPEG/UDP source can complete without waiting for timeout.
            analyze_us = min(
                max(500_000, round(self.settings.open_timeout_seconds * 500_000)),
                2_000_000,
            )
            live_probe_options = [
                "-analyzeduration", str(analyze_us),
                "-probesize", "2000000",
                "-read_intervals", "%+#1",
            ]
        command = [
            self.ffprobe_path, "-v", "error", *self._probe_options(),
            *live_probe_options,
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate,codec_name",
            "-of", "json", self._input,
        ]
        try:
            # shell=False is intentional; command is a validated argument list.
            completed = subprocess.run(  # nosec B603
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.settings.open_timeout_seconds + 1.0,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SourceError(f"探测视频源失败：{exc}") from exc
        if completed.returncode != 0:
            error = self._safe_error(completed.stderr.decode("utf-8", errors="replace"))
            raise SourceError(error or f"ffprobe 退出码 {completed.returncode}")
        try:
            streams = json.loads(completed.stdout.decode("utf-8"))["streams"]
            stream = streams[0]
            width, height = int(stream["width"]), int(stream["height"])
        except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise SourceError("视频源没有可用的视频轨道或分辨率") from exc
        if self.settings.output_width and self.settings.output_height:
            width, height = self.settings.output_width, self.settings.output_height
        fps = self.settings.output_fps or self.settings.expected_fps
        if fps <= 0:
            fps = _fraction(stream.get("avg_frame_rate")) or _fraction(stream.get("r_frame_rate"))
        return SourceInfo(width, height, fps, str(stream.get("codec_name") or "unknown"))

    def _discover_info(self) -> SourceInfo:
        if (
            self.settings.kind == "udp"
            and self.settings.output_width > 0
            and self.settings.output_height > 0
        ):
            # A second listener can consume the only codec header emitted by a
            # unicast sender.  When the output size is explicit, start the real
            # decoder immediately and let it be the sole UDP listener.
            codec = self.settings.udp_format if self.settings.udp_format in {"h264", "hevc"} else "unknown"
            return SourceInfo(
                self.settings.output_width,
                self.settings.output_height,
                self.settings.output_fps or self.settings.expected_fps,
                codec,
                {"probe_skipped": True},
            )
        return self._probe()

    def _command(self) -> list[str]:
        assert self.info is not None
        filters: list[str] = []
        filters.append(f"scale={self.info.width}:{self.info.height}")
        if self.settings.output_fps > 0:
            filters.append(f"fps={self.settings.output_fps:g}")
        return [
            self.ffmpeg_path, "-hide_banner", "-loglevel", "warning", "-nostdin",
            *self._input_options(), "-i", self._input,
            "-map", "0:v:0", "-an", "-sn", "-dn",
            "-vf", ",".join(filters), "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
        ]

    @staticmethod
    def _read_exact(stream: BinaryIO, size: int, stop_event: threading.Event) -> bytes | None:
        chunks: list[bytes] = []
        remaining = size
        while remaining > 0 and not stop_event.is_set():
            value = stream.read(remaining)
            if not value:
                return None
            chunks.append(value)
            remaining -= len(value)
        return b"".join(chunks) if remaining == 0 else None

    def _reader_loop(self) -> None:
        assert self.process is not None and self.process.stdout is not None and self.info is not None
        size = self.info.width * self.info.height * 3
        try:
            while not self._stop_event.is_set():
                payload = self._read_exact(self.process.stdout, size, self._stop_event)
                if payload is None:
                    break
                image = np.frombuffer(payload, dtype=np.uint8).reshape(self.info.height, self.info.width, 3)
                item = SourceFrame(image, time.monotonic())
                try:
                    self._frames.put_nowait(item)
                except queue.Full:
                    try:
                        self._frames.get_nowait()
                    except queue.Empty:
                        pass
                    self.queue_drops += 1
                    self._frames.put_nowait(item)
        finally:
            self._reader_done.set()

    def _stderr_loop(self) -> None:
        assert self.process is not None and self.process.stderr is not None
        while not self._stop_event.is_set():
            value = self.process.stderr.readline()
            if not value:
                break
            line = self._safe_error(value.decode("utf-8", errors="replace"))
            if line:
                self._stderr.append(line)

    def open(self) -> None:
        self.close()
        self.settings.validate()
        self._input = self._input_value()
        self.info = self._discover_info()
        self._stop_event.clear()
        self._reader_done.clear()
        while not self._frames.empty():
            try:
                self._frames.get_nowait()
            except queue.Empty:
                break
        try:
            # shell=False is intentional; command is a validated argument list.
            self.process = subprocess.Popen(  # nosec B603
                self._command(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                bufsize=0, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                start_new_session=os.name != "nt",
            )
        except OSError as exc:
            self.process = None
            raise SourceError(f"无法启动 FFmpeg：{exc}") from exc
        self._reader_thread = threading.Thread(target=self._reader_loop, name="ffmpeg-frame-reader", daemon=True)
        self._stderr_thread = threading.Thread(target=self._stderr_loop, name="ffmpeg-stderr-reader", daemon=True)
        self._reader_thread.start()
        self._stderr_thread.start()

    def read(self, timeout_seconds: float) -> SourceFrame:
        try:
            return self._frames.get(timeout=max(0.01, timeout_seconds))
        except queue.Empty as exc:
            process = self.process
            process_done = process is None or process.poll() is not None or self._reader_done.is_set()
            if process_done:
                error = " | ".join(self._stderr)
                if self.settings.kind == "file" and not self.settings.file_loop and (
                    process is None or process.returncode in {None, 0}
                ):
                    raise EndOfSource("视频文件播放结束") from exc
                raise SourceError(error or "FFmpeg 视频进程已退出") from exc
            raise SourceStalled(f"{timeout_seconds:.2f} 秒内未收到有效视频帧") from exc

    def close(self) -> None:
        self._stop_event.set()
        process = self.process
        self.process = None
        if process is not None:
            if process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        process.kill()
                        process.wait(timeout=1.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            for stream in (process.stdout, process.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        for thread in (self._reader_thread, self._stderr_thread):
            if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=1.0)
        self._reader_thread = self._stderr_thread = None

    def status(self) -> dict[str, Any]:
        return {
            "pid": None if self.process is None else self.process.pid,
            "queue_drops": self.queue_drops,
            "stderr": list(self._stderr),
            "info": None if self.info is None else {
                "width": self.info.width, "height": self.info.height,
                "fps": round(self.info.fps, 3), "codec": self.info.codec,
            },
        }
