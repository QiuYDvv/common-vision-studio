"""视频源后端。"""

from .base import EndOfSource, SourceError, SourceStalled, VideoSource
from .ffmpeg_stream import FfmpegVideoSource

__all__ = ["EndOfSource", "FfmpegVideoSource", "SourceError", "SourceStalled", "VideoSource"]
