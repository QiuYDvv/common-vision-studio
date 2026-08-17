"""Console compatibility helpers for the command-line entry points."""

from __future__ import annotations

import sys
from typing import TextIO

_UNICODE_PROBE = "Common Vision Studio · 视觉"


def _supports_unicode(stream: TextIO) -> bool:
    encoding = getattr(stream, "encoding", None) or "utf-8"
    try:
        _UNICODE_PROBE.encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def configure_utf8_stdio() -> None:
    """Prevent Unicode output failures on legacy Windows console code pages."""

    for stream in (sys.stdout, sys.stderr):
        if stream is None or _supports_unicode(stream):
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding="utf-8", errors="backslashreplace")
        except (OSError, ValueError):
            # Reconfiguration may be unavailable for an embedded or replaced stream.
            continue
