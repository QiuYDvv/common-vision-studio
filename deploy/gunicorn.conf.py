"""Single-process Gunicorn profile for exclusive camera and serial hardware."""

from __future__ import annotations

import os

bind = os.getenv("COMMON_VISION_GUNICORN_BIND", "127.0.0.1:5000")
workers = 1
worker_class = "gthread"
threads = max(4, int(os.getenv("COMMON_VISION_SERVER_THREADS", "12")))
timeout = 120
graceful_timeout = 30
keepalive = 5
preload_app = False
accesslog = "-"
errorlog = "-"
capture_output = True
