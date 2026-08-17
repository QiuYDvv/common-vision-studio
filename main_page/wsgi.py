"""WSGI entrypoint for Gunicorn and other production process managers."""

from __future__ import annotations

import atexit

from .app import build_runtime_app
from .platform import PlatformSettings, configure_logging
from .runtime import RuntimeSettings


def create_application():
    platform_settings = PlatformSettings.from_env()
    configure_logging(platform_settings)
    app = build_runtime_app(RuntimeSettings.from_env(), platform_settings)
    atexit.register(app.extensions["common_vision_runtime"].close)
    return app


application = create_application()
