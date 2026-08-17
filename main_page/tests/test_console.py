from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_utf8_console_output_overrides_legacy_code_page() -> None:
    project_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "cp1252"
    script = (
        "from main_page.console import configure_utf8_stdio; "
        "configure_utf8_stdio(); "
        "print('Common Vision Studio · 视觉')"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=project_root,
        env=env,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    assert result.stdout.decode("utf-8").strip() == "Common Vision Studio · 视觉"
