from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import pytest

pytestmark = pytest.mark.native


class CHostTests(unittest.TestCase):
    def test_c_host_fixture(self) -> None:
        gcc = shutil.which("gcc")
        if gcc is None:
            self.skipTest("gcc not installed; executed in GCC CI")
        root = Path(__file__).resolve().parents[1]
        firmware = root / "firmware"
        with tempfile.TemporaryDirectory(prefix="gimbal-c-host-") as tmp:
            executable = Path(tmp) / "gimbal_host_test"
            subprocess.run(
                [
                    gcc,
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{firmware}",
                    str(firmware / "gimbal_protocol.c"),
                    str(firmware / "gimbal_comm_app.c"),
                    str(firmware / "test_host.c"),
                    "-o",
                    str(executable),
                ],
                check=True,
                cwd=root,
            )
            subprocess.run([str(executable)], check=True, cwd=root)


if __name__ == "__main__":
    unittest.main()
