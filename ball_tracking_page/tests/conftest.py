from __future__ import annotations

import sys
from pathlib import Path

COMMON_VISION_ROOT = Path(__file__).resolve().parents[2]
if str(COMMON_VISION_ROOT) not in sys.path:
    sys.path.insert(0, str(COMMON_VISION_ROOT))
