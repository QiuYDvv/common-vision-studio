from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from main_page.console import configure_utf8_stdio

from .evaluator import evaluate


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"line {line_number} must be a JSON object")
            rows.append(value)
    return rows


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Evaluate Common Vision predictions against ground truth JSONL")
    parser.add_argument("module", choices=("ball", "aiming", "navigation", "recognition"))
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--thresholds", type=Path, help="JSON object overriding acceptance thresholds")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict", action="store_true", help="return exit code 2 when any gate is not passed")
    args = parser.parse_args(argv)
    overrides = None
    if args.thresholds:
        overrides = json.loads(args.thresholds.read_text(encoding="utf-8"))
        if not isinstance(overrides, dict):
            raise ValueError("threshold override must be a JSON object")
    report = evaluate(args.module, _jsonl(args.dataset), overrides)
    serialized = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    else:
        print(serialized, end="")
    return 2 if args.strict and not report["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
