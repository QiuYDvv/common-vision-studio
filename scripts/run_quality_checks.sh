#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"

python -m pytest -q
ruff check .
bandit -q -ll -c pyproject.toml -r .

while IFS= read -r script; do
    node --check "${script}"
done < <(find . -path '*/static/*.js' -type f -not -path '*/cpp/build/*' | sort)

python -m build
python scripts/package_release.py --output-dir dist
