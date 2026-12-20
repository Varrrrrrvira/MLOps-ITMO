#!/usr/bin/env bash
set -euo pipefail
mkdir -p reports
uv sync
uv run --no-sync ruff format .
uv run --no-sync ruff check . | tee reports/ruff.txt
uv run --no-sync ty check src/spectraops/config.py src/spectraops/data.py | tee reports/ty.txt
uv run --no-sync spectraops inspect | tee reports/data-inspection.txt
bash scripts/hw01_03.sh | tee reports/dvc-setup.txt
